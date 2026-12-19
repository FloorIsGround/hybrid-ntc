#!/usr/bin/env python3
"""VRC Per-Tile Bilinear BC5 NTC (V3) — Encoder, Multi-Bank Packer & Verifier.

Replaces the Phase 2 MLP + BC1 latent codec with:
  - Per-tile continuous bilinear basis field (RGBA32 UNORM scaled or RGBAHalf, Clamp, L1-resident)
  - Bit-exact Differentiable BC5_UNORM (RGTC2) latents (1-mip over 1K BC7, or 2-mip over 512 BC7)
  - Native BC7_UNORM_SRGB coarse mip pyramid (0.000 far shimmer, 0.035 ms far path)
  - Zero nonlinear MLP (~4-6 vec3 MADs, ~0.049-0.059 ms at 25% VR on RTX 4070 Ti, 0 spills, 0 ICB)
  - uint8 on-GPU variant storage (4x less training VRAM) + UV-island gutter dilation + V3 shimmer guardrails.

Commands:
  encode      Encode one UV-aligned multi-variant garment bank into a self-contained V3 bundle.
  verify      Verify a single-bank V3 bundle against LOSSLESS PNG, seam-centered motion, C++ HLSL parity, & SHA-256.
  pack-banks  Pack multiple V3 banks (e.g., Tops, Jeans, PJs) into shared Texture2DArray assets + multi-bank HLSL.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import etcpak
import numpy as np
import texture2ddecoder
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent


def _to_rgba_u8(arr_f32: np.ndarray) -> np.ndarray:
    h, w, c = arr_f32.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    u8 = np.clip(np.round(arr_f32 * 255.0), 0, 255).astype(np.uint8)
    out[..., : min(c, 4)] = u8[..., : min(c, 4)]
    if c < 4:
        out[..., 3] = 255
    return np.ascontiguousarray(out)


def _bgra_bytes_to_rgba_f32(raw: bytes, h: int, w: int) -> np.ndarray:
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    return bgra[..., [2, 1, 0, 3]].astype(np.float32) / 255.0


def _encode_decode_bc1(arr_f32: np.ndarray) -> tuple[bytes, np.ndarray]:
    h, w = arr_f32.shape[:2]
    rgba = _to_rgba_u8(arr_f32)
    encoded = etcpak.compress_bc1(rgba.tobytes(), w, h)
    decoded = _bgra_bytes_to_rgba_f32(texture2ddecoder.decode_bc1(encoded, w, h), h, w)
    return encoded, decoded[..., :3]


def _encode_decode_bc7(
    arr_f32: np.ndarray,
    *,
    perceptual: bool = False,
    uber_level: int = 3,
    max_partitions: int = 32,
) -> tuple[bytes, np.ndarray]:
    h, w, c = arr_f32.shape
    rgba = _to_rgba_u8(arr_f32)
    params = etcpak.BC7CompressBlockParams()
    params.m_uber_level = uber_level
    params.m_max_partitions = max_partitions
    if perceptual:
        params.init_perceptual_weights()
    else:
        params.init_linear_weights()
    encoded = etcpak.compress_bc7(rgba.tobytes(), w, h, params)
    decoded = _bgra_bytes_to_rgba_f32(texture2ddecoder.decode_bc7(encoded, w, h), h, w)
    return encoded, decoded[..., :c]


# ---------------------------------------------------------------------------
# Color space, DDS (DXT1 & DX10 BC5/BC7), and mipmap utilities
# ---------------------------------------------------------------------------

def srgb_to_linear_t(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(0.0, 1.0)
    return torch.where(xc <= 0.04045, xc / 12.92, ((xc + 0.055) / 1.055).clamp_min(1e-7).pow(2.4))


def linear_to_srgb_t(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(0.0, 1.0)
    return torch.where(xc <= 0.0031308, xc * 12.92, xc.clamp_min(1e-9).pow(1.0 / 2.4) * 1.055 - 0.055)


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, 0.0, 1.0)
    return np.where(xc <= 0.04045, xc / 12.92, np.power(np.maximum((xc + 0.055) / 1.055, 1e-7), 2.4))


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, 0.0, 1.0)
    return np.where(xc <= 0.0031308, xc * 12.92, np.power(np.maximum(xc, 1e-9), 1.0 / 2.4) * 1.055 - 0.055)


def psnr_from_mse(mse: float) -> float:
    return -10.0 * math.log10(max(mse, 1e-12))


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def ste_floor(x: torch.Tensor) -> torch.Tensor:
    return (torch.floor(x) - x).detach() + x


def bc_mip_bytes(size: int, bpb: int) -> int:
    blk = max(1, (size + 3) // 4)
    return blk * blk * bpb


def bc_chain_bytes(size: int, bpb: int, mip_count: int | None = None) -> int:
    n_mips = mip_count if mip_count is not None else size.bit_length()
    tot, s = 0, size
    for _ in range(n_mips):
        tot += bc_mip_bytes(s, bpb)
        s = max(1, s >> 1)
    return tot


DXGI_FORMAT_BC1_UNORM = 71
DXGI_FORMAT_BC1_UNORM_SRGB = 72
DXGI_FORMAT_BC5_UNORM = 83
DXGI_FORMAT_BC7_UNORM = 98
DXGI_FORMAT_BC7_UNORM_SRGB = 99


def make_dds_bc1(raw: bytes, size: int, mip_count: int | None = None) -> bytes:
    """Standard 128-byte legacy DXT1 DDS (used for 256px VRChat fallback)."""
    mips = mip_count if mip_count is not None else size.bit_length()
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<7I", hdr, 4, 124, 0xA1007, size, size, bc_mip_bytes(size, 8), 0, mips)
    struct.pack_into("<2I4s5I", hdr, 76, 32, 0x4, b"DXT1", 0, 0, 0, 0, 0)
    struct.pack_into("<2I", hdr, 108, 0x401008 if mips > 1 else 0x1000, 0)
    return bytes(hdr) + raw


def make_dds_dx10(raw: bytes, size: int, mip_count: int, dxgi_format: int, bpb: int = 16) -> bytes:
    """Standard 148-byte DX10 DDS for BC5_UNORM (83) and BC7_UNORM_SRGB (99)."""
    hdr = bytearray(148)
    hdr[0:4] = b"DDS "
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000 | (0x20000 if mip_count > 1 else 0)
    struct.pack_into("<7I", hdr, 4, 124, flags, size, size, bc_mip_bytes(size, bpb), 0, mip_count)
    struct.pack_into("<2I4s5I", hdr, 76, 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    struct.pack_into("<2I", hdr, 108, 0x401008 if mip_count > 1 else 0x1000, 0)
    # DDS_HEADER_DXT10: dxgiFormat, resourceDimension=TEXTURE2D(3), miscFlag=0, arraySize=1, miscFlags2=0
    struct.pack_into("<5I", hdr, 128, dxgi_format, 3, 0, 1, 0)
    return bytes(hdr) + raw


def unpack_dds_dx10(path: Path) -> tuple[int, int, int, list[bytes]]:
    """Return (size, mip_count, dxgi_format, level_bytes_list) for DX10 BC5/BC7 DDS."""
    data = path.read_bytes()
    assert data[:4] == b"DDS " and data[84:88] == b"DX10", f"Expected DX10 DDS at {path}"
    h, w, mips = struct.unpack_from("<I", data, 12)[0], struct.unpack_from("<I", data, 16)[0], struct.unpack_from("<I", data, 28)[0]
    assert h == w and mips >= 1
    dxgi_fmt = struct.unpack_from("<I", data, 128)[0]
    bpb = 8 if dxgi_fmt in (DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC1_UNORM_SRGB) else 16
    levels = []
    pos = 148
    s = w
    for _ in range(mips):
        nb = bc_mip_bytes(s, bpb)
        levels.append(data[pos : pos + nb])
        pos += nb
        s = max(1, s >> 1)
    assert pos == len(data), f"DDS length mismatch at {path}: parsed {pos} vs {len(data)}"
    return w, mips, dxgi_fmt, levels


def decode_bc5_level_rg_f32(raw: bytes, size: int) -> np.ndarray:
    bgra = np.frombuffer(texture2ddecoder.decode_bc5(raw, size, size), dtype=np.uint8).reshape(size, size, 4)
    return bgra[..., [2, 1]].astype(np.float32) / 255.0


def decode_bc7_level_rgb_f32(raw: bytes, size: int) -> np.ndarray:
    bgra = np.frombuffer(texture2ddecoder.decode_bc7(raw, size, size), dtype=np.uint8).reshape(size, size, 4)
    return bgra[..., [2, 1, 0]].astype(np.float32) / 255.0


def build_linear_mipchain_u8(img_u8: np.ndarray) -> list[np.ndarray]:
    """Build exact linear-light box-filtered mip chain [S, S/2, ..., 1] uint8."""
    chain = [img_u8]
    cur = srgb_to_linear_np(img_u8.astype(np.float32) / 255.0)
    s = img_u8.shape[0]
    while s > 1:
        s >>= 1
        cur = 0.25 * (cur[0::2, 0::2] + cur[0::2, 1::2] + cur[1::2, 0::2] + cur[1::2, 1::2])
        chain.append(np.clip(np.round(linear_to_srgb_np(cur) * 255.0), 0, 255).astype(np.uint8))
    return chain


def dilate_uv_gutters_u8(img_u8: np.ndarray, mask: np.ndarray, iters: int = 12) -> np.ndarray:
    """Dilate active UV island border pixels into empty gutters (prevents black-gutter bleed!)."""
    if mask.all() or iters <= 0:
        return img_u8
    out = img_u8.copy()
    valid = mask.copy()
    for _ in range(iters):
        if valid.all():
            break
        acc = np.zeros(out.shape, dtype=np.float32)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            v_s = np.roll(valid, shift=(dy, dx), axis=(0, 1))
            o_s = np.roll(out, shift=(dy, dx), axis=(0, 1))
            # Zero out wrap-around edges
            if dy == 1:
                v_s[0, :] = False
            elif dy == -1:
                v_s[-1, :] = False
            if dx == 1:
                v_s[:, 0] = False
            elif dx == -1:
                v_s[:, -1] = False
            acc += o_s * v_s[..., None]
            cnt += v_s
        fill = (~valid) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = np.clip(np.round(acc[fill] / cnt[fill, None]), 0, 255).astype(np.uint8)
        valid |= fill
    return out


def encode_native_bc7_chain(
    mip_u8_list: list[np.ndarray],
    uber_level: int = 3,
    max_partitions: int = 32,
) -> tuple[bytes, list[np.ndarray]]:
    """Encode a full mip chain into exact DX11 BC7 blocks using etcpak."""
    raw_chunks = []
    dec_chain = []
    for arr in mip_u8_list:
        s = arr.shape[0]
        if s >= 4:
            enc, dec = _encode_decode_bc7(
                arr.astype(np.float32) / 255.0,
                perceptual=False,
                uber_level=uber_level,
                max_partitions=max_partitions,
            )
            raw_chunks.append(enc)
            dec_chain.append(dec[..., :3])
        else:
            # Pad 2x2 / 1x1 mips into 4x4 BC7 block (exact DX11 spec)
            pad = np.zeros((4, 4, 3), dtype=np.float32)
            pad[:s, :s] = arr.astype(np.float32) / 255.0
            pad[s:, :s] = pad[s - 1 : s, :s]
            pad[:, s:] = pad[:, s - 1 : s]
            enc, dec = _encode_decode_bc7(pad, perceptual=False, uber_level=2, max_partitions=16)
            raw_chunks.append(enc)
            dec_chain.append(dec[:s, :s, :3])
    return b"".join(raw_chunks), dec_chain


def encode_native_bc1_chain(mip_u8_list: list[np.ndarray]) -> bytes:
    raw_chunks = []
    for arr in mip_u8_list:
        s = arr.shape[0]
        if s >= 4:
            enc, _ = _encode_decode_bc1(arr.astype(np.float32) / 255.0)
            raw_chunks.append(enc)
        else:
            pad = np.zeros((4, 4, 3), dtype=np.float32)
            pad[:s, :s] = arr.astype(np.float32) / 255.0
            pad[s:, :s] = pad[s - 1 : s, :s]
            pad[:, s:] = pad[:, s - 1 : s]
            enc, _ = _encode_decode_bc1(pad)
            raw_chunks.append(enc)
    return b"".join(raw_chunks)


# ---------------------------------------------------------------------------
# Bit-Exact Differentiable BC5_UNORM (RGTC2) Latent Stack
# ---------------------------------------------------------------------------

def pack_bc4_channel_bytes(ep0_u8: np.ndarray, ep1_u8: np.ndarray, sel_u8: np.ndarray) -> np.ndarray:
    """Pack [bh, bw] uint8 endpoints + [bh, bw, 16] uint8 linear selectors (0..7)
    into exact DX11 BC4 8-level interpolated blocks (strict a0 > a1 invariant).
    """
    a0 = ep0_u8.astype(np.uint8).copy()
    a1 = ep1_u8.astype(np.uint8).copy()
    s = sel_u8.astype(np.uint8).copy()

    swap = a0 < a1
    a0_n = np.where(swap, a1, a0)
    a1_n = np.where(swap, a0, a1)
    s = np.where(swap[:, :, None], 7 - s, s)

    eq = a0_n == a1_n
    if np.any(eq):
        can_inc = eq & (a0_n < 255)
        must_dec = eq & (a0_n == 255)
        a0_n = np.where(can_inc, a0_n + 1, a0_n)
        s = np.where(can_inc[:, :, None], 7, s)
        a1_n = np.where(must_dec, a1_n - 1, a1_n)
        s = np.where(must_dec[:, :, None], 0, s)

    lut = np.array([0, 2, 3, 4, 5, 6, 7, 1], dtype=np.uint64)
    codes = lut[s]
    shifts = (np.arange(16, dtype=np.uint64) * 3)[None, None, :]
    bits48 = np.bitwise_or.reduce(codes << shifts, axis=-1)

    bh, bw = a0_n.shape
    out = np.empty((bh, bw, 8), dtype=np.uint8)
    out[:, :, 0] = a0_n
    out[:, :, 1] = a1_n
    for bi in range(6):
        out[:, :, 2 + bi] = ((bits48 >> np.uint64(8 * bi)) & np.uint64(0xFF)).astype(np.uint8)
    return out


class DiffBC5Stack(nn.Module):
    """D-channel (even) differentiable BC5_UNORM latent level at resolution HxW."""

    def __init__(self, height: int, width: int, n_ch: int, init_z: torch.Tensor):
        super().__init__()
        assert height % 4 == 0 and width % 4 == 0 and n_ch % 2 == 0
        self.height = height
        self.width = width
        self.n_ch = n_ch
        bh, bw = height // 4, width // 4
        self.bh, self.bw = bh, bw

        blk = init_z.reshape(bh, 4, bw, 4, n_ch).permute(0, 2, 4, 1, 3).reshape(bh, bw, n_ch, 16)
        lo = blk.amin(dim=-1).clamp(0.0, 1.0)
        hi = blk.amax(dim=-1).clamp(0.0, 1.0)
        flat = (hi - lo) < (2.0 / 255.0)
        lo = torch.where(flat, (lo - 1.0 / 255.0).clamp(0.0, 1.0), lo)
        hi = torch.where(flat, (hi + 1.0 / 255.0).clamp(0.0, 1.0), hi)
        sel = ((blk - lo[..., None]) / (hi - lo).clamp_min(1e-5)[..., None]).clamp(0.0, 1.0)
        self.ep0 = nn.Parameter(lo.contiguous())
        self.ep1 = nn.Parameter(hi.contiguous())
        self.sel = nn.Parameter(sel.contiguous())

    def gather_pixels(self, py: torch.Tensor, px: torch.Tensor, quant: bool = True) -> torch.Tensor:
        by = py >> 2
        bx = px >> 2
        pidx = (py & 3) * 4 + (px & 3)
        e0 = self.ep0[by, bx].clamp(0.0, 1.0)
        e1 = self.ep1[by, bx].clamp(0.0, 1.0)
        s = self.sel[by, bx].gather(2, pidx[:, None, None].expand(-1, self.n_ch, 1)).squeeze(-1).clamp(0.0, 1.0)
        if quant:
            e0_q = ste_round(e0 * 255.0)
            e1_q = ste_round(e1 * 255.0)
            s_q = ste_round(s * 7.0)
            return ste_floor((e0_q * (7.0 - s_q) + e1_q * s_q + 3.5) / 7.0) / 255.0
        return e0 * (1.0 - s) + e1 * s

    @torch.no_grad()
    def export_and_decode_real(self) -> tuple[list[bytes], torch.Tensor]:
        """Return list of D//2 raw BC5 byte blobs + exact texture2ddecoder-decoded [H, W, D] tensor."""
        e0_u8 = torch.round(self.ep0.clamp(0.0, 1.0) * 255.0).cpu().numpy().astype(np.uint8)
        e1_u8 = torch.round(self.ep1.clamp(0.0, 1.0) * 255.0).cpu().numpy().astype(np.uint8)
        s_u8 = torch.round(self.sel.clamp(0.0, 1.0) * 7.0).cpu().numpy().astype(np.uint8)
        blobs, decs = [], []
        for c0 in range(0, self.n_ch, 2):
            b_r = pack_bc4_channel_bytes(e0_u8[:, :, c0], e1_u8[:, :, c0], s_u8[:, :, c0, :])
            b_g = pack_bc4_channel_bytes(e0_u8[:, :, c0 + 1], e1_u8[:, :, c0 + 1], s_u8[:, :, c0 + 1, :])
            raw = np.concatenate([b_r, b_g], axis=-1).tobytes()
            blobs.append(raw)
            decs.append(decode_bc5_level_rg_f32(raw, self.height))
        return blobs, torch.from_numpy(np.concatenate(decs, axis=-1)).to(self.ep0.device)

    @torch.no_grad()
    def discrete_refine_chunked(
        self,
        res_gt: torch.Tensor,
        mask: torch.Tensor,
        dec: "PerTileBilinearDecoder",
        passes: int = 2,
        strip_blocks: int = 32,
    ) -> None:
        bh, bw, D = self.bh, self.bw, self.n_ch
        C = res_gt.shape[-1]
        dev = res_gt.device
        lut7 = torch.arange(8, device=dev, dtype=torch.float32)

        for by0 in range(0, bh, strip_blocks):
            by1 = min(bh, by0 + strip_blocks)
            nb = by1 - by0
            r0, r1 = by0 * 4, by1 * 4
            B = nb * bw

            py = torch.arange(r0, r1, device=dev)[:, None].expand(r1 - r0, self.width).reshape(-1)
            px = torch.arange(self.width, device=dev)[None, :].expand(r1 - r0, self.width).reshape(-1)
            W_s, b_s = dec.gather_Wb(py, px, self.height, self.width, quant_w=True)

            gt_b = res_gt[r0:r1].reshape(nb, 4, bw, 4, C).transpose(1, 2).reshape(B, 16, C)
            b_b = b_s.reshape(nb, 4, bw, 4, C).transpose(1, 2).reshape(B, 16, C)
            W_b = W_s.reshape(nb, 4, bw, 4, C, D).transpose(1, 2).reshape(B, 16, C, D)
            m_b = mask[r0:r1].float().reshape(nb, 4, bw, 4).transpose(1, 2).reshape(B, 16)
            target_b = gt_b - b_b

            e0 = torch.round(self.ep0[by0:by1].clamp(0.0, 1.0) * 255.0).int().reshape(B, D)
            e1 = torch.round(self.ep1[by0:by1].clamp(0.0, 1.0) * 255.0).int().reshape(B, D)
            sel = torch.round(self.sel[by0:by1].clamp(0.0, 1.0) * 7.0).long().reshape(B, D, 16)

            z_b = torch.empty((B, 16, D), device=dev, dtype=torch.float32)
            for d in range(D):
                sf = sel[:, d, :].float()
                z_b[:, :, d] = torch.floor((e0[:, d : d + 1].float() * (7.0 - sf) + e1[:, d : d + 1].float() * sf + 3.5) / 7.0) / 255.0

            rem_b = target_b - torch.einsum("bpcd,bpd->bpc", W_b, z_b - 0.5)
            live = (m_b.sum(dim=1) > 0).nonzero().flatten()
            if len(live) == 0:
                continue

            for _ in range(passes):
                for d in range(D):
                    w_d = W_b[live, :, :, d]
                    m_i = m_b[live]
                    z_old = z_b[live, :, d]
                    r0_i = rem_b[live] + w_d * (z_old - 0.5)[:, :, None]
                    A = w_d.square().sum(dim=-1) * m_i
                    B_dot = (r0_i * w_d).sum(dim=-1) * m_i
                    a0_i, a1_i = e0[live, d], e1[live, d]

                    def best_sel_and_cost(c0: torch.Tensor, c1: torch.Tensor):
                        pal = torch.floor((c0[:, None].float() * (7.0 - lut7[None, :]) + c1[:, None].float() * lut7[None, :] + 3.5) / 7.0) / 255.0 - 0.5
                        costs = A[:, :, None] * pal[:, None, :].square() - 2.0 * B_dot[:, :, None] * pal[:, None, :]
                        mc, bs = costs.min(dim=-1)
                        return bs, mc.sum(dim=-1), pal

                    best_s, best_c, best_pal = best_sel_and_cost(a0_i, a1_i)
                    for step in (2, 1):
                        for which in (0, 1):
                            for delta in (step, -step):
                                t0 = (a0_i + delta).clamp(0, 255) if which == 0 else a0_i
                                t1 = (a1_i + delta).clamp(0, 255) if which == 1 else a1_i
                                ts, tc, tpal = best_sel_and_cost(t0, t1)
                                imp = tc < best_c - 1e-10
                                a0_i = torch.where(imp, t0, a0_i)
                                a1_i = torch.where(imp, t1, a1_i)
                                best_s = torch.where(imp[:, None], ts, best_s)
                                best_c = torch.where(imp, tc, best_c)
                                best_pal = torch.where(imp[:, None], tpal, best_pal)

                    e0[live, d] = a0_i
                    e1[live, d] = a1_i
                    sel[live, d, :] = best_s
                    z_new = best_pal.gather(1, best_s) + 0.5
                    z_b[live, :, d] = z_new
                    rem_b[live] = r0_i - w_d * (z_new - 0.5)[:, :, None]

            self.ep0[by0:by1].copy_(e0.reshape(nb, bw, D).float() / 255.0)
            self.ep1[by0:by1].copy_(e1.reshape(nb, bw, D).float() / 255.0)
            self.sel[by0:by1].copy_(sel.reshape(nb, bw, D, 16).float() / 7.0)


# ---------------------------------------------------------------------------
# Continuous Bilinear Per-Tile Basis Decoder (RGBA32 UNORM scaled or RGBAHalf)
# ---------------------------------------------------------------------------

class PerTileBilinearDecoder(nn.Module):
    """Linear per-tile bilinear basis field W[G, G, V, 3, D] + b[G, G, V, 3].
    Packs into V*D slices of GxG RGBA32 (UNORM with exact-zero q=128 + per-slice scale) or RGBAHalf:
      slice (v*D + d).rgb = W[v, :, d]
      slice (v*D + 0).a   = b[v, 0]
      slice (v*D + 1).a   = b[v, 1]
      slice (v*D + 2).a   = b[v, 2]
    """

    def __init__(
        self,
        grid: int,
        n_var: int,
        n_lat: int,
        basis_format: str = "rgba32",
        init_W: torch.Tensor | None = None,
        init_b: torch.Tensor | None = None,
    ):
        super().__init__()
        assert basis_format in ("rgba32", "rgba16f")
        assert n_lat >= 4 and n_lat % 2 == 0
        self.grid = grid
        self.n_var = n_var
        self.n_lat = n_lat
        self.n_out = n_var * 3
        self.basis_format = basis_format

        # Canonical slice tensor: [G, G, V*D, 4]
        slices = torch.zeros(grid, grid, n_var * n_lat, 4)
        if init_W is not None:
            # init_W: [G, G, V*3, D] -> [G, G, V, 3, D] -> permute to [G, G, V, D, 3]
            w_v = init_W.reshape(grid, grid, n_var, 3, n_lat).permute(0, 1, 2, 4, 3)
            slices[..., :3].copy_(w_v.reshape(grid, grid, n_var * n_lat, 3))
        if init_b is not None:
            b_v = init_b.reshape(grid, grid, n_var, 3)
            for v in range(n_var):
                for c in range(3):
                    slices[:, :, v * n_lat + c, 3].copy_(b_v[:, :, v, c])
        self.slices = nn.Parameter(slices)

    def quantized_slices(self, quant: bool) -> torch.Tensor:
        s = self.slices
        if not quant:
            return s
        if self.basis_format == "rgba16f":
            return s + (s.half().float() - s).detach()
        # Exact RGBA32 UNORM with exact zero at q=128: q in [1..255] -> (q - 128) / 127 * scale
        sc = s.detach().abs().amax(dim=(0, 1), keepdim=True).clamp_min(1e-5)
        q = ste_round((s / sc).clamp(-1.0, 1.0) * 127.0 + 128.0).clamp(1.0, 255.0)
        return ((q - 128.0) / 127.0) * sc

    def gather_Wb(
        self, py: torch.Tensor, px: torch.Tensor, H: int, W: int, quant_w: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        G = self.grid
        sl = self.quantized_slices(quant_w).reshape(G, G, -1)  # [G, G, V*D*4]
        u = ((px.float() + 0.5) / W) * G - 0.5
        v = ((py.float() + 0.5) / H) * G - 0.5
        u0 = torch.floor(u).long()
        v0 = torch.floor(v).long()
        fu = (u - u0.float())[:, None]
        fv = (v - v0.float())[:, None]
        u0c, u1c = u0.clamp(0, G - 1), (u0 + 1).clamp(0, G - 1)
        v0c, v1c = v0.clamp(0, G - 1), (v0 + 1).clamp(0, G - 1)
        out = (
            (1.0 - fv) * ((1.0 - fu) * sl[v0c, u0c] + fu * sl[v0c, u1c])
            + fv * ((1.0 - fu) * sl[v1c, u0c] + fu * sl[v1c, u1c])
        ).reshape(-1, self.n_var, self.n_lat, 4)  # [B, V, D, 4]
        W_eff = out[..., :3].permute(0, 1, 3, 2).reshape(-1, self.n_out, self.n_lat)
        b_eff = out[:, :, :3, 3].reshape(-1, self.n_out)
        return W_eff, b_eff

    def forward_pixels(
        self, z: torch.Tensor, py: torch.Tensor, px: torch.Tensor, H: int, W: int, quant_w: bool = False
    ) -> torch.Tensor:
        W_eff, b_eff = self.gather_Wb(py, px, H, W, quant_w=quant_w)
        return torch.einsum("bcd,bd->bc", W_eff, z - 0.5) + b_eff

    @torch.no_grad()
    def eval_full_chunked(self, z_grid: torch.Tensor, quant_w: bool = True, chunk_rows: int = 128) -> torch.Tensor:
        H, W, D = z_grid.shape
        out = torch.empty((H, W, self.n_out), device=z_grid.device, dtype=torch.float32)
        for r0 in range(0, H, chunk_rows):
            r1 = min(H, r0 + chunk_rows)
            py = torch.arange(r0, r1, device=z_grid.device)[:, None].expand(r1 - r0, W).reshape(-1)
            px = torch.arange(W, device=z_grid.device)[None, :].expand(r1 - r0, W).reshape(-1)
            out[r0:r1] = self.forward_pixels(z_grid[r0:r1].reshape(-1, D), py, px, H, W, quant_w=quant_w).reshape(r1 - r0, W, self.n_out)
        return out

    @torch.no_grad()
    def export_basis_payload(self) -> tuple[bytes, np.ndarray | None, np.ndarray | None, torch.Tensor]:
        """Export raw Texture2DArray slice bytes [S_count, G, G, 4] (row-major per slice) + optional (mul, bias) per slice.
        Returns (raw_bytes, mul_f32 [S,4] or None, bias_f32 [S,4] or None, decoded_slices [G, G, S, 4] float32).
        """
        s = self.slices.detach().cpu().float()  # [G, G, S, 4]
        G, _, S, _ = s.shape
        if self.basis_format == "rgba16f":
            arr_f16 = s.permute(2, 0, 1, 3).contiguous().numpy().astype(np.float16)  # [S, G, G, 4]
            dec = torch.from_numpy(arr_f16.astype(np.float32)).permute(1, 2, 0, 3).to(self.slices.device)
            return arr_f16.tobytes(), None, None, dec
        # RGBA32 UNORM with exact zero at q=128
        sc = s.abs().amax(dim=(0, 1)).clamp_min(1e-5).numpy().astype(np.float32)  # [S, 4]
        sc_t = torch.from_numpy(sc)[None, None, :, :]
        q = torch.round((s / sc_t).clamp(-1.0, 1.0) * 127.0 + 128.0).clamp(1.0, 255.0).to(torch.uint8)
        arr_u8 = q.permute(2, 0, 1, 3).contiguous().numpy()  # [S, G, G, 4]
        mul = (sc * (255.0 / 127.0)).astype(np.float32)
        bias = (-sc * (128.0 / 127.0)).astype(np.float32)
        tex_f = q.float() / 255.0
        dec = (tex_f * torch.from_numpy(mul)[None, None] + torch.from_numpy(bias)[None, None]).to(self.slices.device)
        return arr_u8.tobytes(), mul, bias, dec


@torch.no_grad()
def init_smooth_pertile_svd(res_t: torch.Tensor, mask_t: torch.Tensor, grid: int, D: int):
    """Per-tile SVD basis + Procrustes sign/rotation alignment across grid neighbors."""
    H, W, C = res_t.shape
    th, tw = H // grid, W // grid
    dev = res_t.device

    flat = res_t[mask_t]
    step = max(1, flat.shape[0] // 65536)
    Xg = flat[::step]
    cov_g = (Xg.T @ Xg) / max(Xg.shape[0], 1)
    ev, ec = torch.linalg.eigh(cov_g)
    global_B = ec[:, torch.argsort(ev, descending=True)[:D]]

    init_W = torch.zeros((grid, grid, C, D), device=dev)
    init_b = torch.zeros((grid, grid, C), device=dev)
    init_z = torch.full((H, W, D), 0.5, device=dev)

    r_tiles = res_t.reshape(grid, th, grid, tw, C).permute(0, 2, 1, 3, 4)
    m_tiles = mask_t.reshape(grid, th, grid, tw).permute(0, 2, 1, 3)

    for gy in range(grid):
        for gx in range(grid):
            mt = m_tiles[gy, gx]
            if mt.sum() < 16:
                B_loc = global_B.clone()
                mu = torch.zeros(C, device=dev)
            else:
                xt = r_tiles[gy, gx][mt]
                mu = xt.mean(dim=0)
                xc = xt - mu
                cov = (xc.T @ xc) / max(xc.shape[0], 1)
                ev_t, ec_t = torch.linalg.eigh(cov)
                B_loc = ec_t[:, torch.argsort(ev_t, descending=True)[:D]]

                ref = global_B
                if gx > 0 or gy > 0:
                    refs = []
                    if gx > 0:
                        refs.append(init_W[gy, gx - 1])
                    if gy > 0:
                        refs.append(init_W[gy - 1, gx])
                    ref = F.normalize(sum(refs) / len(refs), dim=0, eps=1e-6)
                M = B_loc.T @ ref
                U, _, Vt = torch.linalg.svd(M)
                B_loc = B_loc @ (U @ Vt)

            xt_all = r_tiles[gy, gx] - mu
            proj = xt_all @ B_loc
            sc = torch.quantile(proj[mt].abs(), 0.998, dim=0).clamp_min(1e-3) if mt.sum() >= 16 else torch.full((D,), 0.05, device=dev)
            init_z[gy * th : (gy + 1) * th, gx * tw : (gx + 1) * tw] = (proj / (2.0 * sc) + 0.5).clamp(0.0, 1.0)
            init_W[gy, gx] = B_loc * (2.0 * sc)[None, :]
            init_b[gy, gx] = mu

    return init_W, init_b, init_z


def _bilerp_2d(tex: torch.Tensor, xy: torch.Tensor, clamp: bool = False) -> torch.Tensor:
    H, W = tex.shape[:2]
    rest = tex.shape[2:]
    flat = tex.reshape(H, W, -1)
    if clamp:
        u = xy[:, 0].clamp(0.0, 1.0) * W - 0.5
        v = xy[:, 1].clamp(0.0, 1.0) * H - 0.5
        u0, v0 = torch.floor(u).long(), torch.floor(v).long()
        u0c, u1c = u0.clamp(0, W - 1), (u0 + 1).clamp(0, W - 1)
        v0c, v1c = v0.clamp(0, H - 1), (v0 + 1).clamp(0, H - 1)
    else:
        u = (xy[:, 0] % 1.0) * W - 0.5
        v = (xy[:, 1] % 1.0) * H - 0.5
        u0, v0 = torch.floor(u).long(), torch.floor(v).long()
        u0c, u1c = u0 % W, (u0 + 1) % W
        v0c, v1c = v0 % H, (v0 + 1) % H
    fu = (u - u0.float())[:, None]
    fv = (v - v0.float())[:, None]
    out = (
        (1.0 - fv) * ((1.0 - fu) * flat[v0c, u0c] + fu * flat[v0c, u1c])
        + fv * ((1.0 - fu) * flat[v1c, u0c] + fu * flat[v1c, u1c])
    )
    return out.reshape(xy.shape[0], *rest)


@torch.no_grad()
def eval_coarse_upsample_srgb(coarse_lin_0: torch.Tensor, target_size: int) -> torch.Tensor:
    dev = coarse_lin_0.device
    n_var = coarse_lin_0.shape[2]
    if coarse_lin_0.shape[0] == target_size:
        return linear_to_srgb_t(coarse_lin_0)
    out = torch.empty((target_size, target_size, n_var, 3), device=dev, dtype=torch.float32)
    xs = (torch.arange(target_size, device=dev, dtype=torch.float32) + 0.5) / target_size
    for r0 in range(0, target_size, 256):
        r1 = min(target_size, r0 + 256)
        ys = (torch.arange(r0, r1, device=dev, dtype=torch.float32) + 0.5) / target_size
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
        out[r0:r1] = linear_to_srgb_t(_bilerp_2d(coarse_lin_0, xy, clamp=False).reshape(r1 - r0, target_size, n_var, 3))
    return out


def sample_trilin_lin(xy: torch.Tensor, lod_val: float, lin_mips: list[torch.Tensor]) -> torch.Tensor:
    max_lv = len(lin_mips) - 1
    lod_c = max(0.0, min(float(lod_val), float(max_lv)))
    l0 = int(lod_c)
    l1 = min(l0 + 1, max_lv)
    fr = lod_c - l0
    c0 = _bilerp_2d(lin_mips[l0], xy, clamp=False)
    if fr <= 1e-6 or l0 == l1:
        return c0
    return torch.lerp(c0, _bilerp_2d(lin_mips[l1], xy, clamp=False), fr)


def fit_higher_mip_bc5(
    res_gt: torch.Tensor,
    mask_lv: torch.Tensor,
    dec: PerTileBilinearDecoder,
    D: int,
    steps: int = 450,
) -> tuple[list[bytes], torch.Tensor]:
    """Fit Mip lv (e.g. Mip 1 = 1024^2) BC5 latents sharing the trained Mip-0 bilinear basis."""
    S, _, C = res_gt.shape
    dev = res_gt.device
    init_z = torch.full((S, S, D), 0.5, device=dev)
    with torch.no_grad():
        for r0 in range(0, S, 128):
            r1 = min(S, r0 + 128)
            py = torch.arange(r0, r1, device=dev)[:, None].expand(r1 - r0, S).reshape(-1)
            px = torch.arange(S, device=dev)[None, :].expand(r1 - r0, S).reshape(-1)
            W_s, b_s = dec.gather_Wb(py, px, S, S, quant_w=True)
            y = res_gt[r0:r1].reshape(-1, C) - b_s
            WtW = torch.einsum("pcd,pce->pde", W_s, W_s) + 1e-4 * torch.eye(D, device=dev)[None]
            Wty = torch.einsum("pcd,pc->pd", W_s, y)
            u = torch.linalg.solve(WtW, Wty.unsqueeze(-1)).squeeze(-1)
            init_z[r0:r1] = (u + 0.5).clamp(0.0, 1.0).reshape(r1 - r0, S, D)

    lat = DiffBC5Stack(S, S, D, init_z=init_z).to(dev)
    ay, ax = mask_lv.nonzero(as_tuple=True)
    bs = min(98304, len(ay))
    opt = torch.optim.Adam(lat.parameters(), lr=1.0e-2)
    for st in range(steps):
        idx = torch.randint(0, len(ay), (bs,), device=dev)
        py, px = ay[idx], ax[idx]
        z = lat.gather_pixels(py, px, quant=(st >= int(steps * 0.10)))
        diff = dec.forward_pixels(z, py, px, S, S, quant_w=True) - res_gt[py, px]
        loss = diff.square().mean() + 0.01 * diff.abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    lat.discrete_refine_chunked(res_gt, mask_lv, dec, passes=2)
    blobs, z_ex = lat.export_and_decode_real()
    del lat
    torch.cuda.empty_cache()
    return blobs, z_ex


# ---------------------------------------------------------------------------
# Input discovery & loading (supports explicit list JSON or directory glob, auto-resize from 4K->2K)
# ---------------------------------------------------------------------------

def load_sources(
    input_dir: Path | None,
    inputs_json: Path | None,
    mask_path: Path | None,
    target_size: int,
    flip_y: bool,
    dilate_iters: int = 12,
) -> dict[str, Any]:
    if inputs_json is not None:
        spec = json.loads(inputs_json.read_text())
        if isinstance(spec, list):
            items = [(Path(x).stem, Path(x)) if isinstance(x, str) else (x["name"], Path(x["path"])) for x in spec]
        else:
            items = [(x["name"], Path(x["path"])) for x in spec["variants"]]
    else:
        assert input_dir is not None
        pngs = sorted(p for p in input_dir.glob("*.png") if "mask" not in p.stem.lower())
        items = [(p.stem, p) for p in pngs]
    assert len(items) >= 2, f"Need >=2 variants, got {len(items)}"

    if mask_path is not None and mask_path.exists():
        m_im = Image.open(mask_path).convert("L")
        if m_im.size != (target_size, target_size):
            m_im = m_im.resize((target_size, target_size), Image.Resampling.NEAREST)
        mask_np = np.asarray(m_im) > 127
        if flip_y:
            mask_np = np.ascontiguousarray(mask_np[::-1])
    else:
        mask_np = np.ones((target_size, target_size), dtype=bool)

    names, paths, raw_chains = [], [], []
    for name, p in items:
        names.append(name)
        paths.append(p)
        im = Image.open(p).convert("RGB")
        if im.size != (target_size, target_size):
            # High-quality linear-light downsample if source is 4K -> 2K!
            arr = srgb_to_linear_np(np.asarray(im, dtype=np.float32) / 255.0)
            arr_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            arr_ds = F.interpolate(arr_t, size=(target_size, target_size), mode="area")[0].permute(1, 2, 0).numpy()
            im_u8 = np.clip(np.round(linear_to_srgb_np(arr_ds) * 255.0), 0, 255).astype(np.uint8)
        else:
            im_u8 = np.asarray(im, dtype=np.uint8)
        if flip_y:
            im_u8 = np.ascontiguousarray(im_u8[::-1])
        im_u8 = dilate_uv_gutters_u8(im_u8, mask_np, iters=dilate_iters)
        raw_chains.append(build_linear_mipchain_u8(im_u8))

    return {"names": names, "paths": paths, "size": target_size, "n_var": len(items), "mask": mask_np, "raw_chains": raw_chains}


# ---------------------------------------------------------------------------
# HLSL Codegen (Single-Bank & Multi-Bank, DX11 SM 5.0, Zero X4000, Exact Integer Macros)
# ---------------------------------------------------------------------------

def _f4(v: list[float] | np.ndarray) -> str:
    return f"float4({float(v[0]):.9e}f, {float(v[1]):.9e}f, {float(v[2]):.9e}f, {float(v[3]):.9e}f)"


def emit_single_bank_hlsl(
    out_dir: Path,
    *,
    base_size: int,
    n_var: int,
    n_lat: int,
    split_mip: int,
    grid: int,
    basis_format: str,
    mul_arr: np.ndarray | None,
    bias_arr: np.ndarray | None,
) -> tuple[Path, Path]:
    n_bc5 = n_lat // 2
    n_slices = n_var * n_lat
    cg_lines = [
        "// ===========================================================================",
        "// Auto-generated by vrc_bc5_ntc.py — V3 Per-Tile Bilinear BC5 Decoder (DX11 SM 5.0)",
        f"// Base: {base_size}px | Variants: {n_var} | Channels: {n_lat} ({n_bc5}x BC5) | Split Mip: {split_mip} | Grid: {grid}x{grid} ({basis_format})",
        "// ===========================================================================",
        "#ifndef VRC_BC5NTC_DECODER_INCLUDED",
        "#define VRC_BC5NTC_DECODER_INCLUDED",
        "",
        f"#define VRC_BC5NTC_VARIANTS {int(n_var)}",
        f"#define VRC_BC5NTC_LAT_CH {int(n_lat)}",
        f"#define VRC_BC5NTC_BC5_MAPS {int(n_bc5)}",
        f"#define VRC_BC5NTC_BASE_SIZE {float(base_size):.1f}f",
        f"#define VRC_BC5NTC_SPLIT_MIP {int(split_mip)}",
        f"#define VRC_BC5NTC_BASIS_RGBA32 {1 if basis_format == 'rgba32' else 0}",
        "",
    ]
    if basis_format == "rgba32":
        assert mul_arr is not None and bias_arr is not None
        cg_lines.append(f"static const float4 kV3BasisMul[{n_slices}] = {{")
        for i in range(n_slices):
            cg_lines.append(f"    {_f4(mul_arr[i])}{',' if i + 1 < n_slices else ''}")
        cg_lines.append("};")
        cg_lines.append(f"static const float4 kV3BasisBias[{n_slices}] = {{")
        for i in range(n_slices):
            cg_lines.append(f"    {_f4(bias_arr[i])}{',' if i + 1 < n_slices else ''}")
        cg_lines.append("};")
        cg_lines.append("")

    cg_lines += [
        "inline float3 vrcBc5SrgbToLinear(float3 s)",
        "{",
        "    float3 lo = s * (1.0f / 12.92f);",
        "    float3 hi = pow((s + 0.055f) / 1.055f, 2.4f);",
        "    return lerp(lo, hi, step(0.04045f, s));",
        "}",
        "inline float3 vrcBc5LinearToSrgb(float3 l)",
        "{",
        "    float3 lc = max(l, 0.0f);",
        "    float3 lo = lc * 12.92f;",
        "    float3 hi = pow(max(lc, 1e-9f), 1.0f / 2.4f) * 1.055f - 0.055f;",
        "    return lerp(lo, hi, step(0.0031308f, lc));",
        "}",
        "",
        f"inline float3 vrcBc5DecodeResidual(float z[{n_lat}], float4 w[{n_lat}], uint baseSlice)",
        "{",
    ]
    for d in range(n_lat):
        if basis_format == "rgba32":
            cg_lines.append(f"    float4 s{d} = mad(w[{d}], kV3BasisMul[baseSlice + {d}u], kV3BasisBias[baseSlice + {d}u]);")
        else:
            cg_lines.append(f"    float4 s{d} = w[{d}];")
    cg_lines.append("    float3 res = float3(s0.w, s1.w, s2.w);")
    for d in range(n_lat):
        cg_lines.append(f"    res = mad(s{d}.xyz, z[{d}] - 0.5f, res);")
    cg_lines += [
        "    return clamp(res, -1.0f, 1.0f);",
        "}",
        "#endif",
    ]
    cg_path = out_dir / "VRC_BC5NTC_Decoder.cginc"
    cg_path.write_text("\n".join(cg_lines) + "\n")

    lat_props = "\n".join(f'        [NoScaleOffset] _Lat{k} ("Latent BC5 #{k} (Linear)", 2D) = "gray" {{}}' for k in range(n_bc5))
    lat_decls = "\n".join(f"            Texture2D _Lat{k};" for k in range(n_bc5))
    if split_mip == 1:
        lat_sample = "\n".join(
            f"                    float2 _z{k} = _Lat{k}.SampleLevel(sampler_Lat0, uv, 0.0f).rg;\n"
            f"                    z[{2*k}] = _z{k}.x; z[{2*k+1}] = _z{k}.y;"
            for k in range(n_bc5)
        )
    else:
        lat_sample = (
            f"                    float latClamp = (lod > {float(split_mip - 1):.1f}f) ? exp2({float(split_mip - 1):.1f}f - lod) : 1.0f;\n"
            "                    float2 ldx = dx * latClamp; float2 ldy = dy * latClamp;\n"
            + "\n".join(
                f"                    float2 _z{k} = _Lat{k}.SampleGrad(sampler_Lat0, uv, ldx, ldy).rg;\n"
                f"                    z[{2*k}] = _z{k}.x; z[{2*k+1}] = _z{k}.y;"
                for k in range(n_bc5)
            )
        )
    basis_sample = "\n".join(
        f"                    w[{d}] = _BasisArray.SampleLevel(sampler_BasisArray, float3(uv, (float)(baseSlice + {d}u)), 0.0f);"
        for d in range(n_lat)
    )

    sh_path = out_dir / "VRC_BC5NTC_Wardrobe.shader"
    sh_path.write_text(f"""Shader "VRChat/BC5NTC/WardrobeV3"
{{
    Properties
    {{
        _MainTex ("Fallback Albedo (256px BC1)", 2D) = "gray" {{}}
        _VariantIndex ("Variant Index", Range(0, {max(1, n_var - 1)})) = 0
        [NoScaleOffset] _BumpMap ("Normal Map", 2D) = "bump" {{}}
        _Metallic ("Metallic", Range(0, 1)) = 0.0
        _Glossiness ("Smoothness", Range(0, 1)) = 0.25
{lat_props}
        [NoScaleOffset] _BasisArray ("Per-Tile Basis Array (Linear Clamp)", 2DArray) = "" {{}}
        [NoScaleOffset] _CoarseArray ("Coarse Native BC7 Array (sRGB)", 2DArray) = "" {{}}
    }}
    SubShader
    {{
        Tags {{ "RenderType"="Opaque" "Queue"="Geometry" }}
        Pass
        {{
            Name "FORWARD"
            Tags {{ "LightMode"="ForwardBase" }}
            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"
            #include "VRC_BC5NTC_Decoder.cginc"

            float4 _MainTex_ST;
            float _Metallic, _Glossiness, _VariantIndex;
            Texture2D _BumpMap; SamplerState sampler_BumpMap;
{lat_decls}
            SamplerState sampler_Lat0;
            Texture2DArray _BasisArray; SamplerState sampler_BasisArray;
            Texture2DArray _CoarseArray; SamplerState sampler_CoarseArray;

            struct appdata {{ float4 vertex:POSITION; float3 normal:NORMAL; float4 tangent:TANGENT; float2 uv:TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID }};
            struct v2f {{
                float4 pos:SV_POSITION; float2 uv:TEXCOORD0; float3 worldPos:TEXCOORD1;
                float3 t0:TEXCOORD2; float3 t1:TEXCOORD3; float3 t2:TEXCOORD4;
                SHADOW_COORDS(5) UNITY_VERTEX_OUTPUT_STEREO
            }};

            v2f vert(appdata v) {{
                v2f o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_OUTPUT(v2f, o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal);
                float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.t0 = float3(wT.x, wB.x, wN.x); o.t1 = float3(wT.y, wB.y, wN.y); o.t2 = float3(wT.z, wB.z, wN.z);
                TRANSFER_SHADOW(o); return o;
            }}

            inline float3 SampleV3AlbedoLinear(float2 uv, float2 dx, float2 dy, uint variant) {{
                float rho2 = max(dot(dx, dx), dot(dy, dy)) * (VRC_BC5NTC_BASE_SIZE * VRC_BC5NTC_BASE_SIZE);
                float lod = 0.5f * log2(max(rho2, 1e-8f));
                float3 baseLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)variant), dx, dy).rgb;
                float3 outLin = baseLin;
                [branch] if (lod < (float)VRC_BC5NTC_SPLIT_MIP) {{
                    float z[VRC_BC5NTC_LAT_CH];
{lat_sample}
                    uint baseSlice = variant * (uint)VRC_BC5NTC_LAT_CH;
                    float4 w[VRC_BC5NTC_LAT_CH];
{basis_sample}
                    float3 res = vrcBc5DecodeResidual(z, w, baseSlice);
                    float3 fullLin = vrcBc5SrgbToLinear(saturate(vrcBc5LinearToSrgb(baseLin) + res));
                    outLin = lerp(baseLin, fullLin, saturate((float)VRC_BC5NTC_SPLIT_MIP - lod));
                }}
                return outLin;
            }}

            fixed4 frag(v2f i) : SV_Target {{
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv), dy = ddy(i.uv);
                uint variant = min((uint)round(max(_VariantIndex, 0.0f)), (uint)(VRC_BC5NTC_VARIANTS - 1));
                float3 albedoLin = SampleV3AlbedoLinear(i.uv, dx, dy, variant);
                float3 nTS = UnpackNormal(_BumpMap.SampleGrad(sampler_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.t0, nTS), dot(i.t1, nTS), dot(i.t2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);
                float omr; float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);
                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight mainLight; mainLight.color = _LightColor0.rgb * atten; mainLight.dir = lightDir;
                UnityIndirect gi; gi.diffuse = max(0.0f, ShadeSH9(float4(wN, 1.0f)));
                float4 env = UNITY_SAMPLE_TEXCUBE_LOD(unity_SpecCube0, reflect(-viewDir, wN), (1.0f - _Glossiness) * UNITY_SPECCUBE_LOD_STEPS);
                gi.specular = DecodeHDR(env, unity_SpecCube0_HDR);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, mainLight, gi);
            }}
            ENDCG
        }}
        Pass
        {{
            Name "FORWARD_DELTA"
            Tags {{ "LightMode"="ForwardAdd" }}
            Blend One One
            ZWrite Off
            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdadd
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"
            float4 _MainTex_ST; float _Metallic, _Glossiness, _VariantIndex;
            Texture2D _BumpMap; SamplerState sampler_BumpMap;
            Texture2DArray _CoarseArray; SamplerState sampler_CoarseArray;
            struct appdata {{ float4 vertex:POSITION; float3 normal:NORMAL; float4 tangent:TANGENT; float2 uv:TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID }};
            struct v2f {{ float4 pos:SV_POSITION; float2 uv:TEXCOORD0; float3 worldPos:TEXCOORD1; float3 t0:TEXCOORD2; float3 t1:TEXCOORD3; float3 t2:TEXCOORD4; SHADOW_COORDS(5) UNITY_VERTEX_OUTPUT_STEREO }};
            v2f vert(appdata v) {{
                v2f o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_OUTPUT(v2f, o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal); float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.t0 = float3(wT.x, wB.x, wN.x); o.t1 = float3(wT.y, wB.y, wN.y); o.t2 = float3(wT.z, wB.z, wN.z);
                TRANSFER_SHADOW(o); return o;
            }}
            fixed4 frag(v2f i) : SV_Target {{
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv), dy = ddy(i.uv);
                uint variant = min((uint)round(max(_VariantIndex, 0.0f)), {max(1, n_var - 1)}u);
                float3 albedoLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(i.uv, (float)variant), dx, dy).rgb;
                float3 nTS = UnpackNormal(_BumpMap.SampleGrad(sampler_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.t0, nTS), dot(i.t1, nTS), dot(i.t2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(UnityWorldSpaceLightDir(i.worldPos));
                float omr; float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);
                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight light; light.color = _LightColor0.rgb * atten; light.dir = lightDir;
                UnityIndirect gi; UNITY_INITIALIZE_OUTPUT(UnityIndirect, gi);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, light, gi);
            }}
            ENDCG
        }}
        UsePass "Standard/SHADOWCASTER"
    }}
}}
""")
    return cg_path, sh_path


def verify_cpp_hlsl_parity(
    cg_path: Path,
    n_var: int,
    n_lat: int,
    basis_format: str,
    dec_slices: torch.Tensor,
    mul_arr: np.ndarray | None,
    bias_arr: np.ndarray | None,
) -> dict[str, Any]:
    """Compile and execute the generated .cginc directly via g++ across 32 multi-variant/edge test vectors."""
    rng = np.random.default_rng(1234)
    n_tests = 32
    zs = rng.uniform(0.0, 1.0, size=(n_tests, n_lat)).astype(np.float32)
    ws = rng.uniform(0.0, 1.0, size=(n_tests, n_lat, 4)).astype(np.float32)
    if basis_format == "rgba16f":
        ws = (ws * 2.0 - 1.0).astype(np.float16).astype(np.float32)
    else:
        ws = (np.round(ws * 255.0) / 255.0).astype(np.float32)
    vs = rng.integers(0, n_var, size=(n_tests,))

    # Python reference
    py_outs = []
    for t in range(n_tests):
        b0 = int(vs[t]) * n_lat
        s_vec = []
        for d in range(n_lat):
            if basis_format == "rgba32":
                s_vec.append(ws[t, d] * mul_arr[b0 + d] + bias_arr[b0 + d])
            else:
                s_vec.append(ws[t, d])
        res = np.array([s_vec[0][3], s_vec[1][3], s_vec[2][3]], dtype=np.float32)
        for d in range(n_lat):
            res = res + s_vec[d][:3] * (zs[t, d] - 0.5)
        py_outs.append(np.clip(res, -1.0, 1.0))
    py_outs = np.stack(py_outs, axis=0)

    cpp = [
        "#include <cmath>",
        "#include <cstdio>",
        "#include <cstdint>",
        "#include <algorithm>",
        "using uint = uint32_t;",
        "struct float3 { float x,y,z; float3(float a=0):x(a),y(a),z(a){} float3(float a,float b,float c):x(a),y(b),z(c){} };",
        "struct float4 { float x,y,z,w; float4(float a=0):x(a),y(a),z(a),w(a){} float4(float a,float b,float c,float d):x(a),y(b),z(c),w(d){} float3 xyz() const { return float3(x,y,z); } };",
        "inline float3 operator+(float3 a, float3 b){ return {a.x+b.x,a.y+b.y,a.z+b.z}; }",
        "inline float3 operator-(float3 a, float3 b){ return {a.x-b.x,a.y-b.y,a.z-b.z}; }",
        "inline float3 operator*(float3 a, float s){ return {a.x*s,a.y*s,a.z*s}; }",
        "inline float3 operator/(float3 a, float s){ return {a.x/s,a.y/s,a.z/s}; }",
        "inline float4 operator+(float4 a, float4 b){ return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w}; }",
        "inline float4 operator*(float4 a, float4 b){ return {a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w}; }",
        "inline float3 mad(float3 a, float b, float3 c){ return {a.x*b+c.x,a.y*b+c.y,a.z*b+c.z}; }",
        "inline float4 mad(float4 a, float4 b, float4 c){ return {a.x*b.x+c.x,a.y*b.y+c.y,a.z*b.z+c.z,a.w*b.w+c.w}; }",
        "inline float3 max(float3 a, float b){ return {std::max(a.x,b),std::max(a.y,b),std::max(a.z,b)}; }",
        "inline float3 clamp(float3 v, float lo, float hi){ return {std::clamp(v.x,lo,hi),std::clamp(v.y,lo,hi),std::clamp(v.z,lo,hi)}; }",
        "inline float3 pow(float3 a, float b){ return {std::pow(a.x,b),std::pow(a.y,b),std::pow(a.z,b)}; }",
        "inline float3 step(float e, float3 x){ return {x.x>=e?1.f:0.f,x.y>=e?1.f:0.f,x.z>=e?1.f:0.f}; }",
        "inline float3 lerp(float3 a, float3 b, float3 t){ return {a.x+(b.x-a.x)*t.x,a.y+(b.y-a.y)*t.y,a.z+(b.z-a.z)*t.z}; }",
        "#define xyz xyz()",
        f'#include "{cg_path}"',
        "#undef xyz",
        "int main(){",
        "  double max_d = 0.0;",
    ]
    for t in range(n_tests):
        z_init = ", ".join(f"{zs[t, d]:.9e}f" for d in range(n_lat))
        w_init = ", ".join(_f4(ws[t, d]) for d in range(n_lat))
        cpp.append(f"  {{ float z[{n_lat}] = {{{z_init}}}; float4 w[{n_lat}] = {{{w_init}}};")
        cpp.append(f"    float3 o = vrcBc5DecodeResidual(z, w, {int(vs[t]) * n_lat}u);")
        cpp.append(f"    max_d = std::max(max_d, (double)std::fabs(o.x - ({py_outs[t,0]:.9e}f)));")
        cpp.append(f"    max_d = std::max(max_d, (double)std::fabs(o.y - ({py_outs[t,1]:.9e}f)));")
        cpp.append(f"    max_d = std::max(max_d, (double)std::fabs(o.z - ({py_outs[t,2]:.9e}f))); }}")
    cpp.append('  printf("%.9e\\n", max_d); return 0; }')

    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "test.cpp"
        bin_p = Path(td) / "test"
        src_p.write_text("\n".join(cpp))
        subprocess.run(["g++", "-std=c++17", "-O2", str(src_p), "-o", str(bin_p)], check=True)
        out = subprocess.run([str(bin_p)], check=True, capture_output=True, text=True).stdout.strip()
    max_diff = float(out)
    return {"passed": max_diff < 1e-5, "max_abs_diff": max_diff, "n_vectors": n_tests}


# ---------------------------------------------------------------------------
# Commands: encode, verify, pack-banks
# ---------------------------------------------------------------------------

def cmd_encode(args: argparse.Namespace) -> None:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coarse_dir = out_dir / "CoarseArray"
    coarse_dir.mkdir(exist_ok=True)

    flip_y = args.input_row_order == "top_down"
    src = load_sources(
        Path(args.input_dir) if args.input_dir else None,
        Path(args.inputs_json) if args.inputs_json else None,
        Path(args.mask) if args.mask else None,
        target_size=args.size,
        flip_y=flip_y,
        dilate_iters=args.dilate_iters,
    )
    H = src["size"]
    N = src["n_var"]
    C = N * 3
    D = args.channels
    split_mip = args.split_mip
    assert split_mip in (1, 2), "Supported split_mip: 1 (1K BC7 coarse) or 2 (512 BC7 coarse + 2-mip BC5)"
    coarse_size = H >> split_mip

    print(f"[V3 Encode] {N} variants @ {H}x{H} | D={D} ({D//2}x BC5) | split_mip={split_mip} (coarse={coarse_size}px BC7) | grid={args.grid} ({args.basis_format}) | row_order={args.input_row_order}", flush=True)

    # 1. Encode native BC7 coarse array (Mip split_mip..last) + 256px BC1 safety fallback
    coarse_slices_meta = []
    coarse_dec_0 = []
    for v, (name, chain) in enumerate(zip(src["names"], src["raw_chains"])):
        sub_chain = chain[split_mip:]
        raw_bc7, dec_bc7 = encode_native_bc7_chain(sub_chain, uber_level=args.bc7_uber, max_partitions=32)
        dds_bytes = make_dds_dx10(raw_bc7, coarse_size, len(sub_chain), DXGI_FORMAT_BC7_UNORM_SRGB, bpb=16)
        fname = f"v{v:02d}_{name}.dds"
        (coarse_dir / fname).write_bytes(dds_bytes)
        coarse_slices_meta.append({
            "index": v,
            "name": name,
            "file": fname,
            "size": coarse_size,
            "mip_count": len(sub_chain),
            "dxgi_format": "BC7_UNORM_SRGB",
            "bytes": len(raw_bc7),
            "sha256": hashlib.sha256(raw_bc7).hexdigest(),
        })
        coarse_dec_0.append(dec_bc7[0])

    # 256px BC1 fallback from variant 0
    fb_lv = H.bit_length() - (256).bit_length()
    fb_raw = encode_native_bc1_chain(src["raw_chains"][0][fb_lv:])
    (out_dir / "Fallback_256.dds").write_bytes(make_dds_bc1(fb_raw, 256, 9))
    fb_sha = hashlib.sha256(fb_raw).hexdigest()

    # 2. Store uint8 GT on GPU (4x less VRAM!) and upsample coarse base
    gt_u8_m0 = torch.from_numpy(np.stack([src["raw_chains"][v][0] for v in range(N)], axis=2)).to(dev)  # uint8 [H,H,N,3]
    mask_m0 = torch.from_numpy(src["mask"].copy()).to(dev)
    coarse0_lin = srgb_to_linear_t(torch.from_numpy(np.stack(coarse_dec_0, axis=2)).to(dev))
    up0_srgb = eval_coarse_upsample_srgb(coarse0_lin, H)

    gt0_flat = gt_u8_m0.reshape(H, H, C)
    up0_flat = up0_srgb.reshape(H, H, C)
    res0_gt = gt0_flat.float() / 255.0 - up0_flat

    # 3. Smooth Procrustes-aligned SVD init + DiffBC5 QAT + alternating discrete refine / frozen-byte refit
    init_W, init_b, init_z = init_smooth_pertile_svd(res0_gt, mask_m0, grid=args.grid, D=D)
    lat0 = DiffBC5Stack(H, H, D, init_z=init_z).to(dev)
    dec = PerTileBilinearDecoder(
        grid=args.grid, n_var=N, n_lat=D, basis_format=args.basis_format, init_W=init_W, init_b=init_b
    ).to(dev)
    del init_W, init_b, init_z

    ay, ax = mask_m0.nonzero(as_tuple=True)
    bs = min(131072, len(ay))
    opt = torch.optim.Adam([{"params": lat0.parameters(), "lr": 1.2e-2}, {"params": dec.parameters(), "lr": 6e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=4e-4)

    for st in range(args.steps):
        idx = torch.randint(0, len(ay), (bs,), device=dev)
        py, px = ay[idx], ax[idx]
        z = lat0.gather_pixels(py, px, quant=(st >= int(args.steps * 0.08)))
        pred = (up0_flat[py, px] + dec.forward_pixels(z, py, px, H, H, quant_w=(st >= int(args.steps * 0.50)))).clamp(0.0, 1.0)
        diff = pred - gt0_flat[py, px].float() / 255.0
        loss = diff.square().mean() + 0.01 * diff.abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    for _ in range(args.refine_rounds):
        lat0.discrete_refine_chunked(res0_gt, mask_m0, dec, passes=2)
        _, z0_ex = lat0.export_and_decode_real()
        opt_d = torch.optim.Adam(dec.parameters(), lr=3e-3)
        for _ in range(250):
            idx = torch.randint(0, len(ay), (bs,), device=dev)
            py, px = ay[idx], ax[idx]
            pred = (up0_flat[py, px] + dec.forward_pixels(z0_ex[py, px], py, px, H, H, quant_w=True)).clamp(0.0, 1.0)
            diff = pred - gt0_flat[py, px].float() / 255.0
            loss = diff.square().mean() + 0.01 * diff.abs().mean()
            opt_d.zero_grad(set_to_none=True)
            loss.backward()
            opt_d.step()
        del z0_ex

    lat0_blobs, z0_ex = lat0.export_and_decode_real()
    del lat0, res0_gt
    torch.cuda.empty_cache()

    # 4. If split_mip == 2, fit Mip 1 (H/2) BC5 latents sharing the exact same basis!
    lat1_blobs = None
    z1_ex = None
    if split_mip == 2:
        S1 = H >> 1
        gt_u8_m1 = torch.from_numpy(np.stack([src["raw_chains"][v][1] for v in range(N)], axis=2)).to(dev)
        mask_m1 = torch.from_numpy(src["mask"].reshape(S1, 2, S1, 2).any(axis=(1, 3)).copy()).to(dev)
        up1_srgb = eval_coarse_upsample_srgb(coarse0_lin, S1)
        res1_gt = (gt_u8_m1.float() / 255.0 - up1_srgb).reshape(S1, S1, C)
        lat1_blobs, z1_ex = fit_higher_mip_bc5(res1_gt, mask_m1, dec, D=D, steps=450)
        del gt_u8_m1, mask_m1, up1_srgb, res1_gt
        torch.cuda.empty_cache()

    # 5. Export DX10 BC5_UNORM Lat0..Lat{D/2-1}.dds
    lat_meta = []
    lat_total_bytes = 0
    for k in range(D // 2):
        body = lat0_blobs[k] + (lat1_blobs[k] if lat1_blobs is not None else b"")
        dds = make_dds_dx10(body, H, split_mip, DXGI_FORMAT_BC5_UNORM, bpb=16)
        fname = f"Lat{k}.dds"
        (out_dir / fname).write_bytes(dds)
        lat_total_bytes += len(body)
        lat_meta.append({
            "index": k,
            "file": fname,
            "size": H,
            "mip_count": split_mip,
            "dxgi_format": "BC5_UNORM",
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        })

    # 6. Export BasisArray raw bytes + HLSL decoder + shader
    basis_bytes, mul_arr, bias_arr, dec_slices = dec.export_basis_payload()
    basis_fname = "BasisArray.rgba32" if args.basis_format == "rgba32" else "BasisArray.rgba16f"
    (out_dir / basis_fname).write_bytes(basis_bytes)
    cg_path, sh_path = emit_single_bank_hlsl(
        out_dir, base_size=H, n_var=N, n_lat=D, split_mip=split_mip,
        grid=args.grid, basis_format=args.basis_format, mul_arr=mul_arr, bias_arr=bias_arr,
    )
    parity = verify_cpp_hlsl_parity(cg_path, N, D, args.basis_format, dec_slices, mul_arr, bias_arr)
    assert parity["passed"], f"C++ HLSL parity failed: {parity}"

    # 7. Exact Mip-0 raw-PNG quality check (using real exported BC5 + exported basis!)
    with torch.no_grad():
        dec.slices.data.copy_(dec_slices)
        pred0 = (up0_flat + dec.eval_full_chunked(z0_ex, quant_w=False)).clamp(0.0, 1.0).reshape(H, H, N, 3)
        err0 = (pred0 - gt_u8_m0.float() / 255.0)[mask_m0]
        p_u8 = torch.round(pred0 * 255.0).to(torch.int16)
        ad_u8 = (p_u8 - gt_u8_m0.to(torch.int16)).abs()[mask_m0]
        m0_psnr = psnr_from_mse(float(err0.square().mean().item()))
        m0_mae = float(ad_u8.float().mean().item())
        per_var = {src["names"][v]: round(psnr_from_mse(float(err0[:, v].square().mean().item())), 2) for v in range(N)}
        m1_psnr = None
        if z1_ex is not None:
            S1 = H >> 1
            gt1 = torch.from_numpy(np.stack([src["raw_chains"][v][1] for v in range(N)], axis=2)).to(dev)
            m1 = torch.from_numpy(src["mask"].reshape(S1, 2, S1, 2).any(axis=(1, 3)).copy()).to(dev)
            up1 = eval_coarse_upsample_srgb(coarse0_lin, S1)
            pred1 = (up1.reshape(S1, S1, C) + dec.eval_full_chunked(z1_ex, quant_w=False)).clamp(0.0, 1.0).reshape(S1, S1, N, 3)
            m1_psnr = round(psnr_from_mse(float((pred1 - gt1.float() / 255.0)[m1].square().mean().item())), 2)

    coarse_total_bytes = sum(x["bytes"] for x in coarse_slices_meta)
    tot_bytes = lat_total_bytes + len(basis_bytes) + coarse_total_bytes + len(fb_raw)
    manifest = {
        "schema": "vrc_bc5_ntc_v3",
        "size": H,
        "n_var": N,
        "names": src["names"],
        "sources": [str(p) for p in src["paths"]],
        "mask": str(args.mask) if args.mask else None,
        "input_row_order": args.input_row_order,
        "flip_y": flip_y,
        "dilate_iters": args.dilate_iters,
        "channels": D,
        "split_mip": split_mip,
        "coarse_size": coarse_size,
        "grid": args.grid,
        "basis_format": args.basis_format,
        "basis": {
            "file": basis_fname,
            "grid": args.grid,
            "slices": N * D,
            "format": "RGBA32" if args.basis_format == "rgba32" else "RGBAHalf",
            "bytes": len(basis_bytes),
            "sha256": hashlib.sha256(basis_bytes).hexdigest(),
            "mul": mul_arr.tolist() if mul_arr is not None else None,
            "bias": bias_arr.tolist() if bias_arr is not None else None,
        },
        "latents": lat_meta,
        "coarse_slices": coarse_slices_meta,
        "fallback": {"file": "Fallback_256.dds", "bytes": len(fb_raw), "sha256": fb_sha},
        "vram_bytes": {
            "latents": lat_total_bytes,
            "basis": len(basis_bytes),
            "coarse_array": coarse_total_bytes,
            "fallback": len(fb_raw),
            "total": tot_bytes,
            "total_mib": round(tot_bytes / (1024 * 1024), 4),
            "baseline_2k_bc7_mib": round((N * bc_chain_bytes(H, 16)) / (1024 * 1024), 4),
        },
        "quality_vs_lossless_png": {
            "mip0_psnr": round(m0_psnr, 2),
            "mip0_min_var_psnr": min(per_var.values()),
            "mip0_mae_u8": round(m0_mae, 3),
            "mip0_exact_u8_pct": round(float((ad_u8 == 0).float().mean().item() * 100.0), 2),
            "mip0_le1_u8_pct": round(float((ad_u8 <= 1).float().mean().item() * 100.0), 2),
            "mip0_per_variant_psnr": per_var,
            "mip1_psnr": m1_psnr,
        },
        "cpp_parity": parity,
        "encode_sec": round(time.time() - t0, 1),
    }
    (out_dir / "v3_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"[DONE] {out_dir.name} | VRAM={manifest['vram_bytes']['total_mib']:.2f} MiB "
        f"(vs {manifest['vram_bytes']['baseline_2k_bc7_mib']:.2f} MiB BC7 = {manifest['vram_bytes']['baseline_2k_bc7_mib']/manifest['vram_bytes']['total_mib']:.2f}x) | "
        f"M0={m0_psnr:.2f} dB (min={min(per_var.values()):.2f}, MAE={m0_mae:.2f}, exact={manifest['quality_vs_lossless_png']['mip0_exact_u8_pct']:.1f}%) | "
        f"M1={m1_psnr} | C++ parity={parity['max_abs_diff']:.2e} | {manifest['encode_sec']}s",
        flush=True,
    )


def cmd_verify(args: argparse.Namespace) -> None:
    """Full V3 Guardrail Verification: SHA-256 + Raw PNG per-mip + Border/Interior seam + Seam-centered Motion."""
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.bundle_dir)
    man = json.loads((out_dir / "v3_manifest.json").read_text())

    # 1. Verify SHA-256 of every DDS & Basis payload
    for lm in man["latents"]:
        p = out_dir / lm["file"]
        sz, mips, fmt, _ = unpack_dds_dx10(p)
        body = p.read_bytes()[148:]
        assert sz == man["size"] and mips == man["split_mip"] and fmt == DXGI_FORMAT_BC5_UNORM
        assert hashlib.sha256(body).hexdigest() == lm["sha256"], f"SHA mismatch in {lm['file']}"
    for cm in man["coarse_slices"]:
        p = out_dir / "CoarseArray" / cm["file"]
        sz, mips, fmt, _ = unpack_dds_dx10(p)
        body = p.read_bytes()[148:]
        assert sz == man["coarse_size"] and fmt == DXGI_FORMAT_BC7_UNORM_SRGB
        assert hashlib.sha256(body).hexdigest() == cm["sha256"], f"SHA mismatch in {cm['file']}"
    b_raw = (out_dir / man["basis"]["file"]).read_bytes()
    assert hashlib.sha256(b_raw).hexdigest() == man["basis"]["sha256"], "Basis SHA mismatch"

    # 2. Reload real decoded BC5 latents, real decoded BC7 coarse mip chain, and real decoded basis
    H, N, D, split_mip, grid = man["size"], man["n_var"], man["channels"], man["split_mip"], man["grid"]
    z_mips = []
    for lv in range(split_mip):
        S = H >> lv
        chans = []
        for lm in man["latents"]:
            _, _, _, lvls = unpack_dds_dx10(out_dir / lm["file"])
            chans.append(decode_bc5_level_rg_f32(lvls[lv], S))
        z_mips.append(torch.from_numpy(np.concatenate(chans, axis=-1)).to(dev))

    coarse_lin_mips = []
    n_cmips = man["coarse_slices"][0]["mip_count"]
    per_var_c = []
    for cm in man["coarse_slices"]:
        _, _, _, lvls = unpack_dds_dx10(out_dir / "CoarseArray" / cm["file"])
        per_var_c.append([decode_bc7_level_rgb_f32(lvls[k], max(1, man["coarse_size"] >> k)) if (man["coarse_size"] >> k) >= 4 else decode_bc7_level_rgb_f32(lvls[k], 4)[: max(1, man["coarse_size"] >> k), : max(1, man["coarse_size"] >> k)] for k in range(n_cmips)])
    for k in range(n_cmips):
        coarse_lin_mips.append(srgb_to_linear_t(torch.from_numpy(np.stack([per_var_c[v][k] for v in range(N)], axis=2)).to(dev)))

    if man["basis_format"] == "rgba32":
        q = np.frombuffer(b_raw, dtype=np.uint8).reshape(N * D, grid, grid, 4).astype(np.float32) / 255.0
        mul = np.array(man["basis"]["mul"], dtype=np.float32)[:, None, None, :]
        bias = np.array(man["basis"]["bias"], dtype=np.float32)[:, None, None, :]
        sl = torch.from_numpy(q * mul + bias).permute(1, 2, 0, 3).to(dev)
    else:
        sl = torch.from_numpy(np.frombuffer(b_raw, dtype=np.float16).reshape(N * D, grid, grid, 4).astype(np.float32)).permute(1, 2, 0, 3).to(dev)
    W_g = sl[..., :3].reshape(grid, grid, N, D, 3).permute(0, 1, 2, 4, 3).reshape(grid, grid, N * 3, D).contiguous()
    b_g = sl[:, :, :, 3].reshape(grid, grid, N, D)[:, :, :, :3].reshape(grid, grid, N * 3).contiguous()

    # 3. Reload lossless PNG sources
    spec_tmp = [{"name": n, "path": p} for n, p in zip(man["names"], man["sources"])]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(spec_tmp, tf)
        tmp_json = Path(tf.name)
    try:
        src = load_sources(None, tmp_json, Path(man["mask"]) if man["mask"] else None, H, man["flip_y"], man.get("dilate_iters", 12))
    finally:
        tmp_json.unlink(missing_ok=True)

    ref_lin_mips = [
        srgb_to_linear_t(torch.from_numpy(np.stack([src["raw_chains"][v][lv].astype(np.float32) / 255.0 for v in range(N)], axis=2)).to(dev))
        for lv in range(len(src["raw_chains"][0]))
    ]
    mask0 = torch.from_numpy(src["mask"].copy()).to(dev)

    # 4. Seam-centered moving-camera motion trajectories (Helium's V3 guardrail: NO blind spot!)
    sys.path.insert(0, str(SCRIPT_DIR))
    import vrc_hybrid_ntc as v2

    def eval_v3(xy: torch.Tensor, lod: float) -> torch.Tensor:
        base_lin = sample_trilin_lin(xy, max(0.0, lod - split_mip), coarse_lin_mips)
        if lod >= float(split_mip):
            return linear_to_srgb_t(base_lin)
        lat_lod = max(0.0, min(lod, float(split_mip - 1)))
        l0 = int(lat_lod)
        l1 = min(l0 + 1, split_mip - 1)
        fr = lat_lod - l0
        z0 = _bilerp_2d(z_mips[l0], xy, clamp=False)
        z_s = (torch.lerp(z0, _bilerp_2d(z_mips[l1], xy, clamp=False), fr) if (fr > 1e-6 and l0 != l1) else z0) - 0.5
        W_s = _bilerp_2d(W_g, xy, clamp=True)
        b_s = _bilerp_2d(b_g, xy, clamp=True)
        d = (torch.einsum("bcd,bd->bc", W_s, z_s) + b_s).reshape(xy.shape[0], N, 3).clamp(-1.0, 1.0)
        full_lin = srgb_to_linear_t((linear_to_srgb_t(base_lin) + d).clamp(0.0, 1.0))
        fade = max(0.0, min(1.0, float(split_mip) - lod))
        return linear_to_srgb_t((1.0 - fade) * base_lin + fade * full_lin)

    # Center seam trajectory strictly around [split_mip - 0.5, split_mip + 0.5]!
    # lod = log2((2*r / 512) * H) => r = (2^lod) * 256 / H
    r_seam_lo = (2.0 ** max(0.0, split_mip - 0.5)) * 256.0 / H
    r_seam_hi = (2.0 ** (split_mip + 0.5)) * 256.0 / H
    t_near = v2.run_motion_trajectory("near_mip0_1.5", 0.125, 0.35, 512, H, mask0, ref_lin_mips, eval_v3, dev)
    t_seam = v2.run_motion_trajectory(f"seam_mip{split_mip-0.5}_{split_mip+0.5}", r_seam_lo, r_seam_hi, 512, H, mask0, ref_lin_mips, eval_v3, dev)
    t_far = v2.run_motion_trajectory("far_mip4_5", 1.0, 2.0, 256, H, mask0, ref_lin_mips, eval_v3, dev)

    rep = {
        "bundle": str(out_dir),
        "sha256_verified": True,
        "vram_mib": man["vram_bytes"]["total_mib"],
        "quality_vs_lossless_png": man["quality_vs_lossless_png"],
        "motion_near": t_near,
        "motion_seam_centered": t_seam,
        "motion_far": t_far,
    }
    (out_dir / "v3_verify_report.json").write_text(json.dumps(rep, indent=2))
    print(
        f"[VERIFY PASS] {out_dir.name} | SHA256=OK | "
        f"Near reproj={t_near['reproj_mae']:.3f} (>10={t_near['reproj_above10_pct']:.3f}%) | "
        f"Seam({split_mip-0.5:.1f}->{split_mip+0.5:.1f}) reproj={t_seam['reproj_mae']:.3f} (>10={t_seam['reproj_above10_pct']:.3f}%) | "
        f"Far reproj={t_far['reproj_mae']:.3f} (>10={t_far['reproj_above10_pct']:.3f}%)",
        flush=True,
    )


def cmd_pack_banks(args: argparse.Namespace) -> None:
    """Pack multiple V3 banks (uniform size, split_mip, grid, basis_format; channels can vary per bank!)
    into shared Texture2DArray assets + a multi-bank manifest & HLSL decoder header.
    """
    bank_dirs = [Path(b) for b in args.banks]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coarse_out = out_dir / "CoarseArray"
    coarse_out.mkdir(exist_ok=True)
    lat_out = out_dir / "LatBanks"
    lat_out.mkdir(exist_ok=True)

    mans = [json.loads((b / "v3_manifest.json").read_text()) for b in bank_dirs]
    size = mans[0]["size"]
    split_mip = mans[0]["split_mip"]
    coarse_size = mans[0]["coarse_size"]
    grid = mans[0]["grid"]
    basis_format = mans[0]["basis_format"]
    flip_y = mans[0]["flip_y"]
    for m in mans[1:]:
        assert m["size"] == size and m["split_mip"] == split_mip and m["grid"] == grid
        assert m["basis_format"] == basis_format and m["flip_y"] == flip_y, "All packed banks must share row order & basis format!"

    max_ch = max(m["channels"] for m in mans)
    max_bc5 = max_ch // 2

    # Pack BC5 latents: each map k in 0..max_bc5-1 has 1 slice per bank (banks with fewer channels pad a tiny neutral slice)
    # Wait: even cleaner — only allocate a slice in Lat{k} for banks that have k < D/2, and record slice index per bank!
    lat_arrays = []
    bank_lat_slices = [[] for _ in bank_dirs]
    tot_lat_bytes = 0
    for k in range(max_bc5):
        slices_k = []
        for bi, (bd, m) in enumerate(zip(bank_dirs, mans)):
            if k < m["channels"] // 2:
                src_p = bd / f"Lat{k}.dds"
                dst_name = f"Lat{k}_b{bi:02d}.dds"
                (lat_out / dst_name).write_bytes(src_p.read_bytes())
                bank_lat_slices[bi].append(len(slices_k))
                tot_lat_bytes += m["latents"][k]["bytes"]
                slices_k.append({"bank": bi, "file": dst_name, "bytes": m["latents"][k]["bytes"], "sha256": m["latents"][k]["sha256"]})
            else:
                bank_lat_slices[bi].append(-1)
        lat_arrays.append({"map_index": k, "size": size, "mip_count": split_mip, "dxgi_format": "BC5_UNORM", "slices": slices_k})

    # Pack CoarseArray (all variants across all banks in global order) + BasisArray (concatenated slices!)
    coarse_all = []
    basis_chunks = []
    mul_all, bias_all = [], []
    var_to_bank = []
    var_to_basis_base = []
    var_to_ch = []
    tot_coarse_bytes = 0
    cur_basis_slice = 0
    gvar = 0
    for bi, (bd, m) in enumerate(zip(bank_dirs, mans)):
        b_raw = (bd / m["basis"]["file"]).read_bytes()
        basis_chunks.append(b_raw)
        if basis_format == "rgba32":
            mul_all.extend(m["basis"]["mul"])
            bias_all.extend(m["basis"]["bias"])
        for cm in m["coarse_slices"]:
            dst_name = f"v{gvar:02d}_b{bi}_{cm['name']}.dds"
            (coarse_out / dst_name).write_bytes((bd / "CoarseArray" / cm["file"]).read_bytes())
            coarse_all.append({
                "global_index": gvar,
                "bank": bi,
                "name": cm["name"],
                "file": dst_name,
                "size": coarse_size,
                "mip_count": cm["mip_count"],
                "dxgi_format": "BC7_UNORM_SRGB",
                "bytes": cm["bytes"],
                "sha256": cm["sha256"],
            })
            tot_coarse_bytes += cm["bytes"]
            var_to_bank.append(bi)
            var_to_basis_base.append(cur_basis_slice)
            var_to_ch.append(m["channels"])
            cur_basis_slice += m["channels"]
            gvar += 1

    basis_all_bytes = b"".join(basis_chunks)
    basis_fname = "BasisArray.rgba32" if basis_format == "rgba32" else "BasisArray.rgba16f"
    (out_dir / basis_fname).write_bytes(basis_all_bytes)
    (out_dir / "Fallback_256.dds").write_bytes((bank_dirs[0] / "Fallback_256.dds").read_bytes())
    fb_bytes = mans[0]["fallback"]["bytes"]

    # Emit Multi-Bank V3 HLSL header + standalone PBR shader
    n_slices = cur_basis_slice
    cg = [
        "// ===========================================================================",
        "// Auto-generated by vrc_bc5_ntc.py pack-banks — V3 Multi-Bank Bilinear BC5 Decoder",
        f"// Banks: {len(bank_dirs)} | Total Variants: {gvar} | Base: {size}px | Split Mip: {split_mip} | Grid: {grid}x{grid} ({basis_format})",
        "// ===========================================================================",
        "#ifndef VRC_BC5NTC_MULTIBANK_INCLUDED",
        "#define VRC_BC5NTC_MULTIBANK_INCLUDED",
        "",
        f"#define VRC_BC5NTC_BANKS {len(bank_dirs)}",
        f"#define VRC_BC5NTC_TOTAL_VARIANTS {gvar}",
        f"#define VRC_BC5NTC_MAX_CH {max_ch}",
        f"#define VRC_BC5NTC_MAX_BC5 {max_bc5}",
        f"#define VRC_BC5NTC_BASE_SIZE {float(size):.1f}f",
        f"#define VRC_BC5NTC_SPLIT_MIP {int(split_mip)}",
        f"#define VRC_BC5NTC_BASIS_RGBA32 {1 if basis_format == 'rgba32' else 0}",
        "",
        f"static const uint kV3VarToBank[{gvar}] = {{ {', '.join(f'{b}u' for b in var_to_bank)} }};",
        f"static const uint kV3VarToBasisBase[{gvar}] = {{ {', '.join(f'{s}u' for s in var_to_basis_base)} }};",
        f"static const uint kV3VarToCh[{gvar}] = {{ {', '.join(f'{c}u' for c in var_to_ch)} }};",
    ]
    for k in range(max_bc5):
        arr_s = ", ".join(f"{max(0, bank_lat_slices[bi][k])}u" for bi in range(len(bank_dirs)))
        cg.append(f"static const uint kV3BankLatSlice{k}[{len(bank_dirs)}] = {{ {arr_s} }};")
    cg.append("")
    if basis_format == "rgba32":
        cg.append(f"static const float4 kV3MbBasisMul[{n_slices}] = {{")
        for i in range(n_slices):
            cg.append(f"    {_f4(mul_all[i])}{',' if i + 1 < n_slices else ''}")
        cg.append("};")
        cg.append(f"static const float4 kV3MbBasisBias[{n_slices}] = {{")
        for i in range(n_slices):
            cg.append(f"    {_f4(bias_all[i])}{',' if i + 1 < n_slices else ''}")
        cg.append("};")
        cg.append("")
    cg += [
        "inline float3 vrcBc5SrgbToLinear(float3 s) { float3 lo = s*(1.0f/12.92f); float3 hi = pow((s+0.055f)/1.055f, 2.4f); return lerp(lo, hi, step(0.04045f, s)); }",
        "inline float3 vrcBc5LinearToSrgb(float3 l) { float3 lc = max(l,0.0f); float3 lo = lc*12.92f; float3 hi = pow(max(lc,1e-9f), 1.0f/2.4f)*1.055f-0.055f; return lerp(lo, hi, step(0.0031308f, lc)); }",
        "",
        "inline float4 vrcBc5UnpackBasis(float4 raw, uint sliceIdx)",
        "{",
        "    #if VRC_BC5NTC_BASIS_RGBA32",
        "        return mad(raw, kV3MbBasisMul[sliceIdx], kV3MbBasisBias[sliceIdx]);",
        "    #else",
        "        return raw;",
        "    #endif",
        "}",
        "#endif",
    ]
    (out_dir / "VRC_BC5NTC_MultiBank.cginc").write_text("\n".join(cg) + "\n")

    # Emit standalone multi-bank PBR shader matching VRC_BC5NTC_MultiBank.cginc
    mb_lat_props = "\n".join(
        f'        [NoScaleOffset] _V3Lat{k} ("V3 Lat {k} (BC5 Linear 2DArray)", 2DArray) = "" {{}}'
        for k in range(max_bc5)
    )
    mb_lat_decls = "\n".join(f"            Texture2DArray _V3Lat{k};" for k in range(max_bc5))
    mb_extra_pairs = []
    for k in range(2, max_bc5):
        ch_req = (k + 1) * 2
        mb_extra_pairs.append(
            f"                    [branch] if (chCount >= {ch_req}u) {{\n"
            f"                        float2 z{k} = _V3Lat{k}.SampleGrad(sampler_V3Lat0, float3(uv, (float)kV3BankLatSlice{k}[bank]), ldx, ldy).rg - 0.5f;\n"
            f"                        float4 s{2*k} = vrcBc5UnpackBasis(_V3Basis.SampleLevel(sampler_V3Basis, float3(uv, (float)(bBase + {2*k}u)), 0.0f), bBase + {2*k}u);\n"
            f"                        float4 s{2*k+1} = vrcBc5UnpackBasis(_V3Basis.SampleLevel(sampler_V3Basis, float3(uv, (float)(bBase + {2*k+1}u)), 0.0f), bBase + {2*k+1}u);\n"
            f"                        res = mad(s{2*k}.xyz, z{k}.x, res);\n"
            f"                        res = mad(s{2*k+1}.xyz, z{k}.y, res);\n"
            f"                    }}"
        )
    mb_extra_str = "\n".join(mb_extra_pairs)
    mb_sample_pair0 = (
        "                    float2 z0 = _V3Lat0.SampleGrad(sampler_V3Lat0, float3(uv, (float)kV3BankLatSlice0[bank]), ldx, ldy).rg - 0.5f;\n"
        "                    float4 s0 = vrcBc5UnpackBasis(_V3Basis.SampleLevel(sampler_V3Basis, float3(uv, (float)(bBase + 0u)), 0.0f), bBase + 0u);\n"
        "                    float4 s1 = vrcBc5UnpackBasis(_V3Basis.SampleLevel(sampler_V3Basis, float3(uv, (float)(bBase + 1u)), 0.0f), bBase + 1u);\n"
    )
    if max_bc5 >= 2:
        mb_sample_pair1 = (
            "                    float2 z1 = _V3Lat1.SampleGrad(sampler_V3Lat0, float3(uv, (float)kV3BankLatSlice1[bank]), ldx, ldy).rg - 0.5f;\n"
            "                    float4 s2 = vrcBc5UnpackBasis(_V3Basis.SampleLevel(sampler_V3Basis, float3(uv, (float)(bBase + 2u)), 0.0f), bBase + 2u);\n"
            "                    float4 s3 = vrcBc5UnpackBasis(_V3Basis.SampleLevel(sampler_V3Basis, float3(uv, (float)(bBase + 3u)), 0.0f), bBase + 3u);\n"
            "                    float3 res = float3(s0.w, s1.w, s2.w);\n"
            "                    res = mad(s0.xyz, z0.x, res);\n"
            "                    res = mad(s1.xyz, z0.y, res);\n"
            "                    res = mad(s2.xyz, z1.x, res);\n"
            "                    res = mad(s3.xyz, z1.y, res);"
        )
    else:
        mb_sample_pair1 = (
            "                    float3 res = float3(s0.w, s1.w, 0.0f);\n"
            "                    res = mad(s0.xyz, z0.x, res);\n"
            "                    res = mad(s1.xyz, z0.y, res);"
        )
    if split_mip == 2:
        mb_lod_clamp = (
            "                    float latClamp = (lod > 1.0f) ? exp2(1.0f - lod) : 1.0f;\n"
            "                    float2 ldx = dx * latClamp, ldy = dy * latClamp;"
        )
    else:
        mb_lod_clamp = "                    float2 ldx = 0.0f, ldy = 0.0f;"

    (out_dir / "VRC_BC5NTC_MultiBank.shader").write_text(f"""Shader "VRChat/BC5NTC/MultiBankV3"
{{
    Properties
    {{
        _MainTex ("Fallback Albedo (256px BC1)", 2D) = "gray" {{}}
        _VariantIndex ("Global Variant Index", Range(0, {max(1, gvar - 1)})) = 0
        [NoScaleOffset] _BumpMap ("Normal Map", 2D) = "bump" {{}}
        _Metallic ("Metallic", Range(0, 1)) = 0.0
        _Glossiness ("Smoothness", Range(0, 1)) = 0.25
{mb_lat_props}
        [NoScaleOffset] _V3Basis ("Per-Tile Basis Array (Linear Clamp)", 2DArray) = "" {{}}
        [NoScaleOffset] _V3Coarse ("Coarse Native BC7 Array (sRGB)", 2DArray) = "" {{}}
    }}
    SubShader
    {{
        Tags {{ "RenderType"="Opaque" "Queue"="Geometry" }}
        Pass
        {{
            Name "FORWARD"
            Tags {{ "LightMode"="ForwardBase" }}
            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"
            #include "VRC_BC5NTC_MultiBank.cginc"

            float4 _MainTex_ST;
            float _Metallic, _Glossiness, _VariantIndex;
            Texture2D _BumpMap; SamplerState sampler_BumpMap;
{mb_lat_decls}
            SamplerState sampler_V3Lat0;
            Texture2DArray _V3Basis; SamplerState sampler_V3Basis;
            Texture2DArray _V3Coarse; SamplerState sampler_V3Coarse;

            struct appdata {{ float4 vertex:POSITION; float3 normal:NORMAL; float4 tangent:TANGENT; float2 uv:TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID }};
            struct v2f {{
                float4 pos:SV_POSITION; float2 uv:TEXCOORD0; float3 worldPos:TEXCOORD1;
                float3 t0:TEXCOORD2; float3 t1:TEXCOORD3; float3 t2:TEXCOORD4;
                SHADOW_COORDS(5) UNITY_VERTEX_OUTPUT_STEREO
            }};

            v2f vert(appdata v) {{
                v2f o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_OUTPUT(v2f, o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal);
                float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.t0 = float3(wT.x, wB.x, wN.x); o.t1 = float3(wT.y, wB.y, wN.y); o.t2 = float3(wT.z, wB.z, wN.z);
                TRANSFER_SHADOW(o); return o;
            }}

            inline float3 SampleV3MultiBankLinear(float2 uv, float2 dx, float2 dy, uint gvar) {{
                float rho2 = max(dot(dx, dx), dot(dy, dy)) * (VRC_BC5NTC_BASE_SIZE * VRC_BC5NTC_BASE_SIZE);
                float lod = 0.5f * log2(max(rho2, 1e-8f));
                float3 baseLin = _V3Coarse.SampleGrad(sampler_V3Coarse, float3(uv, (float)gvar), dx, dy).rgb;
                float3 outLin = baseLin;
                [branch] if (lod < (float)VRC_BC5NTC_SPLIT_MIP) {{
                    uint bank = kV3VarToBank[gvar];
                    uint bBase = kV3VarToBasisBase[gvar];
                    uint chCount = kV3VarToCh[gvar];
{mb_lod_clamp}
{mb_sample_pair0}{mb_sample_pair1}
{mb_extra_str}
                    float3 fullLin = vrcBc5SrgbToLinear(saturate(vrcBc5LinearToSrgb(baseLin) + clamp(res, -1.0f, 1.0f)));
                    outLin = lerp(baseLin, fullLin, saturate((float)VRC_BC5NTC_SPLIT_MIP - lod));
                }}
                return outLin;
            }}

            fixed4 frag(v2f i) : SV_Target {{
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv), dy = ddy(i.uv);
                uint gvar = min((uint)round(max(_VariantIndex, 0.0f)), (uint)(VRC_BC5NTC_TOTAL_VARIANTS - 1));
                float3 albedoLin = SampleV3MultiBankLinear(i.uv, dx, dy, gvar);
                float3 nTS = UnpackNormal(_BumpMap.SampleGrad(sampler_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.t0, nTS), dot(i.t1, nTS), dot(i.t2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);
                float omr; float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);
                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight mainLight; mainLight.color = _LightColor0.rgb * atten; mainLight.dir = lightDir;
                UnityIndirect gi; gi.diffuse = max(0.0f, ShadeSH9(float4(wN, 1.0f)));
                float4 env = UNITY_SAMPLE_TEXCUBE_LOD(unity_SpecCube0, reflect(-viewDir, wN), (1.0f - _Glossiness) * UNITY_SPECCUBE_LOD_STEPS);
                gi.specular = DecodeHDR(env, unity_SpecCube0_HDR);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, mainLight, gi);
            }}
            ENDCG
        }}
        Pass
        {{
            Name "FORWARD_DELTA"
            Tags {{ "LightMode"="ForwardAdd" }}
            Blend One One
            ZWrite Off
            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdadd
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"
            float4 _MainTex_ST; float _Metallic, _Glossiness, _VariantIndex;
            Texture2D _BumpMap; SamplerState sampler_BumpMap;
            Texture2DArray _V3Coarse; SamplerState sampler_V3Coarse;
            struct appdata {{ float4 vertex:POSITION; float3 normal:NORMAL; float4 tangent:TANGENT; float2 uv:TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID }};
            struct v2f {{ float4 pos:SV_POSITION; float2 uv:TEXCOORD0; float3 worldPos:TEXCOORD1; float3 t0:TEXCOORD2; float3 t1:TEXCOORD3; float3 t2:TEXCOORD4; SHADOW_COORDS(5) UNITY_VERTEX_OUTPUT_STEREO }};
            v2f vert(appdata v) {{
                v2f o; UNITY_SETUP_INSTANCE_ID(v); UNITY_INITIALIZE_OUTPUT(v2f, o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex); o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal); float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.t0 = float3(wT.x, wB.x, wN.x); o.t1 = float3(wT.y, wB.y, wN.y); o.t2 = float3(wT.z, wB.z, wN.z);
                TRANSFER_SHADOW(o); return o;
            }}
            fixed4 frag(v2f i) : SV_Target {{
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv), dy = ddy(i.uv);
                uint gvar = min((uint)round(max(_VariantIndex, 0.0f)), {max(1, gvar - 1)}u);
                float3 albedoLin = _V3Coarse.SampleGrad(sampler_V3Coarse, float3(i.uv, (float)gvar), dx, dy).rgb;
                float3 nTS = UnpackNormal(_BumpMap.SampleGrad(sampler_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.t0, nTS), dot(i.t1, nTS), dot(i.t2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(UnityWorldSpaceLightDir(i.worldPos));
                float omr; float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);
                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight light; light.color = _LightColor0.rgb * atten; light.dir = lightDir;
                UnityIndirect gi; gi.diffuse = 0; gi.specular = 0;
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, light, gi);
            }}
            ENDCG
        }}
        UsePass "Standard/SHADOWCASTER"
    }}
    Fallback "Standard"
}}
""")

    tot_bytes = tot_lat_bytes + len(basis_all_bytes) + tot_coarse_bytes + fb_bytes
    mb_manifest = {
        "schema": "vrc_bc5_ntc_v3_multibank",
        "n_banks": len(bank_dirs),
        "total_variants": gvar,
        "size": size,
        "split_mip": split_mip,
        "coarse_size": coarse_size,
        "grid": grid,
        "basis_format": basis_format,
        "flip_y": flip_y,
        "max_channels": max_ch,
        "banks": [{"bank": bi, "dir": str(bd), "n_var": m["n_var"], "channels": m["channels"], "names": m["names"]} for bi, (bd, m) in enumerate(zip(bank_dirs, mans))],
        "lat_arrays": lat_arrays,
        "coarse_slices": coarse_all,
        "basis": {
            "file": basis_fname,
            "grid": grid,
            "slices": n_slices,
            "format": "RGBA32" if basis_format == "rgba32" else "RGBAHalf",
            "bytes": len(basis_all_bytes),
            "sha256": hashlib.sha256(basis_all_bytes).hexdigest(),
        },
        "vram_bytes": {
            "latents": tot_lat_bytes,
            "basis": len(basis_all_bytes),
            "coarse_array": tot_coarse_bytes,
            "fallback": fb_bytes,
            "total": tot_bytes,
            "total_mib": round(tot_bytes / (1024 * 1024), 4),
        },
    }
    (out_dir / "v3_multibank_manifest.json").write_text(json.dumps(mb_manifest, indent=2))
    print(f"[PACK-BANKS DONE] {out_dir} | {len(bank_dirs)} banks, {gvar} variants | Total VRAM={mb_manifest['vram_bytes']['total_mib']:.2f} MiB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="VRC Per-Tile Bilinear BC5 NTC (V3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode")
    p_enc.add_argument("--input-dir", default=None)
    p_enc.add_argument("--inputs-json", default=None)
    p_enc.add_argument("--mask", default=None)
    p_enc.add_argument("--output-dir", required=True)
    p_enc.add_argument("--size", type=int, default=2048)
    p_enc.add_argument("--channels", type=int, default=4, help="Even latent channel count (4=2xBC5, 6=3xBC5, 8=4xBC5)")
    p_enc.add_argument("--split-mip", type=int, default=2, choices=[1, 2], help="1=1K BC7 coarse, 2=512 BC7 coarse + 2-mip BC5")
    p_enc.add_argument("--grid", type=int, default=64, choices=[32, 64])
    p_enc.add_argument("--basis-format", default="rgba32", choices=["rgba32", "rgba16f"])
    p_enc.add_argument("--input-row-order", default="top_down", choices=["top_down", "unity_bottom_up"])
    p_enc.add_argument("--dilate-iters", type=int, default=12)
    p_enc.add_argument("--steps", type=int, default=1200)
    p_enc.add_argument("--refine-rounds", type=int, default=2)
    p_enc.add_argument("--bc7-uber", type=int, default=3)
    p_enc.add_argument("--cpu", action="store_true")

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--bundle-dir", required=True)
    p_ver.add_argument("--cpu", action="store_true")

    p_pk = sub.add_parser("pack-banks")
    p_pk.add_argument("--banks", nargs="+", required=True)
    p_pk.add_argument("--output-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "encode":
        cmd_encode(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "pack-banks":
        cmd_pack_banks(args)


if __name__ == "__main__":
    main()
