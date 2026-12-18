#!/usr/bin/env python3
"""vrc_hybrid_ntc.py — Reproducible Hybrid Mip-Split & Laplacian Residual Neural Texture
Compression prototype for multi-variant PC VRChat avatars (Unity 2022.3 / DX11 SM 5.0).

Key innovations solving moving-camera shimmer AND pushing close-up accuracy toward unnoticeable:
  1. Hybrid Mip Split ("Neural Near, Native BC1 Far"):
     - Mips split..bottom use a tiny native sRGB BC1 Texture2DArray (256^2 = 0.333 MiB or
       512^2 = 1.333 MiB for 8 variants), giving 0.0000 shimmer and skipping the MLP at distance.
  2. Laplacian Residual Hybrid Mode (`laplacian_srgb`, Recommended Default):
     - Because the native CoarseArray (256^2 or 512^2) is ALREADY in VRAM, Mips 0..(split-1)
       predict ONLY the zero-mean high-frequency detail residual:
           sRGB(u, v) = saturate(CoarseBase_sRGB(u, v) + fade(lod) * MLP_detail(z(u, v), v))
     - Frees 100% of the 12 BC1 latent channels and MLP capacity for crisp high-frequency
       edges, stars, lettering, stitches, and weave — zero extra VRAM over Hybrid Mip Split!
     - Guarantees mathematically smooth, pop-free convergence to the native coarse array.
  3. General-Purpose SVD Initialization + Per-Variant Residual Skip + Endpoint/Selector BC1 Refinement:
     - Works automatically on any creator's N UV-aligned variant PNGs (2..16) with zero manual routing.

Subcommands:
  analyze  Inspect a folder of variant PNGs and recommend BC vs Hybrid NTC + exact VRAM budget.
  encode   Train & export DDS latents, native coarse BC1 slices, fallback, .cginc, and .shader.
  verify   Run per-mip audit, 3-range moving-camera reprojected shimmer tests, and C++ HLSL parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import etcpak
import numpy as np
import texture2ddecoder as td
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PRESETS: dict[str, list[int]] = {
    "ultra": [1, 1, 1, 1],
    "high": [1, 1, 2, 2],
    "medium": [1, 1, 2, 4],
    "low": [1, 2, 4, 8],
}


# ---------------------------------------------------------------------------
# Color space, VRChat mip_bytes(), BC1 / DDS utilities
# ---------------------------------------------------------------------------

def srgb_to_linear_t(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-9).pow(2.4))


def linear_to_srgb_t(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp_min(0.0)
    return torch.where(xc <= 0.0031308, xc * 12.92, xc.clamp_min(1e-9).pow(1.0 / 2.4) * 1.055 - 0.055)


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.maximum((x + 0.055) / 1.055, 1e-9), 2.4)).astype(np.float32)


def linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    xc = np.maximum(x, 0.0)
    return np.where(xc <= 0.0031308, xc * 12.92, np.power(np.maximum(xc, 1e-9), 1.0 / 2.4) * 1.055 - 0.055).astype(np.float32)


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def bc1_mip_bytes(size: int) -> int:
    return ((size + 3) // 4) ** 2 * 8


def bc7_mip_bytes(size: int) -> int:
    return ((size + 3) // 4) ** 2 * 16


def bc1_chain_bytes(size: int) -> int:
    return sum(bc1_mip_bytes(max(1, size >> l)) for l in range(size.bit_length()))


def bc7_chain_bytes(size: int) -> int:
    return sum(bc7_mip_bytes(max(1, size >> l)) for l in range(size.bit_length()))


def make_dds_bc1(raw: bytes, size: int, mip_count: int | None = None) -> bytes:
    if mip_count is None:
        mip_count = size.bit_length()
    expected = sum(bc1_mip_bytes(max(1, size >> lv)) for lv in range(mip_count))
    assert len(raw) == expected, f"Expected {expected} bytes for {size}px x {mip_count} mips, got {len(raw)}"
    flags = 0xA1007 if mip_count > 1 else 0x81007
    caps = 0x401008 if mip_count > 1 else 0x1000
    h = [124, flags, size, size, bc1_mip_bytes(size), 0, mip_count] + [0] * 11
    h += [32, 4, 0x31545844, 0, 0, 0, 0, 0, caps, 0, 0, 0, 0]
    return b"DDS " + struct.pack("<31I", *h) + raw


def unpack_dds_bc1(path: Path) -> tuple[int, list[bytes]]:
    b = path.read_bytes()
    assert b[:4] == b"DDS "
    size = struct.unpack_from("<I", b, 12)[0]
    mip_count = max(1, struct.unpack_from("<I", b, 28)[0])
    raw = b[128:]
    expected = sum(bc1_mip_bytes(max(1, size >> lv)) for lv in range(mip_count))
    assert len(raw) == expected, f"DDS byte length mismatch in {path}: {len(raw)} vs {expected}"
    levels = []
    pos = 0
    for lv in range(mip_count):
        s = max(1, size >> lv)
        nbytes = bc1_mip_bytes(s)
        levels.append(raw[pos : pos + nbytes])
        pos += nbytes
    return size, levels


def decode_bc1_level_rgb_u8(raw: bytes, size: int) -> np.ndarray:
    assert len(raw) == bc1_mip_bytes(size)
    dec_s = max(size, 4)
    bgra = np.frombuffer(td.decode_bc1(raw, dec_s, dec_s), dtype=np.uint8).reshape(dec_s, dec_s, 4)
    return bgra[:size, :size, 2::-1].copy()


def encode_bc1_level_etcpak(rgb_u8: np.ndarray) -> bytes:
    h, w, _ = rgb_u8.shape
    if h < 4 or w < 4:
        pad = np.zeros((4, 4, 4), dtype=np.uint8)
        pad[:h, :w, :3] = rgb_u8
        pad[:, :, 3] = 255
        return etcpak.compress_bc1(np.ascontiguousarray(pad).tobytes(), 4, 4)
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb_u8
    rgba[:, :, 3] = 255
    return etcpak.compress_bc1(np.ascontiguousarray(rgba).tobytes(), w, h)


def build_linear_mipchain_u8(img_u8: np.ndarray) -> list[np.ndarray]:
    """Generate exact linear-light box-filtered sRGB mip chain from base size down to 1x1."""
    size = img_u8.shape[0]
    assert img_u8.shape == (size, size, 3) and (size & (size - 1)) == 0
    lin = srgb_to_linear_np(img_u8.astype(np.float32) / 255.0)
    chain = [img_u8.copy()]
    cur = lin
    s = size
    while s > 1:
        s //= 2
        cur = 0.25 * (cur[0::2, 0::2] + cur[0::2, 1::2] + cur[1::2, 0::2] + cur[1::2, 1::2])
        srgb = np.clip(np.round(linear_to_srgb_np(cur) * 255.0), 0, 255).astype(np.uint8)
        chain.append(srgb)
    return chain


def encode_native_bc1_chain(mip_u8_list: list[np.ndarray]) -> tuple[bytes, list[np.ndarray]]:
    blob = bytearray()
    decoded = []
    for arr in mip_u8_list:
        s = arr.shape[0]
        raw = encode_bc1_level_etcpak(arr)
        blob.extend(raw)
        decoded.append(decode_bc1_level_rgb_u8(raw, s))
    return bytes(blob), decoded


def _bilerp_2d(tex: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """tex: [S, S, ...] -> bilerp at normalized xy [B, 2] with wrap addressing."""
    s = tex.shape[0]
    pos = xy * s - 0.5
    x0 = pos[:, 0].floor().long()
    y0 = pos[:, 1].floor().long()
    fx = (pos[:, 0] - x0.float()).view((-1,) + (1,) * (tex.ndim - 2))
    fy = (pos[:, 1] - y0.float()).view((-1,) + (1,) * (tex.ndim - 2))
    m = s - 1
    t00 = tex[y0 & m, x0 & m]
    t10 = tex[y0 & m, (x0 + 1) & m]
    t01 = tex[(y0 + 1) & m, x0 & m]
    t11 = tex[(y0 + 1) & m, (x0 + 1) & m]
    return torch.lerp(torch.lerp(t00, t10, fx), torch.lerp(t01, t11, fx), fy)


# ---------------------------------------------------------------------------
# Dataset Loader
# ---------------------------------------------------------------------------

def discover_inputs(
    input_dir: Path,
    mask_path: Path | None,
    full_uv: bool = False,
    flip_y: bool = False,
) -> tuple[list[Path], np.ndarray, int]:
    manifest = input_dir / "manifest.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        paths = [input_dir / f"{name}.png" for name in meta["variants"]]
        if mask_path is None and not full_uv and (input_dir / "uv_mask.png").exists():
            mask_path = input_dir / "uv_mask.png"
    else:
        paths = sorted(
            p for p in input_dir.glob("*.png")
            if p.name.lower() not in ("uv_mask.png", "mask.png")
        )
    assert 2 <= len(paths) <= 16, f"Expected 2..16 variant PNGs in {input_dir}, found {len(paths)}"
    first = np.asarray(Image.open(paths[0]).convert("RGB"))
    size = first.shape[0]
    assert first.shape == (size, size, 3) and (size & (size - 1)) == 0, "Textures must be square power-of-two"

    if full_uv:
        mask = np.ones((size, size), dtype=bool)
    elif mask_path is not None and mask_path.exists():
        mask = np.asarray(Image.open(mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)) > 127
    else:
        acc = np.zeros((size, size), dtype=bool)
        for p in paths:
            arr = np.asarray(Image.open(p).convert("RGB"))
            acc |= arr.max(axis=-1) > 0
        mask = acc if acc.mean() < 0.995 else np.ones((size, size), dtype=bool)
    if flip_y:
        mask = np.ascontiguousarray(mask[::-1])
    return paths, mask, size


def load_source_pyramid(
    input_dir: Path,
    mask_path: Path | None,
    device: torch.device,
    *,
    full_uv: bool = False,
    bc1_reference: bool = True,
    flip_y: bool = False,
) -> dict[str, Any]:
    paths, mask_np, size = discover_inputs(input_dir, mask_path, full_uv=full_uv, flip_y=flip_y)
    names = [p.stem for p in paths]
    n_var = len(paths)
    n_mips = size.bit_length()

    per_var_raw: list[list[np.ndarray]] = []
    per_var_bc1_bytes: list[bytes] = []
    per_var_bc1_dec: list[list[np.ndarray]] = []

    for p in paths:
        im = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        assert im.shape == (size, size, 3)
        if flip_y:
            im = np.ascontiguousarray(im[::-1])
        chain = build_linear_mipchain_u8(im)
        per_var_raw.append(chain)
        raw_b, dec_chain = encode_native_bc1_chain(chain)
        per_var_bc1_bytes.append(raw_b)
        per_var_bc1_dec.append(dec_chain)

    src_list = per_var_bc1_dec if bc1_reference else per_var_raw
    images: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    for lv in range(n_mips):
        s = size >> lv
        stacked = np.stack([src_list[v][lv] for v in range(n_var)], axis=2)  # [s, s, N, 3]
        images.append(torch.from_numpy(stacked).to(device))
        if s == size:
            m = mask_np
        else:
            factor = size // s
            m = mask_np.reshape(s, factor, s, factor).any(axis=(1, 3))
        masks.append(torch.from_numpy(m.copy()).to(device))

    return {
        "names": names,
        "paths": paths,
        "size": size,
        "n_var": n_var,
        "images": images,
        "masks": masks,
        "raw_chains": per_var_raw,
        "bc1_chains": per_var_bc1_dec,
        "bc1_bytes": per_var_bc1_bytes,
    }


# ---------------------------------------------------------------------------
# Differentiable Packed BC1 Mip Pyramid (General-Purpose SVD Initialized)
# ---------------------------------------------------------------------------

@torch.no_grad()
def bc1_block_line_fit(samples: torch.Tensor) -> torch.Tensor:
    n = samples.shape[0]
    assert n >= 4 and samples.shape == (n, n, 3)
    blk = samples.view(n // 4, 4, n // 4, 4, 3).transpose(1, 2).reshape(-1, 16, 3)
    mean = blk.mean(1, keepdim=True)
    ctr = blk - mean
    idx = ctr.square().sum(2).argmax(1)
    axis = ctr[torch.arange(len(idx), device=idx.device), idx]
    for _ in range(3):
        axis = (ctr * (axis[:, None, :] * ctr).sum(-1, keepdim=True)).sum(1)
        axis = F.normalize(axis, p=2, dim=1, eps=1e-12)
    t = (axis[:, None, :] * ctr).sum(-1)
    lo = t.amin(1, keepdim=True)
    hi = t.amax(1, keepdim=True)
    ep0 = mean[:, 0] + lo * axis
    ep1 = mean[:, 0] + hi * axis
    flat = (hi - lo) < 0.012
    sel = torch.where(flat, torch.full_like(t, 0.5), (t - lo) / (hi - lo).clamp_min(1e-6))
    ep0 = torch.where(flat, mean[:, 0] - 0.009, ep0)
    ep1 = torch.where(flat, mean[:, 0] + 0.009, ep1)
    return torch.cat([ep0, ep1, sel], 1).clamp_(0.0, 1.0)


@torch.no_grad()
def eval_coarse_base_srgb_grid(coarse_lin_0: torch.Tensor, target_size: int) -> torch.Tensor:
    """Evaluate bilinearly upsampled CoarseArray Mip 0 in linear light -> sRGB on [target_size, target_size]."""
    dev = coarse_lin_0.device
    n_var = coarse_lin_0.shape[2]
    if coarse_lin_0.shape[0] == target_size:
        return linear_to_srgb_t(coarse_lin_0)
    # Chunked exact wrap-mode bilinear evaluation matching GPU SampleGrad at Mip 0 of CoarseArray
    out = torch.empty((target_size, target_size, n_var, 3), device=dev, dtype=torch.float32)
    xs = (torch.arange(target_size, device=dev, dtype=torch.float32) + 0.5) / target_size
    chunk_rows = 256
    for r0 in range(0, target_size, chunk_rows):
        r1 = min(target_size, r0 + chunk_rows)
        ys = (torch.arange(r0, r1, device=dev, dtype=torch.float32) + 0.5) / target_size
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], 1)
        lin = _bilerp_2d(coarse_lin_0, xy).reshape(r1 - r0, target_size, n_var, 3)
        out[r0:r1] = linear_to_srgb_t(lin)
    return out


@torch.no_grad()
def compute_svd_basis(
    target_field_0: torch.Tensor,
    mask_0: torch.Tensor,
    latent_dim: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute a general-purpose 12-dim PCA basis on target_field_0 [S, S, N, 3] (sRGB or residual)."""
    dev = target_field_0.device
    v, u = mask_0.nonzero(as_tuple=True)
    step = max(1, len(u) // 65536)
    u, v = u[::step], v[::step]
    flat = target_field_0[v, u].reshape(len(u), -1).float()  # [K, N*3]
    mean_vec = flat.mean(0)
    ctr = flat - mean_vec
    cov = (ctr.T @ ctr) / max(len(u) - 1, 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evecs = evecs[:, order]
    d = min(latent_dim, evecs.shape[1])
    basis = evecs[:, :d]
    if d < latent_dim:
        pad = torch.zeros((flat.shape[1], latent_dim - d), device=dev)
        basis = torch.cat([basis, pad], dim=1)

    proj = ctr @ basis  # [K, 12]
    p_scale = torch.quantile(proj.abs(), 0.995, dim=0).clamp_min(0.03)
    enc_scale = 0.45 / p_scale
    proj_enc = basis * enc_scale[None, :]
    proj_dec = (basis / enc_scale[None, :]).T
    z_bias = torch.full((latent_dim,), 0.5, device=dev)
    return mean_vec, proj_enc, proj_dec, z_bias


class PackedBC1Mips(nn.Module):
    """Differentiable packed RGB565 endpoints + 2-bit selectors across a 4-surface mip pyramid."""

    def __init__(
        self,
        target_fields: list[torch.Tensor],
        downscales: list[int],
        mean_vec: torch.Tensor,
        proj_enc: torch.Tensor,
        z_bias: torch.Tensor,
    ):
        super().__init__()
        self.downscales = list(downscales)
        self.base_size = target_fields[0].shape[0]
        self.n_mips = self.base_size.bit_length()
        dev = target_fields[0].device

        par = []
        self.offsets: list[list[int]] = []
        self.size_lists: list[list[int]] = []
        offset = 0

        with torch.no_grad():
            for surf_i, d in enumerate(self.downscales):
                orig = self.base_size // d
                shift = d.bit_length() - 1
                offsets_s, sizes_s = [], []
                for m in range(orig.bit_length()):
                    n = orig >> m
                    src_lv = min(m + shift, len(target_fields) - 1) if m > 0 else 0
                    y_lv = target_fields[src_lv]  # [H, W, N, 3] float32
                    # Chunk projection for 2048x2048 memory efficiency
                    H = y_lv.shape[0]
                    z3 = torch.empty((H, H, 3), device=dev, dtype=torch.float32)
                    p_enc_s = proj_enc[:, surf_i * 3 : (surf_i + 1) * 3]
                    zb_s = z_bias[surf_i * 3 : (surf_i + 1) * 3]
                    for r0 in range(0, H, 256):
                        r1 = min(H, r0 + 256)
                        blk_y = y_lv[r0:r1].reshape(-1, y_lv.shape[2] * 3)
                        z3[r0:r1] = ((blk_y - mean_vec) @ p_enc_s + zb_s).clamp_(0.0, 1.0).reshape(r1 - r0, H, 3)
                    if d > 1 and m == 0:
                        z3 = z3.reshape(n, d, n, d, 3).mean(dim=(1, 3))
                    elif H != n:
                        z3 = F.interpolate(z3.permute(2, 0, 1)[None], size=(n, n), mode="area")[0].permute(1, 2, 0)
                    if n < 4:
                        z3 = z3.repeat(4 // n, 4 // n, 1)
                    rows = bc1_block_line_fit(z3.contiguous())
                    par.append(rows)
                    offsets_s.append(offset)
                    sizes_s.append(n)
                    offset += len(rows)
                self.offsets.append(offsets_s)
                self.size_lists.append(sizes_s)

        self.params = nn.Parameter(torch.cat(par, dim=0))
        self.register_buffer("levels", torch.tensor([31.0, 63.0, 31.0, 31.0, 63.0, 31.0], device=dev))
        self.register_buffer("expand", torch.tensor([8.0, 4.0, 8.0, 8.0, 4.0, 8.0], device=dev))
        self.register_buffer("shift_div", torch.tensor([4.0, 16.0, 4.0, 4.0, 16.0, 4.0], device=dev))

        info = []
        for m in range(self.n_mips):
            row = []
            for d, s_list, o_list in zip(self.downscales, self.size_lists, self.offsets):
                lvl = max(0, m - (d.bit_length() - 1))
                lvl = min(lvl, len(s_list) - 1)
                row.append([s_list[lvl], o_list[lvl]])
            info.append(row)
        self.register_buffer("info", torch.tensor(info, dtype=torch.int32, device=dev))

    def gather(self, xy: torch.Tensor, lod: torch.Tensor, quant: bool = True) -> torch.Tensor:
        sizes, base = self.info[lod].unbind(-1)
        coord = xy[:, None, :] * sizes[:, :, None].float() - 0.5
        flo = coord.floor()
        f = coord - flo
        ix, iy = flo.int().unbind(-1)
        fx, fy = f.unbind(-1)
        mask_s = sizes[:, :, None] - 1
        u = torch.stack([ix, ix + 1, ix, ix + 1], -1) & mask_s
        v = torch.stack([iy, iy, iy + 1, iy + 1], -1) & mask_s
        blk = base[:, :, None] + (v >> 2) * ((sizes[:, :, None] + 3) >> 2) + (u >> 2)
        pos = ((v & 3) << 2) + (u & 3)

        flat = self.params.view(-1)
        start = blk.reshape(-1, 1) * 22
        eps = flat[start + torch.arange(6, dtype=torch.int32, device=xy.device)]
        t = flat[start + 6 + pos.reshape(-1, 1)]
        if quant:
            q = ste_round(eps * self.levels)
            ep8 = q * self.expand + (q / self.shift_div).floor().detach()
            a, b = ep8.chunk(2, dim=-1)
            color = torch.lerp(a, b, ste_round(t * 3.0) / 3.0)
            color = (color + (torch.floor(color + 1e-4) - color).detach()) / 255.0
        else:
            a, b = eps.chunk(2, dim=-1)
            color = torch.lerp(a, b, t)
        t0, t1, t2, t3 = color.reshape(-1, 4, 4, 3).unbind(2)
        return torch.lerp(torch.lerp(t0, t1, fx[..., None]), torch.lerp(t2, t3, fx[..., None]), fy[..., None]).reshape(-1, 12)

    @torch.no_grad()
    def export_dds(self, out_dir: Path, single_mip: bool = False) -> list[dict[str, Any]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = []
        lv_cpu = np.array([31.0, 63.0, 31.0], dtype=np.float32)

        for surf_i in range(4):
            blob = bytearray()
            sizes_to_export = self.size_lists[surf_i][:1] if single_mip else self.size_lists[surf_i]
            for lv, n in enumerate(sizes_to_export):
                off = self.offsets[surf_i][lv]
                side = (n + 3) // 4
                rows = self.params[off : off + side * side].detach().cpu().numpy()
                ep0 = np.clip(rows[:, 0:3], 0.0, 1.0)
                ep1 = np.clip(rows[:, 3:6], 0.0, 1.0)
                sel = np.clip(rows[:, 6:22], 0.0, 1.0)

                r0 = np.clip(np.round(ep0[:, 0] * lv_cpu[0]), 0, 31).astype(np.uint16)
                g0 = np.clip(np.round(ep0[:, 1] * lv_cpu[1]), 0, 63).astype(np.uint16)
                b0 = np.clip(np.round(ep0[:, 2] * lv_cpu[2]), 0, 31).astype(np.uint16)
                c0 = (r0 << 11) | (g0 << 5) | b0

                r1 = np.clip(np.round(ep1[:, 0] * lv_cpu[0]), 0, 31).astype(np.uint16)
                g1 = np.clip(np.round(ep1[:, 1] * lv_cpu[1]), 0, 63).astype(np.uint16)
                b1 = np.clip(np.round(ep1[:, 2] * lv_cpu[2]), 0, 31).astype(np.uint16)
                c1 = (r1 << 11) | (g1 << 5) | b1

                s_lin = np.clip(np.round(sel * 3.0), 0, 3).astype(np.uint8)
                swap = c0 < c1
                c0_n = np.where(swap, c1, c0)
                c1_n = np.where(swap, c0, c1)
                s_lin = np.where(swap[:, None], 3 - s_lin, s_lin)

                eq = c0_n == c1_n
                if np.any(eq):
                    inc = eq & (c0_n < 65535)
                    dec = eq & (~inc)
                    c0_n = np.where(inc, c0_n + 1, c0_n)
                    s_lin = np.where(inc[:, None], 3, s_lin)
                    c1_n = np.where(dec, c1_n - 1, c1_n)
                    s_lin = np.where(dec[:, None], 0, s_lin)

                dxt_lut = np.array([0, 2, 3, 1], dtype=np.uint32)
                codes = dxt_lut[s_lin]
                shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
                sel_u32 = np.bitwise_or.reduce(codes << shifts, axis=1).astype(np.uint32)

                out = np.empty((len(c0_n),), dtype=np.dtype([("c0", "<u2"), ("c1", "<u2"), ("sel", "<u4")]))
                out["c0"] = c0_n
                out["c1"] = c1_n
                out["sel"] = sel_u32
                raw = out.tobytes()
                assert len(raw) == bc1_mip_bytes(n)
                blob.extend(raw)

            base_n = self.size_lists[surf_i][0]
            raw_all = bytes(blob)
            mip_cnt = 1 if single_mip else base_n.bit_length()
            dds_path = out_dir / f"Lat{surf_i}.dds"
            dds_path.write_bytes(make_dds_bc1(raw_all, base_n, mip_count=mip_cnt))
            meta.append({
                "name": dds_path.name,
                "size": base_n,
                "mips": mip_cnt,
                "bytes": len(raw_all),
                "sha256": hashlib.sha256(raw_all).hexdigest(),
            })
        return meta


# ---------------------------------------------------------------------------
# Conditioned Decoder Models
# ---------------------------------------------------------------------------

class ConditionedHybridDecoder(nn.Module):
    """DX11 SM 5.0 conditioned decoder supporting four clean architectural modes:

      - 'laplacian_srgb': Predicts signed high-frequency sRGB detail residual `delta` in [-1, 1]
                          added onto upsampled native CoarseArray base (`saturate(base + fade * delta)`).
                          Uses per-variant linear skip + ReLU/SiLU MLP!
      - 'srgb_skip':      Predicts perceptual sRGB directly using per-variant linear skip + ReLU/SiLU MLP.
      - 'linear_skip':    Predicts linear-light RGB directly using per-variant linear skip + ReLU/SiLU MLP.
      - 'legacy_relu':    Legacy pure-NTC baseline (ReLU MLP predicting q=(s+3s^2)/4 -> sRGB).
    """

    def __init__(
        self,
        n_var: int,
        width: int = 24,
        mode: str = "laplacian_srgb",
        activation: str = "relu",
        curve: float = 3.0,
        mean_vec: torch.Tensor | None = None,
        proj_dec: torch.Tensor | None = None,
        z_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        assert mode in ("laplacian_srgb", "srgb_skip", "linear_skip", "legacy_relu")
        assert activation in ("relu", "silu")
        self.n_var = n_var
        self.width = width
        self.mode = mode
        self.activation = activation
        self.curve = float(curve) if mode == "legacy_relu" else 0.0
        self.has_skip = mode in ("laplacian_srgb", "srgb_skip", "linear_skip")

        self.w0 = nn.Parameter(torch.empty(width, 12))
        self.b0_var = nn.Parameter(torch.zeros(n_var, width))
        self.w1 = nn.Parameter(torch.empty(width, width))
        self.b1 = nn.Parameter(torch.zeros(width))
        self.w2 = nn.Parameter(torch.empty(3, width))
        self.b2 = nn.Parameter(torch.zeros(3))

        self.w_skip = nn.Parameter(torch.zeros(n_var, 3, 12))
        self.b_skip = nn.Parameter(torch.zeros(n_var, 3))

        with torch.no_grad():
            nn.init.kaiming_uniform_(self.w0, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
            if self.has_skip:
                self.w0.mul_(0.35)
                self.w1.mul_(0.25)
                self.w2.mul_(0.08)
                self.b0_var.uniform_(-0.08, 0.08)
                if mean_vec is not None and proj_dec is not None and z_bias is not None:
                    ws = proj_dec.T.reshape(n_var, 3, 12)
                    self.w_skip.copy_(ws)
                    mv = mean_vec.reshape(n_var, 3)
                    self.b_skip.copy_(mv - torch.einsum("vcd,d->vc", ws, z_bias))
            else:
                self.w0.mul_(0.5)
                self.w1.mul_(0.3)
                self.w2.mul_(0.2)
                self.b0_var.uniform_(-0.2, 0.2)

    @staticmethod
    def _q16(p: torch.Tensor, quant: bool) -> torch.Tensor:
        return p + (p.half().float() - p).detach() if quant else p

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x) if self.activation == "silu" else F.relu(x)

    def forward_all_variants(self, z: torch.Tensor, *, quant_w: bool = False) -> torch.Tensor:
        """Evaluate all N variants simultaneously. z: [B, 12] -> raw [B, N, 3]."""
        w0 = self._q16(self.w0, quant_w)
        b0 = self._q16(self.b0_var, quant_w)
        w1 = self._q16(self.w1, quant_w)
        b1 = self._q16(self.b1, quant_w)
        w2 = self._q16(self.w2, quant_w)
        b2 = self._q16(self.b2, quant_w)

        h0 = self._act(F.linear(z, w0)[:, None, :] + b0[None, :, :])
        h1 = self._act(F.linear(h0, w1, b1))
        out = F.linear(h1, w2, b2)
        if self.has_skip:
            ws = self._q16(self.w_skip, quant_w)
            bs = self._q16(self.b_skip, quant_w)
            out = out + (torch.einsum("bd,vcd->bvc", z, ws) + bs[None, :, :])
        return out

    def reconstruct_srgb(
        self,
        raw: torch.Tensor,
        base_srgb: torch.Tensor | None = None,
        fade: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        if self.mode == "laplacian_srgb":
            assert base_srgb is not None
            return (base_srgb + fade * raw.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
        if self.mode == "srgb_skip":
            return raw.clamp(0.0, 1.0)
        if self.mode == "linear_skip":
            return linear_to_srgb_t(raw.clamp(0.0, 1.0))
        q = raw.clamp(0.0, 1.0)
        if self.curve > 0.0:
            k = self.curve
            return torch.sqrt(q * ((1.0 + k) / k) + 0.25 / (k * k)) - 0.5 / k
        return q

    def reconstruct_linear(
        self,
        raw: torch.Tensor,
        base_srgb: torch.Tensor | None = None,
        fade: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        if self.mode == "linear_skip":
            return raw.clamp(0.0, 1.0)
        return srgb_to_linear_t(self.reconstruct_srgb(raw, base_srgb=base_srgb, fade=fade))


# ---------------------------------------------------------------------------
# Training Sampler & Full Discrete BC1 Endpoint+Selector Refinement
# ---------------------------------------------------------------------------

def make_sampler(
    images: list[torch.Tensor],
    masks: list[torch.Tensor],
    coarse_lin_0: torch.Tensor | None,
    batch: int,
    max_train_mip: int,
    split_mip: int,
    seed: int,
    hard_frac: float = 0.30,
):
    dev = images[0].device
    n_mips = len(images)
    rows = []
    hard_rows = []
    all_rgb = []
    offset = 0
    for lv in range(n_mips):
        y = images[lv]
        n = len(y)
        v, u = masks[lv].nonzero(as_tuple=True)
        r_all = torch.stack([u, v, torch.full_like(u, n), torch.full_like(u, lv), torch.full_like(u, offset)], 1).int()
        rows.append(r_all)
        all_rgb.append(y.reshape(-1, y.shape[2], 3))
        # Patchwork hard-edge mining: top 20% highest-residual / highest-gradient pixels at active mips
        if lv <= max_train_mip and len(u) > 64:
            with torch.no_grad():
                y_f = y.float() / 255.0
                if coarse_lin_0 is not None and lv < split_mip:
                    b_srgb = eval_coarse_base_srgb_grid(coarse_lin_0, n)
                    score = (y_f - b_srgb).abs().amax(dim=(2, 3))[v, u]
                else:
                    # High spatial gradient fallback when coarse_lin_0 is absent
                    gx = (y_f - y_f.roll(1, 1)).abs().amax(dim=(2, 3))
                    gy = (y_f - y_f.roll(1, 0)).abs().amax(dim=(2, 3))
                    score = torch.maximum(gx, gy)[v, u]
                thresh = torch.quantile(score[:: max(1, len(score) // 65536)], 0.80)
                h_sel = score >= thresh
                hard_rows.append(r_all[h_sel] if h_sel.sum() > 32 else r_all)
        else:
            hard_rows.append(r_all)
        offset += n * n
    rgb_all = torch.cat(all_rgb, dim=0)

    if max_train_mip == 1:
        # 512px coarse split: Mip 0 (2048) + Mip 1 (1024) ONLY — strong Mip 1 weight for silky transition!
        base_w = [0.66, 0.34]
    elif max_train_mip == 2:
        base_w = [0.68, 0.22, 0.10]
    elif max_train_mip == 3:
        base_w = [0.64, 0.21, 0.10, 0.05]
    else:
        base_w = [0.65, 0.17, 0.08, 0.04, 0.024, 0.014, 0.008, 0.005, 0.003, 0.002, 0.002, 0.002][: max_train_mip + 1]
    w = np.array(base_w, dtype=np.float64)
    w = w / w.sum()
    counts = np.diff(np.r_[0, np.rint(np.cumsum(w) * batch)]).astype(int)
    active_rows = rows[: len(counts)]
    active_hard = hard_rows[: len(counts)]

    u_counts = np.rint(counts * (1.0 - hard_frac)).astype(int)
    h_counts = counts - u_counts

    u_sizes = torch.tensor(np.repeat([len(r) for r in active_rows], u_counts), device=dev, dtype=torch.int32)
    u_add = torch.tensor(np.repeat(np.cumsum([0] + [len(r) for r in active_rows[:-1]]), u_counts), device=dev, dtype=torch.int32)
    u_entries = torch.cat(active_rows, dim=0)

    h_sizes = torch.tensor(np.repeat([len(r) for r in active_hard], h_counts), device=dev, dtype=torch.int32)
    h_add = torch.tensor(np.repeat(np.cumsum([0] + [len(r) for r in active_hard[:-1]]), h_counts), device=dev, dtype=torch.int32)
    h_entries = torch.cat(active_hard, dim=0)

    total_b = int(counts.sum())
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 1900)

    def bilerp_gt_lin(u: torch.Tensor, v: torch.Tensor, n: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
        x0 = (u - 0.5).floor().int()
        y0 = (v - 0.5).floor().int()
        def tap(i: int, j: int) -> torch.Tensor:
            return srgb_to_linear_t(rgb_all[off + ((y0 + j) & (n - 1)) * n + ((x0 + i) & (n - 1))].float() / 255.0)
        fx = (u - 0.5 - x0)[:, None, None]
        fy = (v - 0.5 - y0)[:, None, None]
        return torch.lerp(torch.lerp(tap(0, 0), tap(1, 0), fx), torch.lerp(tap(0, 1), tap(1, 1), fx), fy)

    def next_batch(filtered: bool = False, trilinear: bool = False, need_reproj: bool = False):
        if len(h_sizes) > 0:
            pos_u = (torch.rand(len(u_sizes), generator=gen, device=dev) * u_sizes).int() + u_add
            pos_h = (torch.rand(len(h_sizes), generator=gen, device=dev) * h_sizes).int() + h_add
            picked = torch.cat([u_entries[pos_u], h_entries[pos_h]], dim=0)
        else:
            pos_u = (torch.rand(len(u_sizes), generator=gen, device=dev) * u_sizes).int() + u_add
            picked = u_entries[pos_u]
        x, y, n, lv, off = picked.unbind(1)
        u0 = x.float() + 0.5
        v0 = y.float() + 0.5
        if not filtered:
            xy = torch.stack([u0 / n, v0 / n], 1)
            target = rgb_all[off + y * n + x].float() / 255.0
            base_lin = _bilerp_2d(coarse_lin_0, xy) if coarse_lin_0 is not None else None
            return xy, lv, target, None, base_lin, 1.0, None, None

        d = torch.rand((total_b, 2), generator=gen, device=dev) - 0.5
        u = u0 + d[:, 0]
        v = v0 + d[:, 1]
        xy = torch.stack([u / n, v / n], 1)
        gt_lin = bilerp_gt_lin(u, v, n, off)
        t_mip = None
        fade = 1.0
        if trilinear:
            t_mip = torch.rand((total_b, 1), generator=gen, device=dev)
            n_next = (n >> 1).clamp_min(1)
            off_next = off + n * n * (n > 1).int()
            gt_lin2 = bilerp_gt_lin(u * 0.5, v * 0.5, n_next, off_next)
            gt_lin = torch.lerp(gt_lin, gt_lin2, t_mip[:, :, None])
            if coarse_lin_0 is not None:
                lod_f = lv.float() + t_mip[:, 0]
                fade = (split_mip - lod_f).clamp(0.0, 1.0)[:, None, None]
        target = linear_to_srgb_t(gt_lin)
        base_lin = _bilerp_2d(coarse_lin_0, xy) if coarse_lin_0 is not None else None

        reproj_pack = None
        if need_reproj:
            # Paired 1-frame camera-motion step (subpixel pan +/-0.5 texel + small LOD shift +/-0.15)
            d2 = (torch.rand((total_b, 2), generator=gen, device=dev) - 0.5)
            u2 = u + d2[:, 0]
            v2 = v + d2[:, 1]
            xy2 = torch.stack([(u2 % n) / n, (v2 % n) / n], 1)
            gt_lin_r = bilerp_gt_lin(u2, v2, n, off)
            t_mip2 = None
            fade2 = 1.0
            if trilinear and t_mip is not None:
                dlod = (torch.rand((total_b, 1), generator=gen, device=dev) - 0.5) * 0.30
                t_mip2 = (t_mip + dlod).clamp(0.0, 1.0)
                n_next = (n >> 1).clamp_min(1)
                off_next = off + n * n * (n > 1).int()
                gt_lin_r2 = bilerp_gt_lin(u2 * 0.5, v2 * 0.5, n_next, off_next)
                gt_lin_r = torch.lerp(gt_lin_r, gt_lin_r2, t_mip2[:, :, None])
                if coarse_lin_0 is not None:
                    lod_f2 = lv.float() + t_mip2[:, 0]
                    fade2 = (split_mip - lod_f2).clamp(0.0, 1.0)[:, None, None]
            target2 = linear_to_srgb_t(gt_lin_r)
            base_lin2 = _bilerp_2d(coarse_lin_0, xy2) if coarse_lin_0 is not None else None
            reproj_pack = (xy2, target2, t_mip2, base_lin2, fade2)

        neighbor_xy = torch.stack([
            ((x + (d[:, 0] >= 0).int() * 2 - 1) & (n - 1)).float() + 0.5,
            ((y + (d[:, 1] >= 0).int() * 2 - 1) & (n - 1)).float() + 0.5,
        ], 1) / n[:, None]
        center_xy = torch.stack([u0 / n, v0 / n], 1)
        return xy, lv, target, t_mip, base_lin, fade, (center_xy, neighbor_xy), reproj_pack

    return next_batch, counts.tolist()


@torch.no_grad()
def discrete_bc1_refine_endpoints_and_selectors(
    field: PackedBC1Mips,
    decoder: ConditionedHybridDecoder,
    images: list[torch.Tensor],
    masks: list[torch.Tensor],
    coarse_lin_0: torch.Tensor | None,
    split_mip: int,
    max_mip: int,
    passes: int = 2,
    spike_weight: float = 0.0,
    spike_thresh: float = 6.0,
    bilerp_weight: float = 0.0,
) -> None:
    """Block-wise discrete BC1 endpoint (+/-1 RGB565) + 2-bit selector refinement at fixed FP16 weights."""
    dev = images[0].device
    lim = torch.tensor([31, 63, 31, 31, 63, 31], device=dev, dtype=torch.int32)
    scale = torch.tensor([8, 4, 8, 8, 4, 8], device=dev, dtype=torch.int32)
    rshift = torch.tensor([2, 4, 2, 2, 4, 2], device=dev, dtype=torch.int32)
    spike_thr_f = float(spike_thresh) / 255.0

    def ep_palette(ep_int: torch.Tensor) -> torch.Tensor:
        # ep_int: [B, 6] -> [B, 4, 3] float in [0, 1] matching exact DXT1 4-color byte decoder
        ep8 = ep_int * scale + (ep_int >> rshift)
        a, b = ep8.chunk(2, dim=-1)
        return torch.stack([a, (2 * a + b) // 3, (a + 2 * b) // 3, b], dim=1).float() / 255.0

    for lv in range(max_mip + 1):
        n = images[0].shape[0] >> lv
        if n < 4:
            continue
        fade_val = float(max(0.0, min(1.0, split_mip - lv))) if coarse_lin_0 is not None else 1.0
        if decoder.mode == "laplacian_srgb" and fade_val < 0.05:
            continue
        m_img = masks[lv]
        gt_img = images[lv].float() / 255.0
        base_img = eval_coarse_base_srgb_grid(coarse_lin_0, n) if (decoder.mode == "laplacian_srgb" and coarse_lin_0 is not None) else None

        # Surfaces that have an independent 1:1 physical mip at logical level lv
        # Never overwrite physical mip 0 of a downscaled surface (d>1) at lv>0 because lv=0 shares it!
        active_surfs = []
        for si, d in enumerate(field.downscales):
            phys_lv = lv - (d.bit_length() - 1)
            if (d == 1 and phys_lv == lv) or (d > 1 and phys_lv > 0):
                if 0 <= phys_lv < len(field.size_lists[si]) and field.size_lists[si][phys_lv] == n:
                    active_surfs.append((si, phys_lv))
        if not active_surfs:
            continue

        side = n // 4
        m_blk = m_img.view(side, 4, side, 4).transpose(1, 2).reshape(-1, 16)
        live = m_blk.any(dim=1).nonzero().flatten()
        gt_blk = gt_img.view(side, 4, side, 4, decoder.n_var, 3).transpose(1, 2).reshape(-1, 16, decoder.n_var, 3)
        base_blk = base_img.view(side, 4, side, 4, decoder.n_var, 3).transpose(1, 2).reshape(-1, 16, decoder.n_var, 3) if base_img is not None else None
        id16 = torch.arange(16, device=dev)

        for idx in live.split(4096):
            B = len(idx)
            m = m_blk[idx].float()  # [B, 16]
            gt = gt_blk[idx]
            base = base_blk[idx] if base_blk is not None else None
            px = ((idx % side) * 4)[:, None] + (id16 % 4)[None, :]
            py = ((idx // side) * 4)[:, None] + (id16 // 4)[None, :]
            xy = (torch.stack([px, py], -1).reshape(-1, 2).float() + 0.5) / n
            lod_t = torch.full((B * 16,), lv, dtype=torch.int32, device=dev)
            z = field.gather(xy, lod_t, quant=True).reshape(B, 16, 12)

            # Extract integer endpoints & selectors for active surfaces
            eps_int = {}
            sels_int = {}
            for si, phys_lv in active_surfs:
                off = field.offsets[si][phys_lv]
                rows = field.params[off + idx]  # [B, 22]
                eps_int[si] = torch.round(rows[:, :6] * field.levels).int().clamp(min=0)
                eps_int[si] = torch.minimum(eps_int[si], lim)
                sels_int[si] = torch.round(rows[:, 6:22] * 3.0).long().clamp(0, 3)
                pal = ep_palette(eps_int[si])
                z[:, :, si * 3 : (si + 1) * 3] = pal.gather(1, sels_int[si][:, :, None].expand(-1, -1, 3))

            # Precompute exact 3x3 interior bilinear midpoint targets for midpoint-aware endpoint search
            if bilerp_weight > 0.0:
                gt4_lin = srgb_to_linear_t(gt.reshape(B, 4, 4, decoder.n_var, 3))
                gt_mid = linear_to_srgb_t(
                    0.25 * (gt4_lin[:, :3, :3] + gt4_lin[:, :3, 1:] + gt4_lin[:, 1:, :3] + gt4_lin[:, 1:, 1:])
                ).reshape(B, 9, decoder.n_var, 3)
                m4 = m.reshape(B, 4, 4)
                m_mid = (m4[:, :3, :3] * m4[:, :3, 1:] * m4[:, 1:, :3] * m4[:, 1:, 1:]).reshape(B, 9)
                if base is not None:
                    b4_lin = srgb_to_linear_t(base.reshape(B, 4, 4, decoder.n_var, 3))
                    base_mid = linear_to_srgb_t(
                        0.25 * (b4_lin[:, :3, :3] + b4_lin[:, :3, 1:] + b4_lin[:, 1:, :3] + b4_lin[:, 1:, 1:])
                    ).reshape(B, 9, decoder.n_var, 3)
                else:
                    base_mid = None
            else:
                gt_mid = m_mid = base_mid = None

            def eval_cost(z_in: torch.Tensor) -> torch.Tensor:
                raw = decoder.forward_all_variants(z_in.reshape(-1, 12), quant_w=True).reshape(B, 16, decoder.n_var, 3)
                pred = decoder.reconstruct_srgb(raw, base_srgb=base, fade=fade_val)
                diff = pred - gt
                c = diff.square() + 0.015 * diff.abs()
                if spike_weight > 0.0:
                    c = c + spike_weight * F.relu(diff.abs() - spike_thr_f).square()
                return m * c.mean(dim=(2, 3))  # [B, 16]

            def eval_mid_blk_cost(z_in: torch.Tensor) -> torch.Tensor:
                z4 = z_in.reshape(B, 4, 4, 12)
                z_m = (0.25 * (z4[:, :3, :3] + z4[:, :3, 1:] + z4[:, 1:, :3] + z4[:, 1:, 1:])).reshape(-1, 12)
                raw_m = decoder.forward_all_variants(z_m, quant_w=True).reshape(B, 9, decoder.n_var, 3)
                pred_m = decoder.reconstruct_srgb(raw_m, base_srgb=base_mid, fade=fade_val)
                diff_m = pred_m - gt_mid
                cm = diff_m.square() + 0.015 * diff_m.abs()
                if spike_weight > 0.0:
                    cm = cm + spike_weight * F.relu(diff_m.abs() - spike_thr_f).square()
                return (m_mid * cm.mean(dim=(2, 3))).sum(dim=1) * (16.0 / 9.0)

            cur_err = eval_cost(z)
            surf_ids = [si for si, _ in active_surfs]
            for p_i in range(passes):
                # 1. Paired exhaustive selector search (4^2 = 16 joint combos for paired full-res surfaces!)
                order = list(surf_ids)
                if len(order) >= 3 and (p_i % 2 == 1):
                    order[1], order[2] = order[2], order[1]
                pals = {si: ep_palette(eps_int[si]) for si in surf_ids}
                for pos in range(0, len(order), 2):
                    grp = order[pos : pos + 2]
                    best_e = cur_err
                    best_z = z.clone()
                    best_codes = {si: sels_int[si].clone() for si in grp}
                    z_try = z.clone()
                    for combo in range(4 ** len(grp)):
                        for j, si in enumerate(grp):
                            c_code = (combo >> (2 * j)) & 3
                            z_try[:, :, si * 3 : (si + 1) * 3] = pals[si][:, c_code : c_code + 1, :].expand(-1, 16, -1)
                        e_try = eval_cost(z_try)
                        better = (e_try < best_e - 1e-10) & (m > 0.5)
                        best_e = torch.where(better, e_try, best_e)
                        best_z = torch.where(better[:, :, None], z_try, best_z)
                        for j, si in enumerate(grp):
                            c_code = (combo >> (2 * j)) & 3
                            best_codes[si] = torch.where(better, torch.full_like(best_codes[si], c_code), best_codes[si])
                    z.copy_(best_z)
                    cur_err = best_e
                    for si in grp:
                        sels_int[si] = best_codes[si]

                # 2. +/-1 RGB565 coordinate descent on all 6 endpoint channels per active surface
                ch_order = [1, 4, 0, 3, 2, 5] if (p_i % 2 == 0) else [5, 2, 3, 0, 4, 1]
                for si, _ in active_surfs:
                    blk_err = cur_err.sum(dim=1) + (bilerp_weight * eval_mid_blk_cost(z) if bilerp_weight > 0.0 else 0.0)
                    for ch in ch_order:
                        start_ep = eps_int[si].clone()
                        for delta in (1, -1):
                            trial = start_ep.clone()
                            trial[:, ch] = (trial[:, ch] + delta).clamp(min=0)
                            trial[:, ch] = torch.minimum(trial[:, ch], lim[ch])
                            pal = ep_palette(trial)
                            z_try = z.clone()
                            z_try[:, :, si * 3 : (si + 1) * 3] = pal.gather(1, sels_int[si][:, :, None].expand(-1, -1, 3))
                            e_try = eval_cost(z_try)
                            b_try = e_try.sum(dim=1) + (bilerp_weight * eval_mid_blk_cost(z_try) if bilerp_weight > 0.0 else 0.0)
                            better = b_try < blk_err - 1e-10
                            eps_int[si] = torch.where(better[:, None], trial, eps_int[si])
                            blk_err = torch.where(better, b_try, blk_err)
                            cur_err = torch.where(better[:, None], e_try, cur_err)
                        pal = ep_palette(eps_int[si])
                        z[:, :, si * 3 : (si + 1) * 3] = pal.gather(1, sels_int[si][:, :, None].expand(-1, -1, 3))

            # Write refined endpoints & selectors back into field.params
            for si, phys_lv in active_surfs:
                off = field.offsets[si][phys_lv]
                field.params[off + idx, :6] = eps_int[si].float() / field.levels
                field.params[off + idx, 6:22] = sels_int[si].float() / 3.0


# ---------------------------------------------------------------------------
# HLSL .cginc & Unity Shader Export
# ---------------------------------------------------------------------------

def _f4(v: list[float]) -> str:
    arr = list(v) + [0.0] * (4 - len(v))
    return f"float4({arr[0]:+.9e}f, {arr[1]:+.9e}f, {arr[2]:+.9e}f, {arr[3]:+.9e}f)"


def export_hlsl_cginc(
    decoder: ConditionedHybridDecoder,
    out_path: Path,
    base_size: int,
    coarse_size: int,
    preset_name: str,
) -> dict[str, Any]:
    n_var = decoder.n_var
    width = decoder.width
    assert width % 4 == 0
    w_v4 = width // 4
    split_mip = int(round(math.log2(base_size // coarse_size))) if coarse_size > 0 else 99

    w0 = decoder.w0.detach().cpu().half().float().numpy()
    b0 = decoder.b0_var.detach().cpu().half().float().numpy()
    w1 = decoder.w1.detach().cpu().half().float().numpy()
    b1 = decoder.b1.detach().cpu().half().float().numpy()
    w2 = decoder.w2.detach().cpu().half().float().numpy()
    b2 = decoder.b2.detach().cpu().half().float().numpy()
    ws = decoder.w_skip.detach().cpu().half().float().numpy()
    bs = decoder.b_skip.detach().cpu().half().float().numpy()

    lines: list[str] = []
    lines.append("// ===========================================================================")
    lines.append("// Auto-generated by vrc_hybrid_ntc.py — DX11 SM 5.0 Hybrid NTC Decoder")
    lines.append(f"// Mode: {decoder.mode} ({decoder.activation.upper()}) | Preset: {preset_name} | Variants: {n_var} | Width: {width}")
    lines.append(f"// Base: {base_size}px | Coarse native BC1 split: {coarse_size}px (Mip {split_mip})")
    lines.append("// Precision: FP16-rounded constants stored in shader bytecode (0 B VRAM)")
    lines.append("// ===========================================================================")
    lines.append("#ifndef VRC_HYBRID_NTC_DECODER_INCLUDED")
    lines.append("#define VRC_HYBRID_NTC_DECODER_INCLUDED")
    lines.append("")
    lines.append(f"#define VRC_HNTC_VARIANTS {n_var}")
    lines.append(f"#define VRC_HNTC_BASE_SIZE {float(base_size):.1f}f")
    lines.append(f"#define VRC_HNTC_SPLIT_MIP {int(split_mip)}")
    lines.append(f"#define VRC_HNTC_MODE_LAPLACIAN {1 if decoder.mode == 'laplacian_srgb' else 0}")
    lines.append(f"#define VRC_HNTC_LINEAR_OUT {1 if decoder.mode == 'linear_skip' else 0}")
    lines.append("")

    if decoder.activation == "silu":
        lines.append("inline float4 vrcHntcAct4(float4 x) { return x / (1.0f + exp(-x)); }")
    else:
        lines.append("inline float4 vrcHntcAct4(float4 x) { return max(x, 0.0f); }")
    lines.append("")

    for k in range(w_v4):
        lines.append(f"static const float4 kHntcB0_{k}[{n_var}] = {{")
        for v in range(n_var):
            comma = "," if v + 1 < n_var else ""
            lines.append(f"    {_f4(b0[v, k*4:(k+1)*4].tolist())}{comma}")
        lines.append("};")

    lines.append(f"static const float4 kHntcW0[{12 * w_v4}] = {{")
    for i in range(12):
        for k in range(w_v4):
            idx = i * w_v4 + k
            comma = "," if idx + 1 < 12 * w_v4 else ""
            lines.append(f"    {_f4(w0[k*4:(k+1)*4, i].tolist())}{comma}")
    lines.append("};")

    lines.append(f"static const float4 kHntcB1[{w_v4}] = {{")
    for k in range(w_v4):
        comma = "," if k + 1 < w_v4 else ""
        lines.append(f"    {_f4(b1[k*4:(k+1)*4].tolist())}{comma}")
    lines.append("};")

    lines.append(f"static const float4 kHntcW1[{width * w_v4}] = {{")
    for i in range(width):
        for k in range(w_v4):
            idx = i * w_v4 + k
            comma = "," if idx + 1 < width * w_v4 else ""
            lines.append(f"    {_f4(w1[k*4:(k+1)*4, i].tolist())}{comma}")
    lines.append("};")

    lines.append(f"static const float4 kHntcB2 = {_f4(b2.tolist())};")
    lines.append(f"static const float4 kHntcW2[{width}] = {{")
    for i in range(width):
        comma = "," if i + 1 < width else ""
        lines.append(f"    {_f4(w2[:, i].tolist())}{comma}")
    lines.append("};")

    if decoder.has_skip:
        lines.append(f"static const float4 kHntcSkipB[{n_var}] = {{")
        for v in range(n_var):
            comma = "," if v + 1 < n_var else ""
            lines.append(f"    {_f4(bs[v].tolist())}{comma}")
        lines.append("};")
        lines.append(f"static const float4 kHntcSkipW[{n_var * 12}] = {{")
        for v in range(n_var):
            for d in range(12):
                idx = v * 12 + d
                comma = "," if idx + 1 < n_var * 12 else ""
                lines.append(f"    {_f4(ws[v, :, d].tolist())}{comma}")
        lines.append("};")

    lines.append("")
    lines.append("inline float3 vrcHntcDecode(float4 z0, float4 z1, float4 z2, uint variant)")
    lines.append("{")
    for k in range(w_v4):
        lines.append(f"    float4 h0_{k} = kHntcB0_{k}[variant];")
    z_names = ["z0.x", "z0.y", "z0.z", "z0.w", "z1.x", "z1.y", "z1.z", "z1.w", "z2.x", "z2.y", "z2.z", "z2.w"]
    for i, zn in enumerate(z_names):
        for k in range(w_v4):
            lines.append(f"    h0_{k} = mad(kHntcW0[{i * w_v4 + k}], {zn}, h0_{k});")
    for k in range(w_v4):
        lines.append(f"    h0_{k} = vrcHntcAct4(h0_{k});")

    for k in range(w_v4):
        lines.append(f"    float4 h1_{k} = kHntcB1[{k}];")
    for i in range(width):
        h_ref = f"h0_{i // 4}.{['x', 'y', 'z', 'w'][i % 4]}"
        for k in range(w_v4):
            lines.append(f"    h1_{k} = mad(kHntcW1[{i * w_v4 + k}], {h_ref}, h1_{k});")
    for k in range(w_v4):
        lines.append(f"    h1_{k} = vrcHntcAct4(h1_{k});")

    if decoder.has_skip:
        lines.append("    float4 acc = kHntcB2 + kHntcSkipB[variant];")
        lines.append("    uint sb = variant * 12u;")
        for i, zn in enumerate(z_names):
            lines.append(f"    acc = mad(kHntcSkipW[sb + {i}u], {zn}, acc);")
    else:
        lines.append("    float4 acc = kHntcB2;")
    for i in range(width):
        h_ref = f"h1_{i // 4}.{['x', 'y', 'z', 'w'][i % 4]}"
        lines.append(f"    acc = mad(kHntcW2[{i}], {h_ref}, acc);")

    if decoder.mode == "laplacian_srgb":
        lines.append("    return clamp(acc.xyz, -1.0f, 1.0f);")
    elif decoder.mode in ("linear_skip", "srgb_skip"):
        lines.append("    return saturate(acc.xyz);")
    else:
        lines.append("    float3 q = saturate(acc.xyz);")
        if decoder.curve > 0.0:
            k = decoder.curve
            c1 = (1.0 + k) / k
            c2 = 0.25 / (k * k)
            c3 = 0.5 / k
            lines.append(f"    return sqrt(mad(q, {c1:.10e}f, {c2:.10e}f)) - {c3:.10e}f;")
        else:
            lines.append("    return q;")
    lines.append("}")
    lines.append("")
    lines.append("inline float3 vrcHntcSrgbToLinear(float3 s)")
    lines.append("{")
    lines.append("    float3 lo = s * (1.0f / 12.92f);")
    lines.append("    float3 hi = pow((s + 0.055f) / 1.055f, 2.4f);")
    lines.append("    return lerp(lo, hi, step(0.04045f, s));")
    lines.append("}")
    lines.append("inline float3 vrcHntcLinearToSrgb(float3 l)")
    lines.append("{")
    lines.append("    float3 lc = max(l, 0.0f);")
    lines.append("    float3 lo = lc * 12.92f;")
    lines.append("    float3 hi = pow(max(lc, 1e-9f), 1.0f / 2.4f) * 1.055f - 0.055f;")
    lines.append("    return lerp(lo, hi, step(0.0031308f, lc));")
    lines.append("}")
    lines.append("#endif")

    out_path.write_text("\n".join(lines) + "\n")
    vec4_count = (n_var * w_v4) + (12 * w_v4) + w_v4 + (width * w_v4) + 1 + width + ((n_var + n_var * 12) if decoder.has_skip else 0)
    est_mad = (12 * w_v4) + (width * w_v4) + width + (12 if decoder.has_skip else 0)
    return {"cginc_path": str(out_path), "static_float4s": vec4_count, "est_vec4_mads": est_mad}


def export_unity_shader(out_path: Path, cginc_name: str, coarse_size: int, n_var: int = 16) -> None:
    max_var = max(1, int(n_var) - 1)
    # ForwardAdd: when coarse_size > 0 (Hybrid mode), sample native CoarseArray with zero NTC ALU;
    # when coarse_size == 0 (pure NTC), decode the active variant so additional lights match the variant.
    if coarse_size > 0:
        fwd_add_includes = ""
        fwd_add_decls = """            Texture2DArray _CoarseArray;
            SamplerState sampler_CoarseArray;"""
        fwd_add_albedo_stmt = "float3 albedoLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(i.uv, (float)variant), dx, dy).rgb;"
    else:
        fwd_add_includes = f'#include "{cginc_name}"'
        fwd_add_decls = """            Texture2D _Lat0, _Lat1, _Lat2, _Lat3;
            SamplerState sampler_Lat0;"""
        fwd_add_albedo_stmt = """float3 _fa_l0 = _Lat0.SampleGrad(sampler_Lat0, i.uv, dx, dy).rgb;
                float3 _fa_l1 = _Lat1.SampleGrad(sampler_Lat0, i.uv, dx, dy).rgb;
                float3 _fa_l2 = _Lat2.SampleGrad(sampler_Lat0, i.uv, dx, dy).rgb;
                float3 _fa_l3 = _Lat3.SampleGrad(sampler_Lat0, i.uv, dx, dy).rgb;
                float3 _fa_dec = vrcHntcDecode(float4(_fa_l0, _fa_l1.r), float4(_fa_l1.gb, _fa_l2.rg), float4(_fa_l2.b, _fa_l3), variant);
            #if VRC_HNTC_LINEAR_OUT
                float3 albedoLin = _fa_dec;
            #else
                float3 albedoLin = vrcHntcSrgbToLinear(_fa_dec);
            #endif"""
    shader_src = f"""// =============================================================================
// VRC Hybrid Mip-Split / Laplacian Residual NTC Wardrobe Shader (DX11 SM 5.0)
// Generated by vrc_hybrid_ntc.py
// NTC runs in ForwardBase only (when coarse_size > 0); ForwardAdd uses native CoarseArray & ShadowCaster is zero-NTC.
// =============================================================================
Shader "VRC/HybridNTC/WardrobeSM5"
{{
    Properties
    {{
        [Header(VRChat Safety Fallback 256px BC1)]
        _MainTex ("Safety Fallback Albedo", 2D) = "white" {{}}
        [Header(Neural Latent Pyramid Linear BC1 sRGB OFF)]
        [NoScaleOffset] _Lat0 ("Latent 0 (Linear BC1)", 2D) = "gray" {{}}
        [NoScaleOffset] _Lat1 ("Latent 1 (Linear BC1)", 2D) = "gray" {{}}
        [NoScaleOffset] _Lat2 ("Latent 2 (Linear BC1)", 2D) = "gray" {{}}
        [NoScaleOffset] _Lat3 ("Latent 3 (Linear BC1)", 2D) = "gray" {{}}
        [Header(Native Coarse BC1 Array sRGB ON)]
        [NoScaleOffset] _CoarseArray ("Coarse Native BC1 Array ({coarse_size}px)", 2DArray) = "" {{}}
        [Header(Optional Shared Normal and Metallic)]
        [NoScaleOffset] _BumpMap ("Normal Map", 2D) = "bump" {{}}
        _Metallic ("Metallic", Range(0, 1)) = 0.0
        _Glossiness ("Smoothness", Range(0, 1)) = 0.2
        [Header(Wardrobe Variant Selector)]
        _VariantIndex ("Variant Index", Range(0, {max_var})) = 0
    }}
    SubShader
    {{
        Tags {{ "RenderType"="Opaque" "Queue"="Geometry" "VRCFallback"="Standard" }}
        Pass
        {{
            Name "FORWARD"
            Tags {{ "LightMode"="ForwardBase" }}
            CGPROGRAM
            #pragma target 5.0
            #pragma require 2darray
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"
            #include "{cginc_name}"

            Texture2D _Lat0, _Lat1, _Lat2, _Lat3;
            SamplerState sampler_Lat0;
            Texture2DArray _CoarseArray;
            SamplerState sampler_CoarseArray;
            sampler2D _MainTex;
            float4 _MainTex_ST;
            sampler2D _BumpMap;
            float _Metallic, _Glossiness, _VariantIndex;

            struct appdata
            {{
                float4 vertex  : POSITION;
                float3 normal  : NORMAL;
                float4 tangent : TANGENT;
                float2 uv      : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            }};
            struct v2f
            {{
                float4 pos      : SV_POSITION;
                float2 uv       : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                float3 tspace0  : TEXCOORD2;
                float3 tspace1  : TEXCOORD3;
                float3 tspace2  : TEXCOORD4;
                SHADOW_COORDS(5)
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            }};

            v2f vert(appdata v)
            {{
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_TRANSFER_INSTANCE_ID(v, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal);
                float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.tspace0 = float3(wT.x, wB.x, wN.x);
                o.tspace1 = float3(wT.y, wB.y, wN.y);
                o.tspace2 = float3(wT.z, wB.z, wN.z);
                TRANSFER_SHADOW(o);
                return o;
            }}

            inline float3 SampleHybridAlbedoLinear(float2 uv, float2 dx, float2 dy, uint variant)
            {{
                float rho2 = max(dot(dx, dx), dot(dy, dy)) * (VRC_HNTC_BASE_SIZE * VRC_HNTC_BASE_SIZE);
                float lod = 0.5f * log2(max(rho2, 1e-8f));
                float3 outLin = 0.0f;

            #if VRC_HNTC_SPLIT_MIP < 50
                [branch] if (lod >= (float)VRC_HNTC_SPLIT_MIP)
                {{
                    // Fast far-distance path: 1 hardware tap, 0 MLP ALU, exact 0.000 shimmer!
                    outLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)variant), dx, dy).rgb;
                }}
                else
                {{
            #endif
            #if VRC_HNTC_MODE_LAPLACIAN
                #if VRC_HNTC_SPLIT_MIP == 1
                    // Single-mip Lat0..Lat3 (Mip 0 only): SampleLevel 0 avoids derivative scaling + exp2 ALU
                    float3 l0 = _Lat0.SampleLevel(sampler_Lat0, uv, 0.0f).rgb;
                    float3 l1 = _Lat1.SampleLevel(sampler_Lat0, uv, 0.0f).rgb;
                    float3 l2 = _Lat2.SampleLevel(sampler_Lat0, uv, 0.0f).rgb;
                    float3 l3 = _Lat3.SampleLevel(sampler_Lat0, uv, 0.0f).rgb;
                #else
                    // Clamp latent LOD <= (split_mip - 1) so hardware never mixes in untrained Lat[split_mip],
                    // then perform exact DX11 linear-light trilinear fade into native CoarseArray!
                    float latClamp = (lod > ((float)VRC_HNTC_SPLIT_MIP - 1.0f)) ? exp2(((float)VRC_HNTC_SPLIT_MIP - 1.0f) - lod) : 1.0f;
                    float2 ldx = dx * latClamp;
                    float2 ldy = dy * latClamp;
                    float3 l0 = _Lat0.SampleGrad(sampler_Lat0, uv, ldx, ldy).rgb;
                    float3 l1 = _Lat1.SampleGrad(sampler_Lat0, uv, ldx, ldy).rgb;
                    float3 l2 = _Lat2.SampleGrad(sampler_Lat0, uv, ldx, ldy).rgb;
                    float3 l3 = _Lat3.SampleGrad(sampler_Lat0, uv, ldx, ldy).rgb;
                #endif
                    float3 decoded = vrcHntcDecode(float4(l0, l1.r), float4(l1.gb, l2.rg), float4(l2.b, l3), variant);
                    float3 baseLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)variant), dx, dy).rgb;
                    float3 baseSrgb = vrcHntcLinearToSrgb(baseLin);
                    float3 ntcLin = vrcHntcSrgbToLinear(saturate(baseSrgb + decoded));
                    float fade = saturate((float)VRC_HNTC_SPLIT_MIP - lod);
                    outLin = lerp(baseLin, ntcLin, fade);
            #else
                    float3 l0 = _Lat0.SampleGrad(sampler_Lat0, uv, dx, dy).rgb;
                    float3 l1 = _Lat1.SampleGrad(sampler_Lat0, uv, dx, dy).rgb;
                    float3 l2 = _Lat2.SampleGrad(sampler_Lat0, uv, dx, dy).rgb;
                    float3 l3 = _Lat3.SampleGrad(sampler_Lat0, uv, dx, dy).rgb;
                    float3 decoded = vrcHntcDecode(float4(l0, l1.r), float4(l1.gb, l2.rg), float4(l2.b, l3), variant);
                #if VRC_HNTC_LINEAR_OUT
                    float3 ntcLin = decoded;
                #else
                    float3 ntcLin = vrcHntcSrgbToLinear(decoded);
                #endif
                #if VRC_HNTC_SPLIT_MIP < 50
                    [branch] if (lod > ((float)VRC_HNTC_SPLIT_MIP - 1.0f))
                    {{
                        float3 coarseLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)variant), dx, dy).rgb;
                        outLin = lerp(ntcLin, coarseLin, saturate(lod - ((float)VRC_HNTC_SPLIT_MIP - 1.0f)));
                    }}
                    else
                    {{
                        outLin = ntcLin;
                    }}
                #else
                    outLin = ntcLin;
                #endif
            #endif
            #if VRC_HNTC_SPLIT_MIP < 50
                }}
            #endif
                return outLin;
            }}

            fixed4 frag(v2f i) : SV_Target
            {{
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv);
                float2 dy = ddy(i.uv);
                uint variant = min((uint)round(max(_VariantIndex, 0.0f)), (uint)(VRC_HNTC_VARIANTS - 1));
                float3 albedoLin = SampleHybridAlbedoLinear(i.uv, dx, dy, variant);

                float3 nTS = UnpackNormal(tex2Dgrad(_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.tspace0, nTS), dot(i.tspace1, nTS), dot(i.tspace2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);

                float omr;
                float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);

                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight mainLight;
                mainLight.color = _LightColor0.rgb * atten;
                mainLight.dir = lightDir;

                UnityIndirect gi;
                gi.diffuse = max(0.0f, ShadeSH9(float4(wN, 1.0f)));
            #ifdef VERTEXLIGHT_ON
                gi.diffuse += Shade4PointLights(
                    unity_4LightPosX0, unity_4LightPosY0, unity_4LightPosZ0,
                    unity_LightColor[0].rgb, unity_LightColor[1].rgb, unity_LightColor[2].rgb, unity_LightColor[3].rgb,
                    unity_4LightAtten0, i.worldPos, wN);
            #endif
                float4 env = UNITY_SAMPLE_TEXCUBE_LOD(unity_SpecCube0, reflect(-viewDir, wN), (1.0f - _Glossiness) * UNITY_SPECCUBE_LOD_STEPS);
                gi.specular = DecodeHDR(env, unity_SpecCube0_HDR);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, mainLight, gi);
            }}
            ENDCG
        }}

        // ForwardAdd: zero-NTC native CoarseArray when coarse_size > 0; decodes active variant if pure NTC
        Pass
        {{
            Name "FORWARD_DELTA"
            Tags {{ "LightMode"="ForwardAdd" }}
            Blend One One
            ZWrite Off
            CGPROGRAM
            #pragma target 5.0
            #pragma require 2darray
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdadd_fullshadows
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"
            {fwd_add_includes}

{fwd_add_decls}
            sampler2D _MainTex;
            float4 _MainTex_ST;
            sampler2D _BumpMap;
            float _Metallic, _Glossiness, _VariantIndex;

            struct appdata
            {{
                float4 vertex  : POSITION;
                float3 normal  : NORMAL;
                float4 tangent : TANGENT;
                float2 uv      : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            }};
            struct v2f
            {{
                float4 pos      : SV_POSITION;
                float2 uv       : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                float3 tspace0  : TEXCOORD2;
                float3 tspace1  : TEXCOORD3;
                float3 tspace2  : TEXCOORD4;
                UNITY_LIGHTING_COORDS(5, 6)
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            }};

            v2f vert(appdata v)
            {{
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_TRANSFER_INSTANCE_ID(v, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal);
                float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.tspace0 = float3(wT.x, wB.x, wN.x);
                o.tspace1 = float3(wT.y, wB.y, wN.y);
                o.tspace2 = float3(wT.z, wB.z, wN.z);
                UNITY_TRANSFER_LIGHTING(o, v.uv);
                return o;
            }}

            fixed4 frag(v2f i) : SV_Target
            {{
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv);
                float2 dy = ddy(i.uv);
                uint variant = min((uint)round(max(_VariantIndex, 0.0f)), {max_var}u);
                {fwd_add_albedo_stmt}

                float3 nTS = UnpackNormal(tex2Dgrad(_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.tspace0, nTS), dot(i.tspace1, nTS), dot(i.tspace2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(UnityWorldSpaceLightDir(i.worldPos));

                float omr;
                float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);

                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight addLight;
                addLight.color = _LightColor0.rgb * atten;
                addLight.dir = lightDir;

                UnityIndirect zeroGi;
                UNITY_INITIALIZE_OUTPUT(UnityIndirect, zeroGi);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, addLight, zeroGi);
            }}
            ENDCG
        }}

        // Zero-NTC opaque ShadowCaster: no neural ops, no constant-table bloat!
        Pass
        {{
            Name "ShadowCaster"
            Tags {{ "LightMode"="ShadowCaster" }}
            ZWrite On ZTest LEqual
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_shadowcaster
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            struct appdata
            {{
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            }};
            struct v2f
            {{
                V2F_SHADOW_CASTER;
                UNITY_VERTEX_OUTPUT_STEREO
            }};
            v2f vert(appdata v)
            {{
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                TRANSFER_SHADOW_CASTER_NORMALOFFSET(o);
                return o;
            }}
            float4 frag(v2f i) : SV_Target
            {{
                SHADOW_CASTER_FRAGMENT(i);
            }}
            ENDCG
        }}
    }}
    Fallback "Standard"
}}
"""
    out_path.write_text(shader_src)


# ---------------------------------------------------------------------------
# Subcommand 1: ANALYZE
# ---------------------------------------------------------------------------

def cmd_analyze(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    paths, mask, size = discover_inputs(input_dir, Path(args.mask) if args.mask else None, full_uv=args.full_uv)
    n_var = len(paths)

    vram_2k_bc7 = n_var * bc7_chain_bytes(size) / 1048576.0
    vram_2k_bc1 = n_var * bc1_chain_bytes(size) / 1048576.0
    vram_1k_bc1 = n_var * bc1_chain_bytes(size // 2) / 1048576.0
    fallback_mib = bc1_chain_bytes(256) / 1048576.0

    print(f"=== VRC Hybrid NTC Pre-Flight Analysis: {input_dir.name} ===")
    print(f"Variants: {n_var} | Resolution: {size}x{size} | Occupied UV coverage: {mask.mean()*100:.1f}%")
    print(f"\nConventional VRChat VRAM (all {n_var} variants, full mips):")
    print(f"  Native {size}px BC7 : {vram_2k_bc7:6.2f} MiB")
    print(f"  Native {size}px BC1 : {vram_2k_bc1:6.2f} MiB")
    print(f"  Half   {size//2}px BC1 : {vram_1k_bc1:6.2f} MiB")
    print("\nLaplacian Hybrid Mip-Split NTC Options (incl. 256px fallback + native coarse array):")
    for pname in ("ultra", "high", "low"):
        ds = PRESETS[pname]
        lat_mib = sum(bc1_chain_bytes(size // d) for d in ds) / 1048576.0
        lat_m0_mib = sum(bc1_mip_bytes(size // d) for d in ds) / 1048576.0
        for csz in (256, 512, 1024):
            if csz >= size:
                continue
            coarse_mib = n_var * bc1_chain_bytes(csz) / 1048576.0
            use_lat = lat_m0_mib if csz == size // 2 else lat_mib
            tag = " [Mip0-only latents!]" if csz == size // 2 else ""
            tot = use_lat + coarse_mib + fallback_mib
            print(f"  {pname:6s} + {csz:4d}px native coarse : {tot:6.2f} MiB  "
                  f"({vram_2k_bc1/tot:4.2f}x vs BC1, {vram_2k_bc7/tot:4.2f}x vs BC7 | "
                  f"lat={use_lat:.2f} + coarse={coarse_mib:.2f} + fb={fallback_mib:.2f}){tag}")


# ---------------------------------------------------------------------------
# Subcommand 2: ENCODE
# ---------------------------------------------------------------------------

def cmd_encode(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    input_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_row_order = getattr(args, "input_row_order", "top_down")
    if input_row_order == "unity_bottom_up":
        flip_y = False
        row_order = "unity_bottom_up"
    else:
        flip_y = bool(getattr(args, "flip_y", True))
        row_order = "unity_bottom_up" if flip_y else "top_down"
    src = load_source_pyramid(
        input_dir,
        Path(args.mask) if args.mask else None,
        dev,
        full_uv=args.full_uv,
        bc1_reference=True,
        flip_y=flip_y,
    )
    size = src["size"]
    n_var = src["n_var"]
    images = src["images"]
    masks = src["masks"]
    downscales = PRESETS[args.preset]
    coarse_size = int(args.coarse_size)
    if args.mode == "laplacian_srgb":
        assert coarse_size > 0, "laplacian_srgb mode requires --coarse-size > 0 (e.g. 256 or 512)"
    assert coarse_size == 0 or (coarse_size < size and (coarse_size & (coarse_size - 1)) == 0)
    split_mip = int(round(math.log2(size // coarse_size))) if coarse_size > 0 else (size.bit_length() - 1)

    # For laplacian_srgb, Mip >= split_mip has residual == 0 identically, so train ONLY on Mips 0..(split_mip-1)!
    if args.mode == "laplacian_srgb":
        max_train_mip = max(0, split_mip - 1)
    else:
        max_train_mip = min(split_mip, size.bit_length() - 1)

    coarse_lin_0 = srgb_to_linear_t(images[split_mip].float() / 255.0) if coarse_size > 0 else None

    # Build initialization target fields (for SVD + BC1 line-fit init)
    with torch.no_grad():
        init_fields = []
        init_lvs = min(max_train_mip + 2, len(images))
        for lv in range(init_lvs):
            y_srgb = images[lv].float() / 255.0
            if args.mode == "laplacian_srgb":
                assert coarse_lin_0 is not None
                b_srgb = eval_coarse_base_srgb_grid(coarse_lin_0, y_srgb.shape[0])
                init_fields.append(y_srgb - b_srgb)
            elif args.mode == "linear_skip":
                init_fields.append(srgb_to_linear_t(y_srgb))
            else:
                init_fields.append(y_srgb)

    mean_vec, proj_enc, proj_dec, z_bias = compute_svd_basis(init_fields[0], masks[0])
    field = PackedBC1Mips(init_fields, downscales, mean_vec, proj_enc, z_bias).to(dev)
    del init_fields
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    decoder = ConditionedHybridDecoder(
        n_var=n_var,
        width=args.width,
        mode=args.mode,
        activation=args.activation,
        curve=args.curve,
        mean_vec=mean_vec,
        proj_dec=proj_dec,
        z_bias=z_bias,
    ).to(dev)

    batch_fn, _ = make_sampler(
        images, masks, coarse_lin_0 if args.mode == "laplacian_srgb" else None,
        args.batch, max_train_mip, split_mip, args.seed, hard_frac=args.hard_frac,
    )
    opt = torch.optim.Adam(
        [
            {"params": field.parameters(), "lr": args.latent_lr},
            {"params": decoder.parameters(), "lr": args.net_lr},
        ],
        betas=(0.9, 0.99),
        eps=1e-9,
        fused=(dev.type == "cuda"),
    )

    print(
        f"Training {args.mode} ({args.activation}) | preset={args.preset} {downscales} | width={args.width} | "
        f"coarse={coarse_size}px (Mip {split_mip}, train 0..{max_train_mip}) | steps={args.steps} | dev={dev}"
    )

    for step in range(args.steps):
        frac = step / max(args.steps - 1, 1)
        lr_mul = 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * frac))
        opt.param_groups[0]["lr"] = args.latent_lr * lr_mul
        opt.param_groups[1]["lr"] = args.net_lr * lr_mul
        opt.zero_grad(set_to_none=True)

        filtered = (step % 2 == 1)
        trilinear = filtered and (step % 4 == 3)
        need_reproj = filtered and (args.reproj_weight > 0.0)
        xy, lv, target_srgb, t_mip, base_lin, fade, pair_xy, reproj_pack = batch_fn(
            filtered=filtered, trilinear=trilinear, need_reproj=need_reproj,
        )
        quant_lat = frac >= 0.04
        quant_w = frac >= 0.55

        def eval_forward(xy_in, t_mip_in, base_lin_in, fade_in):
            if args.mode == "laplacian_srgb":
                z_in = field.gather(xy_in, lv, quant=quant_lat)
                if t_mip_in is not None:
                    lv_next = (lv + 1).clamp_max(max_train_mip)
                    has_next = (lv < max_train_mip).float()[:, None]
                    z_in = torch.lerp(z_in, field.gather(xy_in, lv_next, quant=quant_lat), t_mip_in * has_next)
                raw_in = decoder.forward_all_variants(z_in, quant_w=quant_w)
                assert base_lin_in is not None
                base_srgb_in = linear_to_srgb_t(base_lin_in)
                ntc_srgb_in = (base_srgb_in + raw_in.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
                if isinstance(fade_in, torch.Tensor):
                    pred_in = linear_to_srgb_t(torch.lerp(base_lin_in, srgb_to_linear_t(ntc_srgb_in), fade_in))
                else:
                    pred_in = ntc_srgb_in
                return pred_in, raw_in
            z_in = field.gather(xy_in, lv, quant=quant_lat)
            if t_mip_in is not None:
                lv_next = (lv + 1).clamp_max(len(images) - 1)
                z_in = torch.lerp(z_in, field.gather(xy_in, lv_next, quant=quant_lat), t_mip_in)
            raw_in = decoder.forward_all_variants(z_in, quant_w=quant_w)
            return decoder.reconstruct_srgb(raw_in), raw_in

        pred_srgb, raw = eval_forward(xy, t_mip, base_lin, fade)
        err = pred_srgb - target_srgb

        loss = (err.square() + 0.02 * torch.sqrt(err.square() + 1e-5)).mean()
        if args.spike_weight > 0.0:
            thr_f = args.spike_thresh / 255.0
            loss = loss + args.spike_weight * F.relu(err.abs() - thr_f).square().mean()

        if reproj_pack is not None and args.reproj_weight > 0.0:
            xy2, target2_srgb, t_mip2, base_lin2, fade2 = reproj_pack
            pred2_srgb, _ = eval_forward(xy2, t_mip2, base_lin2, fade2)
            err2 = pred2_srgb - target2_srgb
            rdelta = err - err2
            loss = loss + args.reproj_weight * rdelta.square().mean()
            if args.spike_weight > 0.0:
                thr_f = args.spike_thresh / 255.0
                loss = loss + 0.5 * args.spike_weight * F.relu(rdelta.abs() - thr_f).square().mean()
        if args.mode == "laplacian_srgb":
            assert base_lin is not None
            raw_tgt = target_srgb - linear_to_srgb_t(base_lin)
            loss = loss + args.raw_penalty * (raw - raw_tgt).square().mean()
        elif args.mode == "srgb_skip":
            loss = loss + args.raw_penalty * (raw - target_srgb).square().mean()
        elif args.mode == "linear_skip":
            loss = loss + args.raw_penalty * (raw - srgb_to_linear_t(target_srgb)).square().mean() + 0.15 * F.relu(-raw).square().mean()
        else:
            k = decoder.curve
            q_tgt = target_srgb * (1.0 + k * target_srgb) / (1.0 + k) if k > 0 else target_srgb
            loss = loss + args.raw_penalty * (raw - q_tgt).square().mean()

        # Mild bilinear commutativity regularization on filtered steps (keeps transition smooth without killing sharpness)
        if filtered and pair_xy is not None and args.comm_weight > 0.0:
            c_xy, n_xy = pair_xy
            zc = field.gather(c_xy, lv, quant=quant_lat)
            zn = field.gather(n_xy, lv, quant=quant_lat)
            zm = 0.5 * (zc + zn)
            rc = decoder.forward_all_variants(zc, quant_w=quant_w)
            rn = decoder.forward_all_variants(zn, quant_w=quant_w)
            rm = decoder.forward_all_variants(zm, quant_w=quant_w)
            loss = loss + args.comm_weight * (rm - 0.5 * (rc + rn)).square().mean()

        loss.backward()
        opt.step()
        with torch.no_grad():
            field.params.clamp_(0.0, 1.0)

        if step == 0 or (step + 1) % max(1, args.steps // 6) == 0 or step == args.steps - 1:
            with torch.no_grad():
                mae = float(err.abs().mean().item() * 255.0)
                psnr = float(-10.0 * math.log10(max(float(err.square().mean().item()), 1e-12)))
                print(f"  step {step+1:5d}/{args.steps} | loss={loss.item():.6f} | batch_PSNR={psnr:5.2f} dB | batch_MAE={mae:5.2f} | {time.perf_counter()-t0:5.1f}s", flush=True)

    del opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if args.refine_passes > 0:
        t_ref = time.perf_counter()
        # Refine Mip 0 + independent Mip 1 surfaces (d==1 only; d>1 shared base mips stay protected!)
        # Followed by a quick 600-step balanced center+bilinear polish on independent Mip 1 blocks
        # so Mip 1 gets high accuracy WITHOUT creating midpoint ripple!
        discrete_bc1_refine_endpoints_and_selectors(
            field, decoder, images, masks, coarse_lin_0, split_mip,
            max_mip=min(max_train_mip, 1), passes=args.refine_passes,
            spike_weight=args.spike_weight, spike_thresh=args.spike_thresh,
            bilerp_weight=args.bilerp_refine,
        )
        print(f"Discrete BC1 endpoint+selector refinement ({args.refine_passes} passes on Mips 0..{min(max_train_mip, 1)}, bilerp_w={args.bilerp_refine}) done in {time.perf_counter()-t_ref:.1f}s")

        if args.mode == "laplacian_srgb" and args.m0_polish_steps > 0:
            t_p0 = time.perf_counter()
            decoder.requires_grad_(False)
            pol0_opt = torch.optim.Adam([field.params], lr=0.0012, betas=(0.9, 0.99), fused=(dev.type == "cuda"))
            v0_idx, u0_idx = masks[0].nonzero(as_tuple=True)
            img0 = images[0]
            gp0 = torch.Generator(device=dev).manual_seed(args.seed + 999)
            thr0 = args.spike_thresh / 255.0
            for pstep in range(args.m0_polish_steps):
                pol0_opt.zero_grad(set_to_none=True)
                sel = torch.randint(len(u0_idx), (16384,), generator=gp0, device=dev)
                u0p = u0_idx[sel].float() + 0.5
                v0p = v0_idx[sel].float() + 0.5
                du = (torch.rand((16384,), generator=gp0, device=dev) - 0.5) if (pstep % 2 == 1) else torch.zeros(16384, device=dev)
                dv = (torch.rand((16384,), generator=gp0, device=dev) - 0.5) if (pstep % 2 == 1) else torch.zeros(16384, device=dev)
                up = u0p + du
                vp = v0p + dv
                if pstep % 2 == 1:
                    x0 = (up - 0.5).floor().long(); y0 = (vp - 0.5).floor().long()
                    fx = (up - 0.5 - x0.float())[:, None, None]; fy = (vp - 0.5 - y0.float())[:, None, None]
                    def _t0(di: int, dj: int) -> torch.Tensor:
                        return srgb_to_linear_t(img0[(y0 + dj) & (size - 1), (x0 + di) & (size - 1)].float() / 255.0)
                    tgt0 = linear_to_srgb_t(torch.lerp(torch.lerp(_t0(0, 0), _t0(1, 0), fx), torch.lerp(_t0(0, 1), _t0(1, 1), fx), fy))
                else:
                    tgt0 = img0[v0_idx[sel], u0_idx[sel]].float() / 255.0
                xy0p = torch.stack([(up % size) / size, (vp % size) / size], 1)
                lod0 = torch.zeros((16384,), dtype=torch.int32, device=dev)
                z0p = field.gather(xy0p, lod0, quant=True)
                raw0 = decoder.forward_all_variants(z0p, quant_w=True)
                base0_srgb = linear_to_srgb_t(_bilerp_2d(coarse_lin_0, xy0p))
                pred0 = (base0_srgb + raw0.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
                e0 = pred0 - tgt0
                l0_loss = (e0.square() + 0.02 * torch.sqrt(e0.square() + 1e-5)).mean()
                if args.spike_weight > 0.0:
                    l0_loss = l0_loss + args.spike_weight * F.relu(e0.abs() - thr0).square().mean()
                if pstep % 2 == 1 and args.reproj_weight > 0.0:
                    up2 = up + (torch.rand((16384,), generator=gp0, device=dev) - 0.5)
                    vp2 = vp + (torch.rand((16384,), generator=gp0, device=dev) - 0.5)
                    x2 = (up2 - 0.5).floor().long(); y2 = (vp2 - 0.5).floor().long()
                    fx2 = (up2 - 0.5 - x2.float())[:, None, None]; fy2 = (vp2 - 0.5 - y2.float())[:, None, None]
                    def _t0b(di: int, dj: int) -> torch.Tensor:
                        return srgb_to_linear_t(img0[(y2 + dj) & (size - 1), (x2 + di) & (size - 1)].float() / 255.0)
                    tgt0b = linear_to_srgb_t(torch.lerp(torch.lerp(_t0b(0, 0), _t0b(1, 0), fx2), torch.lerp(_t0b(0, 1), _t0b(1, 1), fx2), fy2))
                    xy0b = torch.stack([(up2 % size) / size, (vp2 % size) / size], 1)
                    z0b = field.gather(xy0b, lod0, quant=True)
                    raw0b = decoder.forward_all_variants(z0b, quant_w=True)
                    pred0b = (linear_to_srgb_t(_bilerp_2d(coarse_lin_0, xy0b)) + raw0b.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
                    rd0 = e0 - (pred0b - tgt0b)
                    l0_loss = l0_loss + args.reproj_weight * rd0.square().mean()
                l0_loss.backward()
                pol0_opt.step()
                with torch.no_grad():
                    field.params.clamp_(0.0, 1.0)
            decoder.requires_grad_(True)
            print(f"Mip-0 balanced center+bilinear+reproj polish ({args.m0_polish_steps} steps) done in {time.perf_counter()-t_p0:.1f}s")

        if args.mode == "laplacian_srgb" and max_train_mip >= 1:
            t_pol = time.perf_counter()
            decoder.requires_grad_(False)
            fixed = torch.ones((len(field.params),), device=dev, dtype=torch.bool)
            for si, d in enumerate(downscales):
                if d == 1 and len(field.offsets[si]) > 1:
                    off = field.offsets[si][1]
                    side = (field.size_lists[si][1] + 3) // 4
                    fixed[off : off + side * side] = False
            if (~fixed).any():
                pol_opt = torch.optim.Adam([field.params], lr=0.002, betas=(0.9, 0.99), fused=(dev.type == "cuda"))
                v1_idx, u1_idx = masks[1].nonzero(as_tuple=True)
                n1 = size >> 1
                img1 = images[1]
                gpol = torch.Generator(device=dev).manual_seed(args.seed + 777)
                for pstep in range(600):
                    pol_opt.zero_grad(set_to_none=True)
                    sel = torch.randint(len(u1_idx), (16384,), generator=gpol, device=dev)
                    u1 = u1_idx[sel].float() + 0.5
                    v1 = v1_idx[sel].float() + 0.5
                    # 50% exact centers + 50% random subpixel bilinear points (prevents center/midpoint ripple!)
                    if pstep % 2 == 1:
                        du = torch.rand((16384,), generator=gpol, device=dev) - 0.5
                        dv = torch.rand((16384,), generator=gpol, device=dev) - 0.5
                        u1 = u1 + du; v1 = v1 + dv
                        x0 = (u1 - 0.5).floor().long(); y0 = (v1 - 0.5).floor().long()
                        fx = (u1 - 0.5 - x0.float())[:, None, None]; fy = (v1 - 0.5 - y0.float())[:, None, None]
                        def _t1(di: int, dj: int) -> torch.Tensor:
                            return srgb_to_linear_t(img1[(y0 + dj) & (n1 - 1), (x0 + di) & (n1 - 1)].float() / 255.0)
                        tgt1 = linear_to_srgb_t(torch.lerp(torch.lerp(_t1(0, 0), _t1(1, 0), fx), torch.lerp(_t1(0, 1), _t1(1, 1), fx), fy))
                    else:
                        tgt1 = img1[v1_idx[sel], u1_idx[sel]].float() / 255.0
                    xy1 = torch.stack([(u1 % n1) / n1, (v1 % n1) / n1], 1)
                    lod1 = torch.ones((16384,), dtype=torch.int32, device=dev)
                    z1 = field.gather(xy1, lod1, quant=True)
                    raw1 = decoder.forward_all_variants(z1, quant_w=True)
                    base1_srgb = linear_to_srgb_t(_bilerp_2d(coarse_lin_0, xy1))
                    pred1 = (base1_srgb + raw1.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
                    e1 = pred1 - tgt1
                    l1_loss = (e1.square() + 0.02 * torch.sqrt(e1.square() + 1e-5)).mean()
                    l1_loss.backward()
                    field.params.grad[fixed] = 0.0
                    pol_opt.step()
                    with torch.no_grad():
                        field.params.clamp_(0.0, 1.0)
                print(f"Mip-1 balanced center+bilinear polish (Lat0[1], Lat1[1] only, Mip 0 locked) done in {time.perf_counter()-t_pol:.1f}s")
            decoder.requires_grad_(True)

    # When split_mip == 1 (e.g., 1024px native coarse on 2048px base), Lat0..Lat3 are ONLY
    # ever sampled at Mip 0, so dropping unused Mips 1..11 saves 25% of latent VRAM for free!
    import hashlib
    single_mip_lat = (args.mode == "laplacian_srgb" and split_mip == 1)
    lat_meta = field.export_dds(out_dir, single_mip=single_mip_lat)
    for lm in lat_meta:
        fname = lm.get("file") or lm["name"]
        if not lm.get("sha256"):
            lm["sha256"] = hashlib.sha256((out_dir / fname).read_bytes()[128:]).hexdigest()

    coarse_meta = []
    cdir = out_dir / "CoarseArray"
    if cdir.exists():
        for stale in cdir.glob("*.dds"):
            stale.unlink()
    if coarse_size > 0:
        cdir.mkdir(exist_ok=True)
        for v_i, name in enumerate(src["names"]):
            raw_v = src["bc1_bytes"][v_i]
            skip_bytes = sum(bc1_mip_bytes(size >> lv) for lv in range(split_mip))
            coarse_raw = raw_v[skip_bytes:]
            assert len(coarse_raw) == bc1_chain_bytes(coarse_size)
            cpath = cdir / f"v{v_i:02d}_{name}.dds"
            cpath.write_bytes(make_dds_bc1(coarse_raw, coarse_size))
            coarse_meta.append({
                "variant": v_i, "name": name, "file": cpath.name, "size": coarse_size,
                "bytes": len(coarse_raw), "sha256": hashlib.sha256(coarse_raw).hexdigest(),
            })

    fb_lv = int(round(math.log2(size // 256)))
    fb_skip = sum(bc1_mip_bytes(size >> lv) for lv in range(fb_lv))
    fb_raw = src["bc1_bytes"][0][fb_skip:]
    (out_dir / "Fallback_256.dds").write_bytes(make_dds_bc1(fb_raw, 256))
    fb_sha = hashlib.sha256(fb_raw).hexdigest()

    ckpt = {
        "n_var": n_var,
        "names": src["names"],
        "width": args.width,
        "mode": args.mode,
        "activation": args.activation,
        "curve": decoder.curve,
        "preset": args.preset,
        "downscales": downscales,
        "base_size": size,
        "coarse_size": coarse_size,
        "split_mip": split_mip,
        "flip_y": flip_y,
        "input_row_order": input_row_order,
        "row_order": row_order,
        "state_dict": {k: v.detach().cpu() for k, v in decoder.state_dict().items()},
    }
    torch.save(ckpt, out_dir / "decoder.pt")
    hlsl_meta = export_hlsl_cginc(decoder, out_dir / "VRC_HybridNTC_Decoder.cginc", size, coarse_size, args.preset)
    export_unity_shader(out_dir / "VRC_HybridNTC_Wardrobe.shader", "VRC_HybridNTC_Decoder.cginc", coarse_size, n_var=n_var)

    lat_bytes = sum(m["bytes"] for m in lat_meta)
    coarse_bytes = sum(m["bytes"] for m in coarse_meta)
    fb_bytes = len(fb_raw)
    manifest = {
        "input_dir": str(input_dir),
        "mask": str(args.mask) if args.mask else None,
        "full_uv": bool(args.full_uv),
        "flip_y": flip_y,
        "input_row_order": input_row_order,
        "row_order": row_order,
        "fallback_sha256": fb_sha,
        "names": src["names"],
        "base_size": size,
        "preset": args.preset,
        "downscales": downscales,
        "mode": args.mode,
        "activation": args.activation,
        "width": args.width,
        "curve": decoder.curve,
        "coarse_size": coarse_size,
        "split_mip": split_mip,
        "steps": args.steps,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "vram_bytes": {
            "latents": lat_bytes,
            "coarse_array": coarse_bytes,
            "fallback": fb_bytes,
            "total": lat_bytes + coarse_bytes + fb_bytes,
            "total_mib": round((lat_bytes + coarse_bytes + fb_bytes) / 1048576.0, 4),
            "baseline_2k_bc1_mib": round(n_var * bc1_chain_bytes(size) / 1048576.0, 4),
            "baseline_2k_bc7_mib": round(n_var * bc7_chain_bytes(size) / 1048576.0, 4),
            "baseline_1k_bc1_mib": round(n_var * bc1_chain_bytes(size // 2) / 1048576.0, 4),
        },
        "latents": lat_meta,
        "coarse_slices": coarse_meta,
        "hlsl": hlsl_meta,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported bundle to {out_dir} | Total VRChat VRAM: {manifest['vram_bytes']['total_mib']:.3f} MiB "
          f"(vs {manifest['vram_bytes']['baseline_2k_bc1_mib']:.2f} MiB 2K BC1 / {manifest['vram_bytes']['baseline_2k_bc7_mib']:.2f} MiB 2K BC7)")


# ---------------------------------------------------------------------------
# Subcommand 3: VERIFY
# ---------------------------------------------------------------------------

def _load_real_latents(out_dir: Path, downscales: list[int], device: torch.device) -> list[list[torch.Tensor]]:
    chains = []
    for i, d in enumerate(downscales):
        sz, raw_levels = unpack_dds_bc1(out_dir / f"Lat{i}.dds")
        phys = []
        for lv, raw in enumerate(raw_levels):
            s = max(1, sz >> lv)
            arr = decode_bc1_level_rgb_u8(raw, s)
            phys.append(torch.from_numpy(arr).to(device).float() / 255.0)
        shift = d.bit_length() - 1
        chains.append([phys[0]] * shift + phys)
    return chains


def _load_real_coarse(out_dir: Path, names: list[str], coarse_size: int, device: torch.device) -> list[torch.Tensor] | None:
    if coarse_size <= 0:
        return None
    n_mips = coarse_size.bit_length()
    per_lv: list[list[torch.Tensor]] = [[] for _ in range(n_mips)]
    for vi, name in enumerate(names):
        sz, raw_levels = unpack_dds_bc1(out_dir / "CoarseArray" / f"v{vi:02d}_{name}.dds")
        assert sz == coarse_size
        for lv, raw in enumerate(raw_levels):
            s = max(1, sz >> lv)
            arr = decode_bc1_level_rgb_u8(raw, s)
            per_lv[lv].append(srgb_to_linear_t(torch.from_numpy(arr).to(device).float() / 255.0))
    return [torch.stack(vlist, dim=2) for vlist in per_lv]


@torch.no_grad()
def sample_hybrid_gpu_emulated(
    xy: torch.Tensor,
    lod_val: float,
    lat_chains: list[list[torch.Tensor]],
    decoder: ConditionedHybridDecoder,
    coarse_lin: list[torch.Tensor] | None,
    split_mip: int,
) -> torch.Tensor:
    max_lv = max(len(lat_chains[0]) - 1, (split_mip + len(coarse_lin) - 1) if coarse_lin is not None else 0)
    lod_c = max(0.0, min(float(lod_val), float(max_lv)))

    def eval_coarse(lod_f: float) -> torch.Tensor:
        assert coarse_lin is not None
        clod = max(0.0, min(lod_f - split_mip, float(len(coarse_lin) - 1)))
        l0 = int(math.floor(clod))
        l1 = min(l0 + 1, len(coarse_lin) - 1)
        fr = clod - l0
        c0 = _bilerp_2d(coarse_lin[l0], xy)
        if fr <= 1e-6 or l0 == l1:
            return c0
        return torch.lerp(c0, _bilerp_2d(coarse_lin[l1], xy), fr)

    if coarse_lin is not None and lod_c >= split_mip:
        return linear_to_srgb_t(eval_coarse(lod_c))

    if decoder.mode == "laplacian_srgb":
        max_lat_lv = min(max(0, split_mip - 1), len(lat_chains[0]) - 1)
        lat_lod = min(lod_c, float(max_lat_lv))
        l0 = int(math.floor(lat_lod))
        l1 = min(l0 + 1, max_lat_lv)
        fr = lat_lod - l0
        z0 = torch.cat([_bilerp_2d(s[l0], xy) for s in lat_chains], dim=-1)
        if fr > 1e-6 and l0 != l1:
            z1 = torch.cat([_bilerp_2d(s[l1], xy) for s in lat_chains], dim=-1)
            z = torch.lerp(z0, z1, fr)
        else:
            z = z0
        raw = decoder.forward_all_variants(z, quant_w=True)
        base_lin = eval_coarse(lod_c)
        base_srgb = linear_to_srgb_t(base_lin)
        ntc_srgb = (base_srgb + raw.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
        if lod_c > (split_mip - 1.0):
            fade = max(0.0, min(1.0, split_mip - lod_c))
            return linear_to_srgb_t(torch.lerp(base_lin, srgb_to_linear_t(ntc_srgb), fade))
        return ntc_srgb

    l0 = int(math.floor(lod_c))
    l1 = min(l0 + 1, max_lv)
    fr = lod_c - l0
    z0 = torch.cat([_bilerp_2d(s[l0], xy) for s in lat_chains], dim=-1)
    if fr > 1e-6 and l0 != l1:
        z1 = torch.cat([_bilerp_2d(s[l1], xy) for s in lat_chains], dim=-1)
        z = torch.lerp(z0, z1, fr)
    else:
        z = z0
    raw = decoder.forward_all_variants(z, quant_w=True)

    ntc_lin = decoder.reconstruct_linear(raw)
    if coarse_lin is not None and lod_c > (split_mip - 1.0):
        t = max(0.0, min(1.0, lod_c - (split_mip - 1.0)))
        return linear_to_srgb_t(torch.lerp(ntc_lin, eval_coarse(lod_c), t))
    return linear_to_srgb_t(ntc_lin)


@torch.no_grad()
def sample_reference_trilinear(xy: torch.Tensor, lod_val: float, ref_lin_mips: list[torch.Tensor]) -> torch.Tensor:
    max_lv = len(ref_lin_mips) - 1
    lod_c = max(0.0, min(float(lod_val), float(max_lv)))
    l0 = int(math.floor(lod_c))
    l1 = min(l0 + 1, max_lv)
    fr = lod_c - l0
    c0 = _bilerp_2d(ref_lin_mips[l0], xy)
    if fr <= 1e-6 or l0 == l1:
        return linear_to_srgb_t(c0)
    return linear_to_srgb_t(torch.lerp(c0, _bilerp_2d(ref_lin_mips[l1], xy), fr))


@torch.no_grad()
def run_motion_trajectory(
    name: str,
    r_start: float,
    r_end: float,
    frame_res: int,
    base_size: int,
    uv_mask: torch.Tensor,
    ref_lin_mips: list[torch.Tensor],
    eval_fn,
    device: torch.device,
    n_frames: int = 21,
) -> dict[str, Any]:
    pan_total = 0.016
    yy, xx = torch.meshgrid(torch.arange(frame_res, device=device), torch.arange(frame_res, device=device), indexing="ij")
    x_norm = (xx.float() + 0.5 - frame_res * 0.5) / (frame_res * 0.5)
    y_norm = (yy.float() + 0.5 - frame_res * 0.5) / (frame_res * 0.5)

    all_err, all_reproj = [], []
    prev_err = prev_valid = prev_r = prev_cx = None
    n_var = ref_lin_mips[0].shape[2]
    per_var_reproj: list[list[torch.Tensor]] = [[] for _ in range(n_var)]
    lods = []

    for k in range(n_frames):
        t = k / max(n_frames - 1, 1)
        r = r_start * ((r_end / r_start) ** t)
        cx = pan_total * (t - 0.5)
        wx = cx + x_norm * r
        wy = y_norm * r
        u = wx + 0.5
        v = wy + 0.5
        in_bounds = (u >= 0.02) & (u <= 0.98) & (v >= 0.02) & (v <= 0.98)
        ui = (u.clamp(0, 0.9999) * base_size).long()
        vi = (v.clamp(0, 0.9999) * base_size).long()
        active = in_bounds & uv_mask[vi, ui]
        safe = active.clone()
        for shift_v in (-1, 1):
            safe &= torch.roll(active, shift_v, dims=0)
            safe &= torch.roll(active, shift_v, dims=1)

        du_dx = (2.0 * r) / frame_res
        lod = max(0.0, math.log2(du_dx * base_size))
        lods.append(lod)

        xy = torch.stack([u.reshape(-1), v.reshape(-1)], 1).clamp(0.0, 1.0)
        cand = eval_fn(xy, lod).reshape(frame_res, frame_res, n_var, 3) * 255.0
        ref = sample_reference_trilinear(xy, lod, ref_lin_mips).reshape(frame_res, frame_res, n_var, 3) * 255.0
        err = cand - ref
        all_err.append(err[safe].abs())

        if prev_err is not None:
            px = ((wx - prev_cx) / prev_r) * (frame_res * 0.5) + frame_res * 0.5 - 0.5
            py = (wy / prev_r) * (frame_res * 0.5) + frame_res * 0.5 - 0.5
            u0 = px.floor().long()
            v0 = py.floor().long()
            ok = safe & (u0 >= 0) & (v0 >= 0) & (u0 < frame_res - 1) & (v0 < frame_res - 1)
            u0c = u0.clamp(0, frame_res - 2)
            v0c = v0.clamp(0, frame_res - 2)
            ok &= prev_valid[v0c, u0c] & prev_valid[v0c, u0c + 1] & prev_valid[v0c + 1, u0c] & prev_valid[v0c + 1, u0c + 1]
            fx = (px - u0.float())[..., None, None]
            fy = (py - v0.float())[..., None, None]
            former = torch.lerp(
                torch.lerp(prev_err[v0c, u0c], prev_err[v0c, u0c + 1], fx),
                torch.lerp(prev_err[v0c + 1, u0c], prev_err[v0c + 1, u0c + 1], fx),
                fy,
            )
            delta = (err - former)[ok]
            all_reproj.append(delta)
            for vi_i in range(n_var):
                per_var_reproj[vi_i].append(delta[:, vi_i])

        prev_err, prev_valid, prev_r, prev_cx = err, safe, r, cx

    far_cat = torch.cat(all_err, dim=0)
    rep_cat = torch.cat(all_reproj, dim=0)
    return {
        "trajectory": name,
        "lod_range": [round(min(lods), 2), round(max(lods), 2)],
        "mean_mae": round(float(far_cat.mean().item()), 5),
        "reproj_mae": round(float(rep_cat.abs().mean().item()), 5),
        "reproj_rmse": round(float(rep_cat.square().mean().sqrt().item()), 5),
        "reproj_above10_pct": round(float((rep_cat.abs().amax(dim=-1) > 10.0).float().mean().item() * 100.0), 5),
        "per_variant_reproj_mae": [round(float(torch.cat(x, dim=0).abs().mean().item()), 4) for x in per_var_reproj],
    }


def verify_cpp_hlsl_parity(out_dir: Path, decoder: ConditionedHybridDecoder) -> dict[str, Any]:
    cginc_text = (out_dir / "VRC_HybridNTC_Decoder.cginc").read_text()
    cpp_cginc = cginc_text.replace("acc.xyz", "acc.xyz()")
    harness = r"""
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdint>
using uint = uint32_t;
struct float3 { float x, y, z; float3(float a=0,float b=0,float c=0):x(a),y(b),z(c){} };
struct float4 {
    float x, y, z, w;
    float4(float a=0,float b=0,float c=0,float d=0):x(a),y(b),z(c),w(d){}
    float3 xyz() const { return {x, y, z}; }
    float4 operator-() const { return {-x, -y, -z, -w}; }
    float4 operator+(const float4& o) const { return {x+o.x, y+o.y, z+o.z, w+o.w}; }
    float4 operator/(const float4& o) const { return {x/o.x, y/o.y, z/o.z, w/o.w}; }
};
inline float4 operator+(float s, const float4& v) { return {s+v.x, s+v.y, s+v.z, s+v.w}; }
inline float3 operator-(const float3& a, float s) { return {a.x-s, a.y-s, a.z-s}; }
inline float3 operator+(const float3& a, float s) { return {a.x+s, a.y+s, a.z+s}; }
inline float3 operator/(const float3& a, float s) { return {a.x/s, a.y/s, a.z/s}; }
inline float3 operator*(const float3& a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline float4 exp(const float4& v) { return {std::exp(v.x), std::exp(v.y), std::exp(v.z), std::exp(v.w)}; }
inline float4 max(const float4& v, float s) { return {std::max(v.x,s), std::max(v.y,s), std::max(v.z,s), std::max(v.w,s)}; }
inline float3 max(const float3& v, float s) { return {std::max(v.x,s), std::max(v.y,s), std::max(v.z,s)}; }
inline float4 mad(const float4& a, float b, const float4& c) { return {a.x*b+c.x, a.y*b+c.y, a.z*b+c.z, a.w*b+c.w}; }
inline float3 mad(const float3& a, float b, float c) { return {a.x*b+c, a.y*b+c, a.z*b+c}; }
inline float saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }
inline float3 saturate(const float3& v) { return {saturate(v.x), saturate(v.y), saturate(v.z)}; }
inline float3 clamp(const float3& v, float lo, float hi) { return {std::clamp(v.x,lo,hi), std::clamp(v.y,lo,hi), std::clamp(v.z,lo,hi)}; }
inline float3 sqrt(const float3& v) { return {std::sqrt(v.x), std::sqrt(v.y), std::sqrt(v.z)}; }
inline float3 pow(const float3& v, float p) { return {std::pow(v.x,p), std::pow(v.y,p), std::pow(v.z,p)}; }
inline float3 step(float e, const float3& x) { return {x.x>=e?1.f:0.f, x.y>=e?1.f:0.f, x.z>=e?1.f:0.f}; }
inline float3 lerp(const float3& a, const float3& b, const float3& t) {
    return {a.x+(b.x-a.x)*t.x, a.y+(b.y-a.y)*t.y, a.z+(b.z-a.z)*t.z};
}
#include "test_decoder.cginc"
int main() {
    float4 z0(0.12f, 0.34f, 0.56f, 0.78f);
    float4 z1(0.91f, 0.23f, 0.45f, 0.67f);
    float4 z2(0.82f, 0.19f, 0.63f, 0.41f);
    for (uint v = 0; v < VRC_HNTC_VARIANTS; ++v) {
        float3 o = vrcHntcDecode(z0, z1, z2, v);
        std::printf("%.8f %.8f %.8f\n", o.x, o.y, o.z);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        td_path = Path(tmp)
        (td_path / "test_decoder.cginc").write_text(cpp_cginc)
        (td_path / "main.cpp").write_text(harness)
        bin_path = td_path / "test_bin"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", str(td_path / "main.cpp"), "-o", str(bin_path)], check=True)
        out_txt = subprocess.check_output([str(bin_path)], text=True).strip().splitlines()
    cpp_vals = np.array([[float(x) for x in line.split()] for line in out_txt], dtype=np.float32)

    with torch.no_grad():
        dev = next(decoder.parameters()).device
        z_t = torch.tensor([[0.12, 0.34, 0.56, 0.78, 0.91, 0.23, 0.45, 0.67, 0.82, 0.19, 0.63, 0.41]], device=dev)
        raw = decoder.forward_all_variants(z_t, quant_w=True)
        if decoder.mode == "laplacian_srgb":
            py_out = raw.clamp(-1.0, 1.0)[0].cpu().numpy()
        elif decoder.mode in ("linear_skip", "srgb_skip"):
            py_out = raw.clamp(0.0, 1.0)[0].cpu().numpy()
        else:
            py_out = decoder.reconstruct_srgb(raw)[0].cpu().numpy()
    max_diff = float(np.abs(cpp_vals - py_out).max())
    return {"passed": max_diff < 1e-5, "max_abs_diff": max_diff}


def _verify_multibank_bundle(out_dir: Path) -> None:
    import hashlib

    mb = json.loads((out_dir / "multibank_manifest.json").read_text())

    def _sha_dds_body(p: Path) -> tuple[int, str]:
        raw = p.read_bytes()
        assert raw[:4] == b"DDS ", f"Invalid DDS header in {p}"
        body = raw[128:]
        return len(body), hashlib.sha256(body).hexdigest()

    lat_checked = 0
    for arr in mb["latent_arrays"]:
        for sl in arr["slices"]:
            nbytes, digest = _sha_dds_body(out_dir / sl["file"])
            assert nbytes == sl["bytes"], f"Latent size mismatch in {sl['file']}"
            assert digest == sl["sha256"], f"Latent SHA-256 mismatch in {sl['file']}"
            lat_checked += 1

    coarse_checked = 0
    for sl in mb.get("coarse_slices", []):
        nbytes, digest = _sha_dds_body(out_dir / sl["file"])
        assert nbytes == sl["bytes"], f"Coarse size mismatch in {sl['file']}"
        assert digest == sl["sha256"], f"Coarse SHA-256 mismatch in {sl['file']}"
        coarse_checked += 1

    fb = mb["fallback"]
    fb_bytes, fb_sha = _sha_dds_body(out_dir / fb["file"])
    assert fb_bytes == fb["bytes"] and fb_sha == fb["sha256"], "Fallback_256.dds SHA-256 mismatch"

    lut_arr: np.ndarray | None = None
    lut_checked = False
    if mb.get("weight_mode") == "lut" and mb.get("weight_lut"):
        wl = mb["weight_lut"]
        raw = (out_dir / wl["file"]).read_bytes()
        assert len(raw) == wl["bytes"], f"WeightLUT byte size mismatch: {len(raw)} vs {wl['bytes']}"
        assert hashlib.sha256(raw).hexdigest() == wl["sha256"], "WeightLUT SHA-256 mismatch"
        lut_arr = np.frombuffer(raw, dtype=np.float16).reshape(wl["height"], wl["width"], 4).astype(np.float32)
        lut_checked = True

    # Re-run C++ HLSL parity against source decoders when source_banks are available
    parity: dict[str, Any] = {"checked": False}
    src_banks = [(out_dir / p).resolve() if not Path(p).is_absolute() else Path(p) for p in mb.get("source_banks", [])]
    if src_banks and all((b / "decoder.pt").exists() for b in src_banks):
        decs: list[ConditionedHybridDecoder] = []
        for b in src_banks:
            c = torch.load(b / "decoder.pt", map_location="cpu", weights_only=True)
            d = ConditionedHybridDecoder(
                n_var=c["n_var"],
                width=c["width"],
                mode=c["mode"],
                activation=c.get("activation", "relu"),
                curve=c.get("curve", 3.0),
            )
            d.load_state_dict(c["state_dict"])
            d.eval()
            decs.append(d)
        parity = verify_cpp_multibank_parity(out_dir, decs, mb["weight_mode"], lut_arr)
        assert parity["passed"], f"Multi-bank C++ parity FAILED: {parity}"
    else:
        parity = {"checked": False, "note": "source_banks absent; verified manifest + DDS/LUT SHA-256 only"}

    report = {
        "bundle": str(out_dir),
        "schema": mb.get("schema"),
        "n_banks": mb["n_banks"],
        "total_variants": mb["total_variants"],
        "weight_mode": mb["weight_mode"],
        "flip_y": mb.get("flip_y", False),
        "row_order": mb.get("row_order", "top_down"),
        "dds_verified": {"latents": lat_checked, "coarse": coarse_checked, "fallback": True, "weight_lut": lut_checked},
        "vram": mb["vram_bytes"],
        "cpp_parity": parity,
    }
    (out_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\n=== MULTIBANK VERIFICATION: {out_dir.name} ({mb['n_banks']} banks, {mb['total_variants']} variants, "
        f"weight_mode={mb['weight_mode']}, row_order={report['row_order']}) ==="
    )
    print(
        f"VRAM: {mb['vram_bytes']['total_mib']:.3f} MiB (vs {mb['vram_bytes']['baseline_2k_bc1_mib']:.2f} MiB 2K BC1) | "
        f"SHA-256: {lat_checked} latents, {coarse_checked} coarse, fallback=OK"
        f"{', WeightLUT=OK' if lut_checked else ''}"
    )
    if parity.get("passed") is not None:
        print(f"C++ HLSL Parity: {'PASS' if parity['passed'] else 'FAIL'} ({parity['max_abs_diff']:.2e})")
    else:
        print(f"C++ HLSL Parity: skipped ({parity.get('note')})")


def cmd_verify(args: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.bundle_dir)
    if (out_dir / "multibank_manifest.json").exists() and not (out_dir / "bundle_manifest.json").exists():
        _verify_multibank_bundle(out_dir)
        return
    manifest = json.loads((out_dir / "bundle_manifest.json").read_text())
    ckpt = torch.load(out_dir / "decoder.pt", map_location="cpu", weights_only=True)
    flip_y = bool(manifest.get("flip_y", ckpt.get("flip_y", False)))

    src = load_source_pyramid(
        Path(manifest["input_dir"]),
        Path(manifest["mask"]) if manifest["mask"] else None,
        dev,
        full_uv=manifest["full_uv"],
        bc1_reference=True,
        flip_y=flip_y,
    )
    size = src["size"]
    n_var = src["n_var"]
    images = src["images"]
    masks = src["masks"]
    ref_lin_mips = [srgb_to_linear_t(im.float() / 255.0) for im in images]
    ref_1k_mips = ref_lin_mips[1:]  # conventional 1K BC1 control

    decoder = ConditionedHybridDecoder(
        n_var=n_var, width=ckpt["width"], mode=ckpt["mode"],
        activation=ckpt.get("activation", "relu"), curve=ckpt["curve"],
    ).to(dev)
    decoder.load_state_dict(ckpt["state_dict"])
    decoder.eval()

    lat_chains = _load_real_latents(out_dir, ckpt["downscales"], dev)
    coarse_lin = _load_real_coarse(out_dir, ckpt["names"], ckpt["coarse_size"], dev)
    split_mip = ckpt["split_mip"]

    # Compute exact Mip 0 PSNR/MAE for 1K BC1 control + per-variant Mip 0 for candidate
    mip_rows = []
    m0_per_var_psnr = []
    ctrl_1k_m0_psnr = 0.0
    ctrl_1k_m0_mae = 0.0
    with torch.no_grad():
        for lv in range(min(7, len(images) - 1)):
            n = size >> lv
            v, u = masks[lv].nonzero(as_tuple=True)
            if len(u) > 65536:
                idx = torch.linspace(0, len(u) - 1, 65536, device=dev).long()
                u, v = u[idx], v[idx]
            xy0 = torch.stack([(u.float() + 0.5) / n, (v.float() + 0.5) / n], 1)
            xyh = torch.stack([((u.float() + 1.0) % n) / n, ((v.float() + 1.0) % n) / n], 1)

            p0 = sample_hybrid_gpu_emulated(xy0, float(lv), lat_chains, decoder, coarse_lin, split_mip)
            gt0 = images[lv][v, u].float() / 255.0
            e0 = (p0 - gt0).abs() * 255.0
            psnr0 = float(-10.0 * math.log10(max(float((p0 - gt0).square().mean().item()), 1e-12)))

            if lv == 0:
                c1k = sample_reference_trilinear(xy0, 0.0, ref_1k_mips)
                ctrl_1k_m0_psnr = round(float(-10.0 * math.log10(max(float((c1k - gt0).square().mean().item()), 1e-12))), 2)
                ctrl_1k_m0_mae = round(float((c1k - gt0).abs().mean().item() * 255.0), 3)
                for vi in range(n_var):
                    vp = float(-10.0 * math.log10(max(float((p0[:, vi] - gt0[:, vi]).square().mean().item()), 1e-12)))
                    m0_per_var_psnr.append(round(vp, 2))

            ph = sample_hybrid_gpu_emulated(xyh, float(lv), lat_chains, decoder, coarse_lin, split_mip)
            gth = sample_reference_trilinear(xyh, float(lv), ref_lin_mips)
            eh = (ph - gth).abs() * 255.0

            pt = sample_hybrid_gpu_emulated(xyh, float(lv) + 0.5, lat_chains, decoder, coarse_lin, split_mip)
            gtt = sample_reference_trilinear(xyh, float(lv) + 0.5, ref_lin_mips)
            et = (pt - gtt).abs() * 255.0

            mip_rows.append({
                "mip": lv,
                "size": n,
                "center_psnr": round(psnr0, 2),
                "center_mae": round(float(e0.mean().item()), 4),
                "center_v1_mae": round(float(e0[:, 1].mean().item()), 4),
                "bilerp_mae": round(float(eh.mean().item()), 4),
                "bilerp_v1_mae": round(float(eh[:, 1].mean().item()), 4),
                "trilerp_mae": round(float(et.mean().item()), 4),
                "trilerp_v1_mae": round(float(et[:, 1].mean().item()), 4),
            })

    def eval_cand(xy, lod):
        return sample_hybrid_gpu_emulated(xy, lod, lat_chains, decoder, coarse_lin, split_mip)

    def eval_1k(xy, lod):
        return sample_reference_trilinear(xy, max(0.0, lod - 1.0), ref_1k_mips)

    # 3 Moving-Camera Trajectories covering ENTIRE distance spectrum (Close -> Transition -> Far)!
    traj_near = run_motion_trajectory("near_mip0_to_1.5", 0.125, 0.35, 512, size, masks[0], ref_lin_mips, eval_cand, dev)
    traj_near_1k = run_motion_trajectory("near_mip0_to_1.5_1k", 0.125, 0.35, 512, size, masks[0], ref_lin_mips, eval_1k, dev)
    traj_mid = run_motion_trajectory("transition_mip1.85_to_3.85", 0.45, 1.80, 512, size, masks[0], ref_lin_mips, eval_cand, dev)
    traj_far = run_motion_trajectory("far_mip4_to_5", 1.0, 2.0, 256, size, masks[0], ref_lin_mips, eval_cand, dev)

    parity = verify_cpp_hlsl_parity(out_dir, decoder)
    assert parity["passed"], f"Single-bank C++ HLSL parity FAILED: {parity}"

    # Verify DDS structure, byte counts, Fallback_256.dds, and SHA-256 hashes (when present in manifest)
    import hashlib
    fb_size, fb_levels = unpack_dds_bc1(out_dir / "Fallback_256.dds")
    assert fb_size == 256 and len(fb_levels) == 9, f"Unexpected Fallback_256.dds shape: {fb_size}px x {len(fb_levels)} mips"
    if manifest.get("fallback_sha256"):
        got_fb_sha = hashlib.sha256((out_dir / "Fallback_256.dds").read_bytes()[128:]).hexdigest()
        assert got_fb_sha == manifest["fallback_sha256"], "Fallback_256.dds SHA-256 mismatch"
    for lm in manifest.get("latents", []):
        fname = lm.get("file") or lm["name"]
        lpath = out_dir / fname
        unpack_dds_bc1(lpath)
        body = lpath.read_bytes()[128:]
        assert len(body) == lm["bytes"], f"Latent byte mismatch in {fname}"
        if lm.get("sha256"):
            assert hashlib.sha256(body).hexdigest() == lm["sha256"], f"Latent SHA-256 mismatch in {fname}"
    for cm in manifest.get("coarse_slices", []):
        cpath = out_dir / "CoarseArray" / cm["file"]
        unpack_dds_bc1(cpath)
        body = cpath.read_bytes()[128:]
        assert len(body) == cm["bytes"], f"Coarse byte mismatch in {cm['file']}"
        if cm.get("sha256"):
            assert hashlib.sha256(body).hexdigest() == cm["sha256"], f"Coarse SHA-256 mismatch in {cm['file']}"

    report = {
        "bundle": str(out_dir),
        "mode": ckpt["mode"],
        "activation": ckpt.get("activation", "relu"),
        "width": ckpt["width"],
        "preset": ckpt["preset"],
        "coarse_size": ckpt["coarse_size"],
        "vram": manifest["vram_bytes"],
        "hlsl": manifest["hlsl"],
        "cpp_parity": parity,
        "ctrl_1k_mip0": {"psnr": ctrl_1k_m0_psnr, "mae": ctrl_1k_m0_mae},
        "mip0_per_variant_psnr": dict(zip(ckpt["names"], m0_per_var_psnr)),
        "mip_audit": mip_rows,
        "motion_near": traj_near,
        "motion_near_1k_control": traj_near_1k,
        "motion_transition": traj_mid,
        "motion_far": traj_far,
    }
    (out_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== VERIFICATION: {out_dir.name} ({ckpt['mode']}/{ckpt.get('activation','relu')}, w={ckpt['width']}, {ckpt['preset']}, coarse={ckpt['coarse_size']}px) ===")
    print(f"VRAM: {manifest['vram_bytes']['total_mib']:.3f} MiB (vs {manifest['vram_bytes']['baseline_2k_bc1_mib']:.2f} MiB 2K BC1, {manifest['vram_bytes']['baseline_1k_bc1_mib']:.2f} MiB 1K BC1) | "
          f"HLSL Parity: {'PASS' if parity['passed'] else 'FAIL'} ({parity['max_abs_diff']:.2e}) | 1K M0 Ctrl: {ctrl_1k_m0_psnr:.2f} dB (MAE {ctrl_1k_m0_mae:.2f})")
    print("Mip | Size | CtrPSNR | CtrMAE(v1)   | Bilerp(v1)   | Trilerp(v1)")
    for r in mip_rows:
        print(f"  {r['mip']} | {r['size']:4d} | {r['center_psnr']:6.2f}  | "
              f"{r['center_mae']:5.2f} ({r['center_v1_mae']:5.2f}) | "
              f"{r['bilerp_mae']:5.2f} ({r['bilerp_v1_mae']:5.2f}) | "
              f"{r['trilerp_mae']:5.2f} ({r['trilerp_v1_mae']:5.2f})")
    print(f"Near Motion (Mip {traj_near['lod_range'][0]}..{traj_near['lod_range'][1]}): "
          f"MAE={traj_near['mean_mae']:.4f} | ReprojMAE={traj_near['reproj_mae']:.4f} | >10px={traj_near['reproj_above10_pct']:.4f}% "
          f"[1K ctrl: MAE={traj_near_1k['mean_mae']:.4f}, ReprojMAE={traj_near_1k['reproj_mae']:.4f}, >10px={traj_near_1k['reproj_above10_pct']:.4f}%]")
    print(f"Transition  (Mip {traj_mid['lod_range'][0]}..{traj_mid['lod_range'][1]}): "
          f"MAE={traj_mid['mean_mae']:.4f} | ReprojMAE={traj_mid['reproj_mae']:.4f} | >10px={traj_mid['reproj_above10_pct']:.4f}% (v1={traj_mid['per_variant_reproj_mae'][1]:.4f})")
    print(f"Far Motion  (Mip {traj_far['lod_range'][0]}..{traj_far['lod_range'][1]}): "
          f"MAE={traj_far['mean_mae']:.4f} | ReprojMAE={traj_far['reproj_mae']:.4f} | >10px={traj_far['reproj_above10_pct']:.4f}% (v1={traj_far['per_variant_reproj_mae'][1]:.4f})")


# ---------------------------------------------------------------------------
# Multi-Bank Packing (Texture2DArray Latents + ICB or RGBA16F Weight LUT)
# ---------------------------------------------------------------------------

def verify_cpp_multibank_parity(
    out_dir: Path,
    decoders: list[ConditionedHybridDecoder],
    weight_mode: str,
    lut_arr: np.ndarray | None,
) -> dict[str, Any]:
    import re
    cginc_text = (out_dir / "VRC_HybridNTC_MultiBank.cginc").read_text()
    cpp_cginc = cginc_text.replace("acc.xyz", "acc.xyz()")
    n_banks = len(decoders)
    bank_nvars = [d.n_var for d in decoders]
    total_vars = sum(bank_nvars)

    lut_cpp = ""
    if weight_mode == "lut":
        assert lut_arr is not None
        h, w, _ = lut_arr.shape
        # Expose a C++ Texture2D mock matching HLSL _WeightLUT.Load(int3(x, y, 0))
        flat_hex = lut_arr.astype(np.float32).reshape(-1)
        # Write raw float32 binary loaded by C++ harness to keep compile fast
        lut_cpp = f"""
struct int3 {{ int x, y, z; int3(int a=0,int b=0,int c=0):x(a),y(b),z(c){{}} }};
struct MockLut {{
    int w = {w}, h = {h};
    std::vector<float> data;
    void load_bin(const char* p) {{
        FILE* f = std::fopen(p, "rb");
        data.resize((size_t)w * (size_t)h * 4);
        size_t n = std::fread(data.data(), sizeof(float), data.size(), f);
        (void)n;
        std::fclose(f);
    }}
    float4 Load(int3 c) const {{
        size_t idx = ((size_t)c.y * (size_t)w + (size_t)c.x) * 4;
        return float4(data[idx], data[idx+1], data[idx+2], data[idx+3]);
    }}
}};
static MockLut _WeightLUT;
"""
        cpp_cginc = re.sub(r"Texture2D\s+_WeightLUT\s*;", "", cpp_cginc)

    harness = (
        r"""
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdint>
#include <vector>
using uint = uint32_t;
struct float3 { float x, y, z; float3(float a=0,float b=0,float c=0):x(a),y(b),z(c){} };
struct float4 {
    float x, y, z, w;
    float4(float a=0,float b=0,float c=0,float d=0):x(a),y(b),z(c),w(d){}
    float3 xyz() const { return {x, y, z}; }
    float4 operator-() const { return {-x, -y, -z, -w}; }
    float4 operator+(const float4& o) const { return {x+o.x, y+o.y, z+o.z, w+o.w}; }
    float4 operator/(const float4& o) const { return {x/o.x, y/o.y, z/o.z, w/o.w}; }
};
inline float4 operator+(float s, const float4& v) { return {s+v.x, s+v.y, s+v.z, s+v.w}; }
inline float3 operator-(const float3& a, float s) { return {a.x-s, a.y-s, a.z-s}; }
inline float3 operator+(const float3& a, float s) { return {a.x+s, a.y+s, a.z+s}; }
inline float3 operator/(const float3& a, float s) { return {a.x/s, a.y/s, a.z/s}; }
inline float3 operator*(const float3& a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline float4 exp(const float4& v) { return {std::exp(v.x), std::exp(v.y), std::exp(v.z), std::exp(v.w)}; }
inline float4 max(const float4& v, float s) { return {std::max(v.x,s), std::max(v.y,s), std::max(v.z,s), std::max(v.w,s)}; }
inline float3 max(const float3& v, float s) { return {std::max(v.x,s), std::max(v.y,s), std::max(v.z,s)}; }
inline float4 mad(const float4& a, float b, const float4& c) { return {a.x*b+c.x, a.y*b+c.y, a.z*b+c.z, a.w*b+c.w}; }
inline float3 mad(const float3& a, float b, float c) { return {a.x*b+c, a.y*b+c, a.z*b+c}; }
inline float saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }
inline float3 saturate(const float3& v) { return {saturate(v.x), saturate(v.y), saturate(v.z)}; }
inline float3 clamp(const float3& v, float lo, float hi) { return {std::clamp(v.x,lo,hi), std::clamp(v.y,lo,hi), std::clamp(v.z,lo,hi)}; }
inline float3 sqrt(const float3& v) { return {std::sqrt(v.x), std::sqrt(v.y), std::sqrt(v.z)}; }
inline float3 pow(const float3& v, float p) { return {std::pow(v.x,p), std::pow(v.y,p), std::pow(v.z,p)}; }
inline float3 step(float e, const float3& x) { return {x.x>=e?1.f:0.f, x.y>=e?1.f:0.f, x.z>=e?1.f:0.f}; }
inline float3 lerp(const float3& a, const float3& b, const float3& t) {
    return {a.x+(b.x-a.x)*t.x, a.y+(b.y-a.y)*t.y, a.z+(b.z-a.z)*t.z};
}
"""
        + lut_cpp
        + '#include "test_multibank.cginc"\n'
        + "int main() {\n"
        + ('    _WeightLUT.load_bin("lut.f32");\n' if weight_mode == "lut" else "")
        + "    float4 z0(0.12f, 0.34f, 0.56f, 0.78f);\n"
        + "    float4 z1(0.91f, 0.23f, 0.45f, 0.67f);\n"
        + "    float4 z2(0.82f, 0.19f, 0.63f, 0.41f);\n"
        + f"    const uint counts[{n_banks}] = {{"
        + ", ".join(str(c) for c in bank_nvars)
        + "};\n"
        + f"    uint g = 0;\n"
        + f"    for (uint b = 0; b < {n_banks}u; ++b) {{\n"
        + "        for (uint v = 0; v < counts[b]; ++v, ++g) {\n"
        + "            if (vrcHntcGetBank(g) != b) return 2;\n"
        + "            float3 o = vrcHntcMultiDecode(z0, z1, z2, b, g);\n"
        + '            std::printf("%.8f %.8f %.8f\\n", o.x, o.y, o.z);\n'
        + "        }\n"
        + "    }\n"
        + "    return 0;\n"
        + "}\n"
    )

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        if weight_mode == "lut" and lut_arr is not None:
            lut_arr.astype(np.float32).tofile(td / "lut.f32")
        (td / "test_multibank.cginc").write_text(cpp_cginc)
        (td / "main.cpp").write_text(harness)
        bin_p = td / "test_mb"
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", str(td / "main.cpp"), "-o", str(bin_p)], check=True)
        out_txt = subprocess.check_output([str(bin_p)], cwd=td, text=True).strip().splitlines()

    cpp_vals = np.array([[float(x) for x in line.split()] for line in out_txt], dtype=np.float32)
    assert len(cpp_vals) == total_vars

    py_rows = []
    with torch.no_grad():
        z_t = torch.tensor([[0.12, 0.34, 0.56, 0.78, 0.91, 0.23, 0.45, 0.67, 0.82, 0.19, 0.63, 0.41]])
        for dec in decoders:
            raw = dec.forward_all_variants(z_t, quant_w=True)
            if dec.mode == "laplacian_srgb":
                arr = raw.clamp(-1.0, 1.0)[0].cpu().numpy()
            elif dec.mode in ("linear_skip", "srgb_skip"):
                arr = raw.clamp(0.0, 1.0)[0].cpu().numpy()
            else:
                arr = dec.reconstruct_srgb(raw)[0].cpu().numpy()
            py_rows.append(arr)
    py_vals = np.concatenate(py_rows, axis=0)
    max_diff = float(np.abs(cpp_vals - py_vals).max())
    return {"passed": max_diff < 1e-5, "max_abs_diff": max_diff, "tested_variants": total_vars}


def cmd_pack_banks(args: argparse.Namespace) -> None:
    import hashlib
    import shutil

    bank_dirs = [Path(b) for b in args.banks]
    if len(bank_dirs) < 1:
        raise ValueError("Provide at least one bank directory via --banks")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coarse_out = out_dir / "CoarseArray"
    coarse_out.mkdir(parents=True, exist_ok=True)
    for stale in coarse_out.glob("*.dds"):
        stale.unlink()
    lat_out = out_dir / "LatArrays"
    for li in range(4):
        ldir = lat_out / f"Lat{li}"
        ldir.mkdir(parents=True, exist_ok=True)
        for stale in ldir.glob("*.dds"):
            stale.unlink()

    manifests = []
    ckpts = []
    decoders: list[ConditionedHybridDecoder] = []
    for bdir in bank_dirs:
        m = json.loads((bdir / "bundle_manifest.json").read_text())
        c = torch.load(bdir / "decoder.pt", map_location="cpu", weights_only=True)
        dec = ConditionedHybridDecoder(
            n_var=c["n_var"],
            width=c["width"],
            mode=c["mode"],
            activation=c.get("activation", "relu"),
            curve=c.get("curve", 3.0),
        )
        dec.load_state_dict(c["state_dict"])
        dec.eval()
        manifests.append(m)
        ckpts.append(c)
        decoders.append(dec)

    ref = ckpts[0]
    ref_m = manifests[0]
    mode = ref["mode"]
    activation = ref.get("activation", "relu")
    curve = float(ref.get("curve", 0.0))
    has_skip = decoders[0].has_skip
    width = ref["width"]
    preset = ref["preset"]
    base_size = ref["base_size"]
    coarse_size = ref["coarse_size"]
    split_mip = int(round(math.log2(base_size // coarse_size))) if coarse_size > 0 else 99
    row_order = ref_m.get("row_order") or ref.get("row_order") or ("unity_bottom_up" if ref_m.get("flip_y", ref.get("flip_y", False)) else "top_down")
    w_v4 = width // 4

    for bdir, m, c in zip(bank_dirs[1:], manifests[1:], ckpts[1:]):
        for k in ("mode", "width", "preset", "base_size", "coarse_size"):
            if c[k] != ref[k]:
                raise ValueError(f"Bank {bdir} mismatch on {k}: {c[k]} != {ref[k]}")
        if c.get("activation", "relu") != activation:
            raise ValueError(f"Bank {bdir} activation mismatch")
        if abs(float(c.get("curve", 0.0)) - curve) > 1e-6:
            raise ValueError(f"Bank {bdir} curve mismatch: {c.get('curve', 0.0)} != {curve}")
        b_row_order = m.get("row_order") or c.get("row_order") or ("unity_bottom_up" if m.get("flip_y", c.get("flip_y", False)) else "top_down")
        if b_row_order != row_order:
            raise ValueError(f"Bank {bdir} row_order mismatch: {b_row_order} != {row_order}")

    n_banks = len(bank_dirs)
    total_vars = sum(c["n_var"] for c in ckpts)

    # Estimate ICB bytes to drive auto selection
    # Per bank: W0 (12*w_v4) + B1 (w_v4) + W1 (width*w_v4) + B2 (1) + W2 (width)
    # Per var:  B0 (w_v4) [+ SkipB (1) + SkipW (12) if has_skip]
    bank_f4 = 12 * w_v4 + w_v4 + width * w_v4 + 1 + width
    var_f4 = w_v4 + (13 if has_skip else 0)
    est_icb_bytes = (n_banks * bank_f4 + total_vars * var_f4) * 16
    weight_mode = args.weight_mode
    if weight_mode == "auto":
        # Hardware D3D11 RTX 4070 Ti benchmarks show RGBA16F WeightLUT is both 27-54x faster to
        # compile with FXC and ~40% faster at Mip 0 than dynamically-indexed multi-bank ICB!
        weight_mode = "lut" if (n_banks > 1 or est_icb_bytes > 49152) else "icb"

    def dds_info(p: Path) -> dict[str, Any]:
        raw = p.read_bytes()
        assert raw[:4] == b"DDS "
        h = int.from_bytes(raw[12:16], "little")
        w = int.from_bytes(raw[16:20], "little")
        mips = int.from_bytes(raw[28:32], "little")
        body = raw[128:]
        return {"size": w, "mips": mips, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}

    # Copy Latent DDS slices into LatArrays/Lat{0..3}/b{i:02d}_{bank}.dds and CoarseArray slices
    lat_array_specs = [{"name": f"Lat{li}", "slices": []} for li in range(4)]
    coarse_specs = []
    bank_specs = []
    gvar = 0
    for bi, (bdir, c) in enumerate(zip(bank_dirs, ckpts)):
        bname = bdir.name
        for li in range(4):
            src_lat = bdir / f"Lat{li}.dds"
            dst_lat = lat_out / f"Lat{li}" / f"b{bi:02d}_{bname}.dds"
            shutil.copy2(src_lat, dst_lat)
            info = dds_info(dst_lat)
            lat_array_specs[li]["size"] = info["size"]
            lat_array_specs[li]["mips"] = info["mips"]
            lat_array_specs[li]["slices"].append(
                {"bank": bi, "bank_name": bname, "file": str(dst_lat.relative_to(out_dir)), **info}
            )
        v_list = []
        if coarse_size > 0:
            c_files = sorted((bdir / "CoarseArray").glob("*.dds"))
            assert len(c_files) == c["n_var"]
            for vi, (vname, csrc) in enumerate(zip(c["names"], c_files)):
                cdst = coarse_out / f"g{gvar:03d}_b{bi:02d}_{vname}.dds"
                shutil.copy2(csrc, cdst)
                cinfo = dds_info(cdst)
                coarse_specs.append(
                    {
                        "global_variant": gvar,
                        "bank": bi,
                        "local_variant": vi,
                        "name": vname,
                        "file": str(cdst.relative_to(out_dir)),
                        **cinfo,
                    }
                )
                v_list.append({"global_variant": gvar, "local_variant": vi, "name": vname})
                gvar += 1
        else:
            for vi, vname in enumerate(c["names"]):
                v_list.append({"global_variant": gvar, "local_variant": vi, "name": vname})
                gvar += 1
        bank_specs.append({"bank": bi, "name": bname, "n_variants": c["n_var"], "variants": v_list})

    # Copy Fallback_256.dds from bank 0
    shutil.copy2(bank_dirs[0] / "Fallback_256.dds", out_dir / "Fallback_256.dds")
    fb_info = dds_info(out_dir / "Fallback_256.dds")

    # Collect FP16-rounded weight tensors across all banks
    all_b0 = [[] for _ in range(w_v4)]
    all_w0, all_b1, all_w1, all_b2, all_w2, all_sb, all_sw = [], [], [], [], [], [], []
    bank_w_mats = []
    var_w_mats = []

    for dec in decoders:
        w0 = dec.w0.detach().cpu().half().float().numpy()
        b0 = dec.b0_var.detach().cpu().half().float().numpy()
        w1 = dec.w1.detach().cpu().half().float().numpy()
        b1 = dec.b1.detach().cpu().half().float().numpy()
        w2 = dec.w2.detach().cpu().half().float().numpy()
        b2 = dec.b2.detach().cpu().half().float().numpy()
        ws = dec.w_skip.detach().cpu().half().float().numpy()
        bs = dec.b_skip.detach().cpu().half().float().numpy()

        bw0 = [w0[k * 4 : (k + 1) * 4, i].tolist() for i in range(12) for k in range(w_v4)]
        bb1 = [b1[k * 4 : (k + 1) * 4].tolist() for k in range(w_v4)]
        bw1 = [w1[k * 4 : (k + 1) * 4, i].tolist() for i in range(width) for k in range(w_v4)]
        bb2 = [b2.tolist() + [0.0]]
        bw2 = [w2[:, i].tolist() + [0.0] for i in range(width)]
        bank_w_mats.append((bw0, bb1, bw1, bb2, bw2))

        all_w0.extend(bw0)
        all_b1.extend(bb1)
        all_w1.extend(bw1)
        all_b2.extend(bb2)
        all_w2.extend(bw2)

        for v in range(dec.n_var):
            vb0 = [b0[v, k * 4 : (k + 1) * 4].tolist() for k in range(w_v4)]
            vsb = [bs[v].tolist() + [0.0]]
            vsw = [ws[v, :, i].tolist() + [0.0] for i in range(12)]
            var_w_mats.append((vb0, vsb, vsw))
            for k in range(w_v4):
                all_b0[k].append(vb0[k])
            all_sb.extend(vsb)
            all_sw.extend(vsw)

    var_to_bank: list[int] = []
    for bi, dec in enumerate(decoders):
        var_to_bank.extend([bi] * dec.n_var)

    # Emit VRC_HybridNTC_MultiBank.cginc
    lines = [
        "// ===========================================================================",
        "// Auto-generated by vrc_hybrid_ntc.py pack-banks — DX11 SM 5.0 Multi-Bank NTC",
        f"// Banks: {n_banks} | Total Variants: {total_vars} | Width: {width} ({activation.upper()})",
        f"// Mode: {mode} | Preset: {preset} | Base: {base_size}px | Coarse: {coarse_size}px (Mip {split_mip})",
        f"// Weight storage: {weight_mode.upper()} (FP16 precision) | Row order: {row_order}",
        "// ===========================================================================",
        "#ifndef VRC_HYBRID_NTC_MULTIBANK_INCLUDED",
        "#define VRC_HYBRID_NTC_MULTIBANK_INCLUDED",
        "",
        f"#define VRC_HNTC_BANKS {n_banks}",
        f"#define VRC_HNTC_TOTAL_VARIANTS {total_vars}",
        f"#define VRC_HNTC_BASE_SIZE {float(base_size):.1f}f",
        f"#define VRC_HNTC_SPLIT_MIP {int(split_mip)}",
        f"#define VRC_HNTC_MODE_LAPLACIAN {1 if mode == 'laplacian_srgb' else 0}",
        f"#define VRC_HNTC_LINEAR_OUT {1 if mode == 'linear_skip' else 0}",
        f"#define VRC_HNTC_WEIGHT_LUT {1 if weight_mode == 'lut' else 0}",
        "",
        f"static const uint kMbVarToBank[{total_vars}] = {{ {', '.join(f'{b}u' for b in var_to_bank)} }};",
        "inline uint vrcHntcGetBank(uint gvar) { return kMbVarToBank[min(gvar, (uint)(VRC_HNTC_TOTAL_VARIANTS - 1))]; }",
        "",
        "inline float4 vrcHntcAct4(float4 x) { return x / (1.0f + exp(-x)); }"
        if activation == "silu"
        else "inline float4 vrcHntcAct4(float4 x) { return max(x, 0.0f); }",
        "",
    ]

    lut_arr: np.ndarray | None = None
    lut_meta: dict[str, Any] | None = None

    if weight_mode == "icb":
        def emit_f4_arr(name: str, vecs: list[list[float]]) -> None:
            lines.append(f"static const float4 {name}[{len(vecs)}] = {{")
            for idx, v in enumerate(vecs):
                comma = "," if idx + 1 < len(vecs) else ""
                lines.append(f"    {_f4(v)}{comma}")
            lines.append("};")

        for k in range(w_v4):
            emit_f4_arr(f"kMbB0_{k}", all_b0[k])
        emit_f4_arr("kMbW0", all_w0)
        emit_f4_arr("kMbB1", all_b1)
        emit_f4_arr("kMbW1", all_w1)
        emit_f4_arr("kMbB2", all_b2)
        emit_f4_arr("kMbW2", all_w2)
        if has_skip:
            emit_f4_arr("kMbSkipB", all_sb)
            emit_f4_arr("kMbSkipW", all_sw)
        lines.append("")
        lines.append("inline float3 vrcHntcMultiDecode(float4 z0, float4 z1, float4 z2, uint bank, uint gvar)")
        lines.append("{")
        lines.append(f"    uint w0b = bank * {12 * w_v4}u;")
        for k in range(w_v4):
            lines.append(f"    float4 h0_{k} = kMbB0_{k}[gvar];")
        z_comps = ["z0.x","z0.y","z0.z","z0.w","z1.x","z1.y","z1.z","z1.w","z2.x","z2.y","z2.z","z2.w"]
        for ci, zc in enumerate(z_comps):
            for k in range(w_v4):
                lines.append(f"    h0_{k} = mad(kMbW0[w0b + {ci * w_v4 + k}u], {zc}, h0_{k});")
        for k in range(w_v4):
            lines.append(f"    h0_{k} = vrcHntcAct4(h0_{k});")
        lines.append(f"    uint b1b = bank * {w_v4}u;")
        lines.append(f"    uint w1b = bank * {width * w_v4}u;")
        for k in range(w_v4):
            lines.append(f"    float4 h1_{k} = kMbB1[b1b + {k}u];")
        h0_comps = [f"h0_{j}.{c}" for j in range(w_v4) for c in ("x","y","z","w")]
        for ci, hc in enumerate(h0_comps):
            for k in range(w_v4):
                lines.append(f"    h1_{k} = mad(kMbW1[w1b + {ci * w_v4 + k}u], {hc}, h1_{k});")
        for k in range(w_v4):
            lines.append(f"    h1_{k} = vrcHntcAct4(h1_{k});")
        if has_skip:
            lines.append("    float4 acc = kMbB2[bank] + kMbSkipB[gvar];")
            lines.append("    uint sb = gvar * 12u;")
            for ci, zc in enumerate(z_comps):
                lines.append(f"    acc = mad(kMbSkipW[sb + {ci}u], {zc}, acc);")
        else:
            lines.append("    float4 acc = kMbB2[bank];")
        lines.append(f"    uint w2b = bank * {width}u;")
        h1_comps = [f"h1_{j}.{c}" for j in range(w_v4) for c in ("x","y","z","w")]
        for ci, hc in enumerate(h1_comps):
            lines.append(f"    acc = mad(kMbW2[w2b + {ci}u], {hc}, acc);")
    else:
        # RGBA16F Weight LUT: 1 row per bank + 1 row per global variant (power-of-two width)
        lut_w = 1
        while lut_w < max(bank_f4, var_f4):
            lut_w *= 2
        lut_h = n_banks + total_vars
        lut_f16 = np.zeros((lut_h, lut_w, 4), dtype=np.float16)

        off_w0 = 0
        off_b1 = 12 * w_v4
        off_w1 = off_b1 + w_v4
        off_b2 = off_w1 + width * w_v4
        off_w2 = off_b2 + 1
        for bi, (bw0, bb1, bw1, bb2, bw2) in enumerate(bank_w_mats):
            row = bw0 + bb1 + bw1 + bb2 + bw2
            lut_f16[bi, : len(row), :] = np.array(row, dtype=np.float16)

        off_b0 = 0
        off_sb = w_v4
        off_sw = w_v4 + 1
        for gi, (vb0, vsb, vsw) in enumerate(var_w_mats):
            row = vb0 + (vsb + vsw if has_skip else [])
            lut_f16[n_banks + gi, : len(row), :] = np.array(row, dtype=np.float16)

        lut_raw = lut_f16.tobytes()
        lut_path = out_dir / "WeightLUT.rgba16f"
        lut_path.write_bytes(lut_raw)
        lut_arr = lut_f16.astype(np.float32)
        lut_meta = {
            "file": lut_path.name,
            "width": lut_w,
            "height": lut_h,
            "format": "RGBAHalf",
            "bytes": len(lut_raw),
            "sha256": hashlib.sha256(lut_raw).hexdigest(),
        }

        lines.append("Texture2D _WeightLUT;")
        lines.append("")
        lines.append("inline float3 vrcHntcMultiDecode(float4 z0, float4 z1, float4 z2, uint bank, uint gvar)")
        lines.append("{")
        lines.append("    int by = (int)bank;")
        lines.append(f"    int vy = {n_banks} + (int)gvar;")
        for k in range(w_v4):
            lines.append(f"    float4 h0_{k} = _WeightLUT.Load(int3({off_b0 + k}, vy, 0));")
        z_comps = ["z0.x","z0.y","z0.z","z0.w","z1.x","z1.y","z1.z","z1.w","z2.x","z2.y","z2.z","z2.w"]
        for ci, zc in enumerate(z_comps):
            for k in range(w_v4):
                lines.append(f"    h0_{k} = mad(_WeightLUT.Load(int3({off_w0 + ci * w_v4 + k}, by, 0)), {zc}, h0_{k});")
        for k in range(w_v4):
            lines.append(f"    h0_{k} = vrcHntcAct4(h0_{k});")
        for k in range(w_v4):
            lines.append(f"    float4 h1_{k} = _WeightLUT.Load(int3({off_b1 + k}, by, 0));")
        h0_comps = [f"h0_{j}.{c}" for j in range(w_v4) for c in ("x","y","z","w")]
        for ci, hc in enumerate(h0_comps):
            for k in range(w_v4):
                lines.append(f"    h1_{k} = mad(_WeightLUT.Load(int3({off_w1 + ci * w_v4 + k}, by, 0)), {hc}, h1_{k});")
        for k in range(w_v4):
            lines.append(f"    h1_{k} = vrcHntcAct4(h1_{k});")
        if has_skip:
            lines.append(f"    float4 acc = _WeightLUT.Load(int3({off_b2}, by, 0)) + _WeightLUT.Load(int3({off_sb}, vy, 0));")
            for ci, zc in enumerate(z_comps):
                lines.append(f"    acc = mad(_WeightLUT.Load(int3({off_sw + ci}, vy, 0)), {zc}, acc);")
        else:
            lines.append(f"    float4 acc = _WeightLUT.Load(int3({off_b2}, by, 0));")
        h1_comps = [f"h1_{j}.{c}" for j in range(w_v4) for c in ("x","y","z","w")]
        for ci, hc in enumerate(h1_comps):
            lines.append(f"    acc = mad(_WeightLUT.Load(int3({off_w2 + ci}, by, 0)), {hc}, acc);")

    if mode == "laplacian_srgb":
        lines.append("    return clamp(acc.xyz, -1.0f, 1.0f);")
    elif mode in ("linear_skip", "srgb_skip"):
        lines.append("    return saturate(acc.xyz);")
    else:
        lines.append("    float3 q = saturate(acc.xyz);")
        if curve > 0.0:
            c1 = (1.0 + curve) / curve
            c2 = 0.25 / (curve * curve)
            c3 = 0.5 / curve
            lines.append(f"    return sqrt(mad(q, {c1:.10e}f, {c2:.10e}f)) - {c3:.10e}f;")
        else:
            lines.append("    return q;")
    lines.append("}")
    lines.append("")
    lines.append("inline float3 vrcHntcSrgbToLinear(float3 s)")
    lines.append("{")
    lines.append("    float3 lo = s * (1.0f / 12.92f);")
    lines.append("    float3 hi = pow((s + 0.055f) / 1.055f, 2.4f);")
    lines.append("    return lerp(lo, hi, step(0.04045f, s));")
    lines.append("}")
    lines.append("inline float3 vrcHntcLinearToSrgb(float3 l)")
    lines.append("{")
    lines.append("    float3 lc = max(l, 0.0f);")
    lines.append("    float3 lo = lc * 12.92f;")
    lines.append("    float3 hi = pow(max(lc, 1e-9f), 1.0f / 2.4f) * 1.055f - 0.055f;")
    lines.append("    return lerp(lo, hi, step(0.0031308f, lc));")
    lines.append("}")
    lines.append("#endif")

    cg_path = out_dir / "VRC_HybridNTC_MultiBank.cginc"
    cg_path.write_text("\n".join(lines) + "\n")

    # Emit full VRChat PC VR-ready multi-bank Unity shader:
    # - ForwardBase: full UNITY_BRDF_PBS + stereo instancing + auto bank lookup via kMbVarToBank
    # - ForwardAdd: zero-NTC native CoarseArray (no multi-light MLP ALU!)
    # - ShadowCaster: zero-NTC opaque depth pass
    max_gvar = max(1, total_vars - 1)
    lut_prop = '        [NoScaleOffset] _WeightLUT ("MLP Weight LUT (RGBA16F)", 2D) = "black" {}\n' if weight_mode == "lut" else ""
    if coarse_size > 0:
        mb_fwd_add_includes = ""
        mb_fwd_add_decls = """            Texture2DArray _CoarseArray;
            SamplerState sampler_CoarseArray;"""
        mb_fwd_add_albedo_stmt = "float3 albedoLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(i.uv, (float)gvar), dx, dy).rgb;"
    else:
        mb_fwd_add_includes = '#include "VRC_HybridNTC_MultiBank.cginc"'
        mb_fwd_add_decls = """            Texture2DArray _Lat0, _Lat1, _Lat2, _Lat3;
            SamplerState sampler_Lat0;"""
        mb_fwd_add_albedo_stmt = """uint _fa_bank = vrcHntcGetBank(gvar);
                float3 _fa_uv = float3(i.uv, (float)_fa_bank);
                float3 _fa_l0 = _Lat0.SampleGrad(sampler_Lat0, _fa_uv, dx, dy).rgb;
                float3 _fa_l1 = _Lat1.SampleGrad(sampler_Lat0, _fa_uv, dx, dy).rgb;
                float3 _fa_l2 = _Lat2.SampleGrad(sampler_Lat0, _fa_uv, dx, dy).rgb;
                float3 _fa_l3 = _Lat3.SampleGrad(sampler_Lat0, _fa_uv, dx, dy).rgb;
                float3 _fa_dec = vrcHntcMultiDecode(float4(_fa_l0, _fa_l1.r), float4(_fa_l1.gb, _fa_l2.rg), float4(_fa_l2.b, _fa_l3), _fa_bank, gvar);
            #if VRC_HNTC_LINEAR_OUT
                float3 albedoLin = _fa_dec;
            #else
                float3 albedoLin = vrcHntcSrgbToLinear(_fa_dec);
            #endif"""
    shader_src = f"""// =============================================================================
// VRChat Hybrid NTC Multi-Bank Wardrobe Shader (DX11 SM 5.0)
// Generated by vrc_hybrid_ntc.py pack-banks
// Single _VariantIndex auto-resolves bank via kMbVarToBank.
// NTC runs in ForwardBase only; ForwardAdd uses native CoarseArray & ShadowCaster is zero-NTC.
// =============================================================================
Shader "VRChat/HybridNTC/MultiBankWardrobe"
{{
    Properties
    {{
        [Header(VRChat Safety Fallback 256px BC1)]
        _MainTex ("Fallback Albedo (256px BC1)", 2D) = "gray" {{}}
        [Header(Wardrobe Variant Selector Auto Bank Lookup)]
        _VariantIndex ("Global Variant Index", Range(0, {max_gvar})) = 0
        [Header(Optional Shared Normal and PBR)]
        [NoScaleOffset] _BumpMap ("Normal Map", 2D) = "bump" {{}}
        _Metallic ("Metallic", Range(0, 1)) = 0.0
        _Glossiness ("Smoothness", Range(0, 1)) = 0.25
        [Header(Neural Latent Arrays Linear BC1 sRGB OFF)]
        [NoScaleOffset] _Lat0 ("Latent Array 0 (Linear BC1)", 2DArray) = "" {{}}
        [NoScaleOffset] _Lat1 ("Latent Array 1 (Linear BC1)", 2DArray) = "" {{}}
        [NoScaleOffset] _Lat2 ("Latent Array 2 (Linear BC1)", 2DArray) = "" {{}}
        [NoScaleOffset] _Lat3 ("Latent Array 3 (Linear BC1)", 2DArray) = "" {{}}
        [Header(Native Coarse BC1 Array sRGB ON)]
        [NoScaleOffset] _CoarseArray ("Coarse Native BC1 Array (sRGB)", 2DArray) = "" {{}}
{lut_prop}    }}
    SubShader
    {{
        Tags {{ "RenderType"="Opaque" "Queue"="Geometry" "VRCFallback"="Standard" }}
        LOD 200

        Pass
        {{
            Name "FORWARD"
            Tags {{ "LightMode"="ForwardBase" }}
            CGPROGRAM
            #pragma target 5.0
            #pragma require 2darray
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "AutoLight.cginc"
            #include "Lighting.cginc"
            #include "UnityPBSLighting.cginc"
            #include "VRC_HybridNTC_MultiBank.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;
            sampler2D _BumpMap;
            float _VariantIndex;
            float _Metallic;
            float _Glossiness;

            Texture2DArray _Lat0;
            Texture2DArray _Lat1;
            Texture2DArray _Lat2;
            Texture2DArray _Lat3;
            SamplerState sampler_Lat0;
            Texture2DArray _CoarseArray;
            SamplerState sampler_CoarseArray;

            struct appdata
            {{
                float4 vertex  : POSITION;
                float3 normal  : NORMAL;
                float4 tangent : TANGENT;
                float2 uv      : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            }};

            struct v2f
            {{
                float4 pos      : SV_POSITION;
                float2 uv       : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                float3 tspace0  : TEXCOORD2;
                float3 tspace1  : TEXCOORD3;
                float3 tspace2  : TEXCOORD4;
                SHADOW_COORDS(5)
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            }};

            v2f vert(appdata v)
            {{
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_TRANSFER_INSTANCE_ID(v, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal);
                float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.tspace0 = float3(wT.x, wB.x, wN.x);
                o.tspace1 = float3(wT.y, wB.y, wN.y);
                o.tspace2 = float3(wT.z, wB.z, wN.z);
                TRANSFER_SHADOW(o);
                return o;
            }}

            inline float3 SampleMultiBankLinear(float2 uv, float2 dx, float2 dy, uint bank, uint gvar)
            {{
                float rho2 = max(dot(dx, dx), dot(dy, dy)) * (VRC_HNTC_BASE_SIZE * VRC_HNTC_BASE_SIZE);
                float lod = 0.5f * log2(max(rho2, 1e-8f));
                float3 outLin = 0.0f;

            #if VRC_HNTC_SPLIT_MIP < 50
                [branch] if (lod >= (float)VRC_HNTC_SPLIT_MIP)
                {{
                    outLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)gvar), dx, dy).rgb;
                }}
                else
                {{
            #endif
                    float3 latUV = float3(uv, (float)bank);
            #if VRC_HNTC_MODE_LAPLACIAN
                #if VRC_HNTC_SPLIT_MIP == 1
                    float3 l0 = _Lat0.SampleLevel(sampler_Lat0, latUV, 0.0f).rgb;
                    float3 l1 = _Lat1.SampleLevel(sampler_Lat0, latUV, 0.0f).rgb;
                    float3 l2 = _Lat2.SampleLevel(sampler_Lat0, latUV, 0.0f).rgb;
                    float3 l3 = _Lat3.SampleLevel(sampler_Lat0, latUV, 0.0f).rgb;
                #else
                    float latClamp = (lod > ((float)VRC_HNTC_SPLIT_MIP - 1.0f)) ? exp2(((float)VRC_HNTC_SPLIT_MIP - 1.0f) - lod) : 1.0f;
                    float2 ldx = dx * latClamp;
                    float2 ldy = dy * latClamp;
                    float3 l0 = _Lat0.SampleGrad(sampler_Lat0, latUV, ldx, ldy).rgb;
                    float3 l1 = _Lat1.SampleGrad(sampler_Lat0, latUV, ldx, ldy).rgb;
                    float3 l2 = _Lat2.SampleGrad(sampler_Lat0, latUV, ldx, ldy).rgb;
                    float3 l3 = _Lat3.SampleGrad(sampler_Lat0, latUV, ldx, ldy).rgb;
                #endif
                    float3 res = vrcHntcMultiDecode(float4(l0, l1.r), float4(l1.gb, l2.rg), float4(l2.b, l3), bank, gvar);
                    float3 baseLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)gvar), dx, dy).rgb;
                    float3 m0Lin = vrcHntcSrgbToLinear(saturate(vrcHntcLinearToSrgb(baseLin) + res));
                    outLin = lerp(baseLin, m0Lin, saturate((float)VRC_HNTC_SPLIT_MIP - lod));
            #else
                    float3 l0 = _Lat0.SampleGrad(sampler_Lat0, latUV, dx, dy).rgb;
                    float3 l1 = _Lat1.SampleGrad(sampler_Lat0, latUV, dx, dy).rgb;
                    float3 l2 = _Lat2.SampleGrad(sampler_Lat0, latUV, dx, dy).rgb;
                    float3 l3 = _Lat3.SampleGrad(sampler_Lat0, latUV, dx, dy).rgb;
                    float3 decoded = vrcHntcMultiDecode(float4(l0, l1.r), float4(l1.gb, l2.rg), float4(l2.b, l3), bank, gvar);
                #if VRC_HNTC_LINEAR_OUT
                    float3 ntcLin = decoded;
                #else
                    float3 ntcLin = vrcHntcSrgbToLinear(decoded);
                #endif
                #if VRC_HNTC_SPLIT_MIP < 50
                    [branch] if (lod > ((float)VRC_HNTC_SPLIT_MIP - 1.0f))
                    {{
                        float3 coarseLin = _CoarseArray.SampleGrad(sampler_CoarseArray, float3(uv, (float)gvar), dx, dy).rgb;
                        outLin = lerp(ntcLin, coarseLin, saturate(lod - ((float)VRC_HNTC_SPLIT_MIP - 1.0f)));
                    }}
                    else
                    {{
                        outLin = ntcLin;
                    }}
                #else
                    outLin = ntcLin;
                #endif
            #endif
            #if VRC_HNTC_SPLIT_MIP < 50
                }}
            #endif
                return outLin;
            }}

            fixed4 frag(v2f i) : SV_Target
            {{
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv);
                float2 dy = ddy(i.uv);
                uint gvar = min((uint)round(max(_VariantIndex, 0.0f)), (uint)(VRC_HNTC_TOTAL_VARIANTS - 1));
                uint bank = vrcHntcGetBank(gvar);
                float3 albedoLin = SampleMultiBankLinear(i.uv, dx, dy, bank, gvar);

                float3 nTS = UnpackNormal(tex2Dgrad(_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.tspace0, nTS), dot(i.tspace1, nTS), dot(i.tspace2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);

                float omr;
                float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);

                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight mainLight;
                mainLight.color = _LightColor0.rgb * atten;
                mainLight.dir = lightDir;

                UnityIndirect gi;
                gi.diffuse = max(0.0f, ShadeSH9(float4(wN, 1.0f)));
            #ifdef VERTEXLIGHT_ON
                gi.diffuse += Shade4PointLights(
                    unity_4LightPosX0, unity_4LightPosY0, unity_4LightPosZ0,
                    unity_LightColor[0].rgb, unity_LightColor[1].rgb, unity_LightColor[2].rgb, unity_LightColor[3].rgb,
                    unity_4LightAtten0, i.worldPos, wN);
            #endif
                float4 env = UNITY_SAMPLE_TEXCUBE_LOD(unity_SpecCube0, reflect(-viewDir, wN), (1.0f - _Glossiness) * UNITY_SPECCUBE_LOD_STEPS);
                gi.specular = DecodeHDR(env, unity_SpecCube0_HDR);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, mainLight, gi);
            }}
            ENDCG
        }}

        // ForwardAdd: zero-NTC native CoarseArray when coarse_size > 0; decodes active variant if pure NTC
        Pass
        {{
            Name "FORWARD_DELTA"
            Tags {{ "LightMode"="ForwardAdd" }}
            Blend One One
            ZWrite Off
            CGPROGRAM
            #pragma target 5.0
            #pragma require 2darray
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdadd_fullshadows
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            #include "AutoLight.cginc"
            #include "Lighting.cginc"
            #include "UnityPBSLighting.cginc"
            {mb_fwd_add_includes}

{mb_fwd_add_decls}
            sampler2D _MainTex;
            float4 _MainTex_ST;
            sampler2D _BumpMap;
            float _VariantIndex;
            float _Metallic;
            float _Glossiness;

            struct appdata
            {{
                float4 vertex  : POSITION;
                float3 normal  : NORMAL;
                float4 tangent : TANGENT;
                float2 uv      : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            }};

            struct v2f
            {{
                float4 pos      : SV_POSITION;
                float2 uv       : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                float3 tspace0  : TEXCOORD2;
                float3 tspace1  : TEXCOORD3;
                float3 tspace2  : TEXCOORD4;
                UNITY_LIGHTING_COORDS(5, 6)
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            }};

            v2f vert(appdata v)
            {{
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_TRANSFER_INSTANCE_ID(v, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                float3 wN = UnityObjectToWorldNormal(v.normal);
                float3 wT = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wB = cross(wN, wT) * (v.tangent.w * unity_WorldTransformParams.w);
                o.tspace0 = float3(wT.x, wB.x, wN.x);
                o.tspace1 = float3(wT.y, wB.y, wN.y);
                o.tspace2 = float3(wT.z, wB.z, wN.z);
                UNITY_TRANSFER_LIGHTING(o, v.uv);
                return o;
            }}

            fixed4 frag(v2f i) : SV_Target
            {{
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 dx = ddx(i.uv);
                float2 dy = ddy(i.uv);
                uint gvar = min((uint)round(max(_VariantIndex, 0.0f)), {max_gvar}u);
                {mb_fwd_add_albedo_stmt}

                float3 nTS = UnpackNormal(tex2Dgrad(_BumpMap, i.uv, dx, dy));
                float3 wN = normalize(float3(dot(i.tspace0, nTS), dot(i.tspace1, nTS), dot(i.tspace2, nTS)));
                float3 viewDir = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(UnityWorldSpaceLightDir(i.worldPos));

                float omr;
                float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(albedoLin, _Metallic, specColor, omr);

                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight addLight;
                addLight.color = _LightColor0.rgb * atten;
                addLight.dir = lightDir;

                UnityIndirect zeroGi;
                UNITY_INITIALIZE_OUTPUT(UnityIndirect, zeroGi);
                return UNITY_BRDF_PBS(diffColor, specColor, omr, _Glossiness, wN, viewDir, addLight, zeroGi);
            }}
            ENDCG
        }}

        // Zero-NTC opaque ShadowCaster: no neural ops, no constant-table bloat!
        Pass
        {{
            Name "ShadowCaster"
            Tags {{ "LightMode"="ShadowCaster" }}
            ZWrite On ZTest LEqual
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_shadowcaster
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            struct appdata
            {{
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            }};
            struct v2f
            {{
                V2F_SHADOW_CASTER;
                UNITY_VERTEX_OUTPUT_STEREO
            }};
            v2f vert(appdata v)
            {{
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                TRANSFER_SHADOW_CASTER_NORMALOFFSET(o);
                return o;
            }}
            float4 frag(v2f i) : SV_Target
            {{
                SHADOW_CASTER_FRAGMENT(i);
            }}
            ENDCG
        }}
    }}
    Fallback "Standard"
}}
"""
    shader_path = out_dir / "VRC_HybridNTC_MultiBank.shader"
    shader_path.write_text(shader_src)

    parity = verify_cpp_multibank_parity(out_dir, decoders, weight_mode, lut_arr)
    assert parity["passed"], f"Multi-bank C++ parity FAILED: {parity}"

    lat_bytes = sum(s["bytes"] for a in lat_array_specs for s in a["slices"])
    coarse_bytes = sum(s["bytes"] for s in coarse_specs)
    lut_bytes = lut_meta["bytes"] if lut_meta else 0
    total_bytes = lat_bytes + coarse_bytes + fb_info["bytes"] + lut_bytes

    import os
    rel_banks = [os.path.relpath(b.resolve(), out_dir.resolve()) for b in bank_dirs]
    mb_manifest = {
        "schema": "vrc_hybrid_ntc_multibank_v1",
        "mode": mode,
        "activation": activation,
        "curve": curve,
        "width": width,
        "preset": preset,
        "base_size": base_size,
        "coarse_size": coarse_size,
        "split_mip": split_mip,
        "row_order": row_order,
        "source_banks": rel_banks,
        "weight_mode": weight_mode,
        "icb_bytes": est_icb_bytes if weight_mode == "icb" else 0,
        "weight_lut": lut_meta,
        "n_banks": n_banks,
        "total_variants": total_vars,
        "banks": bank_specs,
        "latent_arrays": lat_array_specs,
        "coarse_slices": coarse_specs,
        "fallback": {"file": "Fallback_256.dds", **fb_info},
        "vram_bytes": {
            "latents": lat_bytes,
            "coarse_array": coarse_bytes,
            "fallback": fb_info["bytes"],
            "weight_lut": lut_bytes,
            "total": total_bytes,
            "total_mib": round(total_bytes / (1024 * 1024), 4),
            "baseline_2k_bc1_mib": round(total_vars * bc1_chain_bytes(base_size) / (1024 * 1024), 4),
        },
        "cpp_parity": parity,
    }
    (out_dir / "multibank_manifest.json").write_text(json.dumps(mb_manifest, indent=2) + "\n")
    print(
        f"Packed {n_banks} banks ({total_vars} variants) -> {out_dir} | "
        f"weight_mode={weight_mode} ({f'{lut_bytes/1024:.1f} KiB LUT' if weight_mode=='lut' else f'{est_icb_bytes/1024:.1f} KiB ICB'}) | "
        f"Total VRAM: {mb_manifest['vram_bytes']['total_mib']:.3f} MiB (vs {mb_manifest['vram_bytes']['baseline_2k_bc1_mib']:.2f} MiB 2K BC1) | "
        f"C++ Parity: PASS ({parity['max_abs_diff']:.2e})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="VRChat Hybrid Mip-Split / Laplacian Residual NTC prototype")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze", help="Inspect variant textures and estimate VRAM savings")
    pa.add_argument("--input-dir", required=True)
    pa.add_argument("--mask", default=None)
    pa.add_argument("--full-uv", action="store_true")

    pe = sub.add_parser("encode", help="Train and export Hybrid NTC DDS + HLSL bundle")
    pe.add_argument("--input-dir", required=True)
    pe.add_argument("--output-dir", required=True)
    pe.add_argument("--mask", default=None)
    pe.add_argument("--full-uv", action="store_true")
    pe.add_argument("--preset", choices=list(PRESETS), default="high")
    pe.add_argument("--coarse-size", type=int, default=1024, help="Native coarse BC1 array size (0=pure NTC, 256/512/1024=hybrid split; default 1024 = Mip0-only latents)")
    pe.add_argument("--input-row-order", choices=["top_down", "unity_bottom_up"], default="top_down", help="Row order of input PNGs: top_down (standard Blender/Substance/Krita, flipped to Unity bottom-up) or unity_bottom_up (raw Unity-extracted bytes, no flip)")
    pe.add_argument("--flip-y", action=argparse.BooleanOptionalAction, default=True, help="When --input-row-order=top_down, flip vertically to Unity bottom-up row order (use --no-flip-y only for custom top-down UVs)")
    pe.add_argument("--mode", choices=["laplacian_srgb", "srgb_skip", "linear_skip", "legacy_relu"], default="laplacian_srgb")
    pe.add_argument("--activation", choices=["relu", "silu"], default="relu")
    pe.add_argument("--width", type=int, default=24)
    pe.add_argument("--curve", type=float, default=3.0)
    pe.add_argument("--steps", type=int, default=7000)
    pe.add_argument("--batch", type=int, default=32768)
    pe.add_argument("--latent-lr", type=float, default=0.0025)
    pe.add_argument("--net-lr", type=float, default=0.0012)
    pe.add_argument("--raw-penalty", type=float, default=0.03)
    pe.add_argument("--comm-weight", type=float, default=0.02)
    pe.add_argument("--reproj-weight", type=float, default=0.0, help="Direct subpixel+LOD reprojection consistency loss weight")
    pe.add_argument("--spike-weight", type=float, default=0.0, help="Squared hinge tail penalty weight for error spikes > --spike-thresh")
    pe.add_argument("--spike-thresh", type=float, default=6.0, help="Tail-spike threshold in 0..255 sRGB scale")
    pe.add_argument("--bilerp-refine", type=float, default=0.0, help="Interior 3x3 bilinear midpoint weight during discrete BC1 endpoint search")
    pe.add_argument("--m0-polish-steps", type=int, default=0, help="Optional post-refinement balanced center+bilinear+reproj STE polish steps on Mip 0")
    pe.add_argument("--hard-frac", type=float, default=0.30, help="Fraction of minibatch mined from top-20%% high-frequency residual edges")
    pe.add_argument("--refine-passes", type=int, default=3)
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--cpu", action="store_true")

    pv = sub.add_parser("verify", help="Run per-mip audit, 3-range moving-camera shimmer suite, and C++ HLSL parity")
    pv.add_argument("--bundle-dir", required=True)
    pv.add_argument("--cpu", action="store_true")

    pm = sub.add_parser("pack-banks", help="Pack multiple compatible single-bank bundles into one Texture2DArray multi-bank bundle (ICB or RGBA16F weight LUT)")
    pm.add_argument("--banks", nargs="+", required=True, help="List of single-bank bundle directories to pack")
    pm.add_argument("--output-dir", required=True)
    pm.add_argument("--weight-mode", choices=["auto", "icb", "lut"], default="auto", help="Weight storage: auto (lut for multi-bank, icb for single-bank), lut (RGBA16F Texture2D, fastest compile + GPU), or icb (0 B VRAM)")

    args = ap.parse_args()
    if args.cmd == "analyze":
        cmd_analyze(args)
    elif args.cmd == "encode":
        cmd_encode(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    elif args.cmd == "pack-banks":
        cmd_pack_banks(args)


if __name__ == "__main__":
    main()
