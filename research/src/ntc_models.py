"""PyTorch Neural Texture Compression models for VRChat DX11 SM 5.0 research.

Implements:
  1. DiffBC1Pyramid  - Faithful Intel TSNC differentiable BC1 latent pyramid
                       (RGB565 endpoints + 2-bit selectors with STE + exact BC1 packing).
  2. DiffQuantPyramid - Quantization-aware RGBA8 / RG8 latent pyramid (8-bit STE).
  3. TinyMLP          - 2-layer or 3-layer DX11-friendly MLP (width 16/24/32, ReLU/SiLU)
                        with optional FP16 weight baking verification.
  4. ConditionedNTC   - Multi-variant (Case B1) & time-conditioned (Case B2) neural codecs
                        exploiting Hutter-style cross-variant / cross-frame correlation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import texture2ddecoder
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Straight-Through Estimator (STE) quantization primitives
# ---------------------------------------------------------------------------

def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def ste_floor(x: torch.Tensor) -> torch.Tensor:
    return (torch.floor(x) - x).detach() + x


def quantize_rgb565_to_u8_float(x: torch.Tensor) -> torch.Tensor:
    """Quantize [..., 3] in [0,1] to RGB565 and expand back to 8-bit [0,1] (matches DX11 BC1)."""
    # bits: R=5 (max 31), G=6 (max 63), B=5 (max 31)
    max_vals = torch.tensor([31.0, 63.0, 31.0], device=x.device, dtype=x.dtype)
    q = torch.clamp(ste_round(x * max_vals), torch.zeros_like(max_vals), max_vals)
    # Bit-replication expansion to 8-bit (exact DX11/Intel TSNC rule):
    # R5 -> (q << 3) | (q >> 2), G6 -> (q << 2) | (q >> 4), B5 -> (q << 3) | (q >> 2)
    r8 = q[..., 0] * 8.0 + ste_floor(q[..., 0] / 4.0)
    g8 = q[..., 1] * 4.0 + ste_floor(q[..., 1] / 16.0)
    b8 = q[..., 2] * 8.0 + ste_floor(q[..., 2] / 4.0)
    return torch.stack([r8, g8, b8], dim=-1) / 255.0


# ---------------------------------------------------------------------------
# Differentiable BC1 Latent Surface (Intel TSNC-faithful)
# ---------------------------------------------------------------------------

class DiffBC1Surface(nn.Module):
    """Single BC1 latent surface parameterized directly by 4x4 block RGB565 endpoints & 2-bit selectors."""

    def __init__(self, height: int, width: int):
        super().__init__()
        assert height % 4 == 0 and width % 4 == 0, f"BC1 requires 4x4 blocks, got {height}x{width}"
        self.height = height
        self.width = width
        bh, bw = height // 4, width // 4
        # Initialize endpoints spread apart slightly and selectors centered so gradients flow immediately
        self.ep0_raw = nn.Parameter(torch.randn(bh, bw, 3) * 0.5 - 0.5)
        self.ep1_raw = nn.Parameter(torch.randn(bh, bw, 3) * 0.5 + 0.5)
        self.sel_raw = nn.Parameter(torch.randn(bh, bw, 4, 4) * 0.5)

    def decode_tensor(self, quantize: bool = True) -> torch.Tensor:
        """Decode BC1 blocks into (1, 3, H, W) float32 tensor in [0, 1]."""
        ep0 = torch.sigmoid(self.ep0_raw)  # (bh, bw, 3)
        ep1 = torch.sigmoid(self.ep1_raw)  # (bh, bw, 3)
        sel = torch.sigmoid(self.sel_raw)  # (bh, bw, 4, 4)

        if quantize:
            ep0_q = quantize_rgb565_to_u8_float(ep0)
            ep1_q = quantize_rgb565_to_u8_float(ep1)
            sel_q = torch.clamp(ste_round(sel * 3.0), 0.0, 3.0) / 3.0
        else:
            ep0_q, ep1_q, sel_q = ep0, ep1, sel

        # Interpolate inside each 4x4 block: (bh, bw, 4, 4, 3)
        w = sel_q.unsqueeze(-1)
        pix = ep0_q[:, :, None, None, :] * (1.0 - w) + ep1_q[:, :, None, None, :] * w
        # Rearrange (bh, bw, 4, 4, 3) -> (1, 3, H, W)
        bh, bw = self.height // 4, self.width // 4
        img = pix.permute(4, 0, 2, 1, 3).reshape(1, 3, bh * 4, bw * 4)
        return img

    @torch.no_grad()
    def export_bc1_bytes(self) -> bytes:
        """Pack learned endpoints & selectors into bit-exact DX11 BC1 (DXT1 4-color opaque) bytes."""
        ep0 = torch.sigmoid(self.ep0_raw).cpu().numpy()  # (bh, bw, 3)
        ep1 = torch.sigmoid(self.ep1_raw).cpu().numpy()  # (bh, bw, 3)
        sel = torch.sigmoid(self.sel_raw).cpu().numpy()  # (bh, bw, 4, 4)

        bh, bw = self.height // 4, self.width // 4
        r0 = np.clip(np.round(ep0[..., 0] * 31.0), 0, 31).astype(np.uint16)
        g0 = np.clip(np.round(ep0[..., 1] * 63.0), 0, 63).astype(np.uint16)
        b0 = np.clip(np.round(ep0[..., 2] * 31.0), 0, 31).astype(np.uint16)
        c0 = (r0 << 11) | (g0 << 5) | b0

        r1 = np.clip(np.round(ep1[..., 0] * 31.0), 0, 31).astype(np.uint16)
        g1 = np.clip(np.round(ep1[..., 1] * 63.0), 0, 63).astype(np.uint16)
        b1 = np.clip(np.round(ep1[..., 2] * 31.0), 0, 31).astype(np.uint16)
        c1 = (r1 << 11) | (g1 << 5) | b1

        # Linear selector s in {0, 1, 2, 3}: 0=ep0, 1=2/3 ep0 + 1/3 ep1, 2=1/3 ep0 + 2/3 ep1, 3=ep1
        s_lin = np.clip(np.round(sel * 3.0), 0, 3).astype(np.uint8)  # (bh, bw, 4, 4)

        # Enforce DXT1 4-color opaque mode invariant: c0 > c1
        swap = c0 < c1
        c0_new = np.where(swap, c1, c0)
        c1_new = np.where(swap, c0, c1)
        s_lin = np.where(swap[:, :, None, None], 3 - s_lin, s_lin)

        # Handle equal endpoints (c0 == c1): keep opaque 4-color mode by nudging c0 or c1 and pinning s=0 or 3
        eq = c0_new == c1_new
        if np.any(eq):
            can_inc = eq & (c0_new < 65535)
            must_dec = eq & (c0_new == 65535)
            c0_new = np.where(can_inc, c0_new + 1, c0_new)
            # If we incremented c0, the original constant color is c1 -> linear selector 3
            s_lin = np.where(can_inc[:, :, None, None], 3, s_lin)
            c1_new = np.where(must_dec, c1_new - 1, c1_new)
            # If we decremented c1, the original constant color is c0 -> linear selector 0
            s_lin = np.where(must_dec[:, :, None, None], 0, s_lin)

        # Map linear selector [0, 1, 2, 3] -> DXT1 2-bit code [0=c0, 2=2/3c0+1/3c1, 3=1/3c0+2/3c1, 1=c1]
        lut = np.array([0, 2, 3, 1], dtype=np.uint32)
        codes = lut[s_lin].reshape(bh, bw, 16)
        shifts = (np.arange(16, dtype=np.uint32) * 2)[None, None, :]
        bits = np.bitwise_or.reduce(codes << shifts, axis=-1).astype(np.uint32)

        # Pack little-endian 8-byte blocks: uint16 c0, uint16 c1, uint32 bits
        out = np.empty((bh, bw), dtype=[("c0", "<u2"), ("c1", "<u2"), ("bits", "<u4")])
        out["c0"] = c0_new
        out["c1"] = c1_new
        out["bits"] = bits
        return out.tobytes()

    @torch.no_grad()
    def decode_via_real_bc1(self, device: torch.device) -> torch.Tensor:
        """Round-trip through real packed BC1 bytes + texture2ddecoder (zero float leakage!)."""
        raw = self.export_bc1_bytes()
        bgra = np.frombuffer(
            texture2ddecoder.decode_bc1(raw, self.width, self.height), dtype=np.uint8
        ).reshape(self.height, self.width, 4)
        rgb = bgra[..., [2, 1, 0]].astype(np.float32) / 255.0
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)


class DiffBC1Pyramid(nn.Module):
    """Multi-scale BC1 latent pyramid matching Intel TSNC (e.g. downscale factors [1,1,2,2] or [1,2,4,8])."""

    def __init__(self, base_size: int, downscales: list[int]):
        super().__init__()
        self.base_size = base_size
        self.downscales = list(downscales)
        self.surfaces = nn.ModuleList([
            DiffBC1Surface(max(4, base_size // d), max(4, base_size // d))
            for d in downscales
        ])
        self.out_channels = 3 * len(downscales)

    def sample(
        self,
        grid_uv: torch.Tensor,
        *,
        quantize: bool = True,
        real_bc1_tensors: list[torch.Tensor] | None = None,
        mip_level: int = 0,
    ) -> torch.Tensor:
        """Sample all BC1 latent surfaces at normalized grid_uv in [-1, 1] of shape (1, H_s, W_s, 2).

        If mip_level > 0, simulates hardware box-filtered mip chain on the decoded BC1 latents
        (or exact mip sampling when trained mip-aware).
        Returns (H_s * W_s, 3 * N).
        """
        feats = []
        for idx, surf in enumerate(self.surfaces):
            tex = real_bc1_tensors[idx] if real_bc1_tensors is not None else surf.decode_tensor(quantize=quantize)
            if mip_level > 0:
                scale = 2 ** mip_level
                if tex.shape[-1] >= scale and tex.shape[-2] >= scale:
                    tex = F.avg_pool2d(tex, kernel_size=scale, stride=scale)
                else:
                    tex = tex.mean(dim=(-2, -1), keepdim=True)
            # DX11/Unity linear texture filtering uses half-texel centers => align_corners=False
            sampled = F.grid_sample(tex, grid_uv, mode="bilinear", padding_mode="border", align_corners=False)
            feats.append(sampled.squeeze(0).permute(1, 2, 0).reshape(-1, 3))
        return torch.cat(feats, dim=-1)

    @torch.no_grad()
    def export_all_bc1(self) -> list[bytes]:
        return [s.export_bc1_bytes() for s in self.surfaces]

    @torch.no_grad()
    def decode_all_real_bc1(self, device: torch.device) -> list[torch.Tensor]:
        return [s.decode_via_real_bc1(device) for s in self.surfaces]


# ---------------------------------------------------------------------------
# Differentiable Quantized RGBA8 / RG8 Latent Pyramid (Custom VRChat-NTC)
# ---------------------------------------------------------------------------

class DiffQuantPyramid(nn.Module):
    """Multi-scale uncompressed RGBA8 or RG8 latent pyramid with 8-bit QAT (STE)."""

    def __init__(self, base_size: int, specs: list[tuple[int, int]]):
        """specs: list of (downscale_factor, channels_per_tex), e.g. [(2, 4), (4, 4)] for 2x RGBA8."""
        super().__init__()
        self.base_size = base_size
        self.specs = list(specs)
        self.grids = nn.ParameterList([
            nn.Parameter(torch.randn(1, ch, max(4, base_size // d), max(4, base_size // d)) * 0.4)
            for d, ch in specs
        ])
        self.out_channels = sum(ch for _, ch in specs)

    def _quant_tex(self, raw: torch.Tensor, quantize: bool) -> torch.Tensor:
        x = torch.sigmoid(raw)
        if quantize:
            return torch.clamp(ste_round(x * 255.0), 0.0, 255.0) / 255.0
        return x

    def sample(
        self,
        grid_uv: torch.Tensor,
        *,
        quantize: bool = True,
        real_u8_tensors: list[torch.Tensor] | None = None,
        mip_level: int = 0,
    ) -> torch.Tensor:
        feats = []
        for idx, ((_, ch), raw) in enumerate(zip(self.specs, self.grids)):
            tex = real_u8_tensors[idx] if real_u8_tensors is not None else self._quant_tex(raw, quantize)
            if mip_level > 0:
                scale = 2 ** mip_level
                if tex.shape[-1] >= scale and tex.shape[-2] >= scale:
                    tex = F.avg_pool2d(tex, kernel_size=scale, stride=scale)
                else:
                    tex = tex.mean(dim=(-2, -1), keepdim=True)
            sampled = F.grid_sample(tex, grid_uv, mode="bilinear", padding_mode="border", align_corners=False)
            feats.append(sampled.squeeze(0).permute(1, 2, 0).reshape(-1, ch))
        return torch.cat(feats, dim=-1)

    @torch.no_grad()
    def export_u8_arrays(self) -> list[np.ndarray]:
        out = []
        for raw in self.grids:
            arr = torch.sigmoid(raw).squeeze(0).permute(1, 2, 0).cpu().numpy()
            out.append(np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8))
        return out

    @torch.no_grad()
    def decode_real_u8(self, device: torch.device) -> list[torch.Tensor]:
        out = []
        for u8 in self.export_u8_arrays():
            t = torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            out.append(t)
        return out


# ---------------------------------------------------------------------------
# DX11-Friendly Tiny MLP Decoder
# ---------------------------------------------------------------------------

class TinyMLP(nn.Module):
    """2-layer or 3-layer MLP matching DX11 SM 5.0 baked static const float4 execution."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        out_dim: int,
        activation: Literal["relu", "silu"] = "silu",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dims = list(hidden_dims)
        self.out_dim = out_dim
        self.activation_name = activation

        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        for lin in self.layers[:-1]:
            nn.init.kaiming_uniform_(lin.weight, a=0.0 if activation == "relu" else 0.2)
            nn.init.zeros_(lin.bias)
        nn.init.xavier_uniform_(self.layers[-1].weight, gain=0.5)
        nn.init.constant_(self.layers[-1].bias, 0.5)

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "relu":
            return F.relu(x)
        return F.silu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.layers[:-1]:
            x = self._act(lin(x))
        return torch.clamp(self.layers[-1](x), 0.0, 1.0)

    def forward_fp16_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Simulate FP16-baked weights evaluated in FP32 accumulators (or native FP16)."""
        for lin in self.layers[:-1]:
            w = lin.weight.half().float()
            b = lin.bias.half().float()
            x = self._act(F.linear(x, w, b))
        w = self.layers[-1].weight.half().float()
        b = self.layers[-1].bias.half().float()
        return torch.clamp(F.linear(x, w, b), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Full Neural Texture Codec Wrapper (Single Material Set)
# ---------------------------------------------------------------------------

class NeuralTextureCodec(nn.Module):
    def __init__(
        self,
        pyramid: DiffBC1Pyramid | DiffQuantPyramid,
        hidden_dims: list[int],
        out_channels: int,
        activation: Literal["relu", "silu"] = "silu",
    ):
        super().__init__()
        self.pyramid = pyramid
        self.mlp = TinyMLP(pyramid.out_channels, hidden_dims, out_channels, activation=activation)

    def decode_at_uv(
        self,
        grid_uv: torch.Tensor,
        *,
        quantize: bool = True,
        real_tensors: list[torch.Tensor] | None = None,
        fp16_weights: bool = False,
        mip_level: int = 0,
    ) -> torch.Tensor:
        if isinstance(self.pyramid, DiffBC1Pyramid):
            z = self.pyramid.sample(grid_uv, quantize=quantize, real_bc1_tensors=real_tensors, mip_level=mip_level)
        else:
            z = self.pyramid.sample(grid_uv, quantize=quantize, real_u8_tensors=real_tensors, mip_level=mip_level)
        if fp16_weights:
            return self.mlp.forward_fp16_weights(z)
        return self.mlp(z)

    @torch.no_grad()
    def reconstruct_full_image(
        self,
        size: int,
        device: torch.device,
        *,
        use_real_quantized: bool = True,
        fp16_weights: bool = False,
        mip_level: int = 0,
        chunk_rows: int = 128,
    ) -> np.ndarray:
        """Reconstruct full (size, size, C_out) image from real packed BC1/RGBA8 latents."""
        real_tensors = None
        if use_real_quantized:
            if isinstance(self.pyramid, DiffBC1Pyramid):
                real_tensors = self.pyramid.decode_all_real_bc1(device)
            else:
                real_tensors = self.pyramid.decode_real_u8(device)

        out_size = size // (2 ** mip_level)
        xs = (torch.arange(out_size, device=device, dtype=torch.float32) + 0.5) / out_size * 2.0 - 1.0
        ys = (torch.arange(out_size, device=device, dtype=torch.float32) + 0.5) / out_size * 2.0 - 1.0

        rows = []
        for y0 in range(0, out_size, chunk_rows):
            y1 = min(out_size, y0 + chunk_rows)
            gy, gx = torch.meshgrid(ys[y0:y1], xs, indexing="ij")
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, ch_h, W, 2)
            pred = self.decode_at_uv(
                grid,
                quantize=True,
                real_tensors=real_tensors,
                fp16_weights=fp16_weights,
                mip_level=mip_level,
            )
            rows.append(pred.reshape(y1 - y0, out_size, -1).cpu().numpy())
        return np.concatenate(rows, axis=0)


# ---------------------------------------------------------------------------
# Case B: Conditioned Multi-Variant / Animated Flipbook Neural Codec
# ---------------------------------------------------------------------------

class ConditionedNeuralTextureCodec(nn.Module):
    """Shared spatial latent pyramid + variant/time conditioning + optional tiny per-variant delta grid."""

    def __init__(
        self,
        base_pyramid: DiffBC1Pyramid | DiffQuantPyramid,
        cond_dim: int,
        hidden_dims: list[int],
        out_channels: int,
        activation: Literal["relu", "silu"] = "silu",
        num_variants: int = 0,
        delta_grid_size: int = 0,
        delta_channels: int = 4,
    ):
        super().__init__()
        self.base_pyramid = base_pyramid
        self.cond_dim = cond_dim
        self.delta_grid_size = delta_grid_size
        self.delta_channels = delta_channels if delta_grid_size > 0 else 0

        if delta_grid_size > 0 and num_variants > 0:
            # Tiny uncompressed RGBA8 per-variant residual grid (e.g. 128x128 or 256x256)
            self.delta_grids = nn.Parameter(
                torch.zeros(num_variants, delta_channels, delta_grid_size, delta_grid_size)
            )
        else:
            self.delta_grids = None

        in_dim = base_pyramid.out_channels + cond_dim + self.delta_channels
        self.mlp = TinyMLP(in_dim, hidden_dims, out_channels, activation=activation)

    def sample_and_decode(
        self,
        grid_uv: torch.Tensor,
        cond_vec: torch.Tensor,
        variant_idx: int | None = None,
        *,
        quantize: bool = True,
        real_base_tensors: list[torch.Tensor] | None = None,
        real_delta_u8: torch.Tensor | None = None,
        fp16_weights: bool = False,
    ) -> torch.Tensor:
        """grid_uv: (1, H_s, W_s, 2), cond_vec: (N_pix, cond_dim) or (1, cond_dim)."""
        if isinstance(self.base_pyramid, DiffBC1Pyramid):
            z = self.base_pyramid.sample(grid_uv, quantize=quantize, real_bc1_tensors=real_base_tensors)
        else:
            z = self.base_pyramid.sample(grid_uv, quantize=quantize, real_u8_tensors=real_base_tensors)

        if cond_vec.shape[0] == 1 and z.shape[0] > 1:
            cond_vec = cond_vec.expand(z.shape[0], -1)

        parts = [z, cond_vec]
        if self.delta_grids is not None:
            assert variant_idx is not None
            if real_delta_u8 is not None:
                d_tex = real_delta_u8[variant_idx : variant_idx + 1]
            else:
                d_raw = torch.sigmoid(self.delta_grids[variant_idx : variant_idx + 1])
                d_tex = torch.clamp(ste_round(d_raw * 255.0), 0.0, 255.0) / 255.0 if quantize else d_raw
            d_samp = F.grid_sample(d_tex, grid_uv, mode="bilinear", padding_mode="border", align_corners=False)
            parts.append(d_samp.squeeze(0).permute(1, 2, 0).reshape(-1, self.delta_channels))

        x = torch.cat(parts, dim=-1)
        return self.mlp.forward_fp16_weights(x) if fp16_weights else self.mlp(x)

    @torch.no_grad()
    def reconstruct_variant(
        self,
        size: int,
        cond_vec_1d: torch.Tensor,
        variant_idx: int | None,
        device: torch.device,
        *,
        fp16_weights: bool = False,
        chunk_rows: int = 128,
    ) -> np.ndarray:
        if isinstance(self.base_pyramid, DiffBC1Pyramid):
            real_base = self.base_pyramid.decode_all_real_bc1(device)
        else:
            real_base = self.base_pyramid.decode_real_u8(device)

        real_delta = None
        if self.delta_grids is not None:
            u8 = torch.clamp(torch.round(torch.sigmoid(self.delta_grids) * 255.0), 0.0, 255.0)
            real_delta = (u8 / 255.0).to(device)

        xs = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
        ys = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
        cond_row = cond_vec_1d.to(device).unsqueeze(0)

        rows = []
        for y0 in range(0, size, chunk_rows):
            y1 = min(size, y0 + chunk_rows)
            gy, gx = torch.meshgrid(ys[y0:y1], xs, indexing="ij")
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
            pred = self.sample_and_decode(
                grid,
                cond_row,
                variant_idx=variant_idx,
                quantize=True,
                real_base_tensors=real_base,
                real_delta_u8=real_delta,
                fp16_weights=fp16_weights,
            )
            rows.append(pred.reshape(y1 - y0, size, -1).cpu().numpy())
        return np.concatenate(rows, axis=0)
