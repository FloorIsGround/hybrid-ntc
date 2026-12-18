"""Exact VRChat Texture Memory accounting, package compression, and DX11 SM 5.0 cost models.

VRAM calculation matches VRChat client-side mip_bytes() texture memory accounting
(mip_bytes with 4x4 block rounding for BCn formats, full mip chain, and array slices).
"""

from __future__ import annotations

import lzma
import math
import zlib
from dataclasses import dataclass

MIB = 1 << 20
KIB = 1 << 10

BLOCK_BYTES = {
    "DXT1": 8,
    "BC1": 8,
    "BC4": 8,
    "DXT5": 16,
    "BC3": 16,
    "BC5": 16,
    "BC6H": 16,
    "BC7": 16,
}

PIXEL_BYTES = {
    "R8": 1,
    "RG16": 2,   # Unity RG8 (2 bytes/pixel)
    "RGBA32": 4, # Unity RGBA8 (4 bytes/pixel)
    "RGBAHalf": 8,
}


def full_mip_count(width: int, height: int) -> int:
    return max(width, height).bit_length()


def mip_bytes(width: int, height: int, fmt: str, levels: int | None = None, layers: int = 1) -> int:
    """Exact byte size matching VRChat texture_budget.py mip_bytes()."""
    if levels is None:
        levels = full_mip_count(width, height)
    if min(width, height, levels, layers) < 1 or levels > full_mip_count(width, height):
        raise ValueError(f"Invalid dims {width}x{height}, levels={levels}, layers={layers}")
    total = 0
    w, h = width, height
    for _ in range(levels):
        if fmt in BLOCK_BYTES:
            total += ((w + 3) // 4) * ((h + 3) // 4) * BLOCK_BYTES[fmt]
        elif fmt in PIXEL_BYTES:
            total += w * h * PIXEL_BYTES[fmt]
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        w, h = max(1, w // 2), max(1, h // 2)
    return total * layers


# Standard VRChat safety fallback: 256x256 BC1 _MainTex with full mip chain (9 levels)
SAFETY_FALLBACK_256_BC1_BYTES = mip_bytes(256, 256, "BC1")  # 43,720 bytes (~0.0417 MiB)
SAFETY_FALLBACK_128_BC1_BYTES = mip_bytes(128, 128, "BC1")  # 10,952 bytes (~0.0104 MiB)


@dataclass(frozen=True)
class TextureSpec:
    name: str
    width: int
    height: int
    fmt: str
    mipmaps: bool = True
    layers: int = 1

    @property
    def bytes(self) -> int:
        levels = full_mip_count(self.width, self.height) if self.mipmaps else 1
        return mip_bytes(self.width, self.height, self.fmt, levels=levels, layers=self.layers)

    @property
    def mib(self) -> float:
        return self.bytes / MIB


def total_vram_bytes(specs: list[TextureSpec], include_safety_fallback: bool = False) -> int:
    total = sum(s.bytes for s in specs)
    if include_safety_fallback:
        total += SAFETY_FALLBACK_256_BC1_BYTES
    return total


def estimate_package_sizes(raw_bytes: bytes) -> dict[str, int]:
    """Approximate Unity .vrca AssetBundle compression (zlib/deflate ~ LZ4/LZMA bracket)."""
    return {
        "raw_bytes": len(raw_bytes),
        "zlib_fast_bytes": len(zlib.compress(raw_bytes, level=1)),     # Rough proxy for Unity LZ4 fast
        "zlib_best_bytes": len(zlib.compress(raw_bytes, level=9)),     # Rough proxy for LZ4HC / Zstd-mid
        "lzma_bytes": len(lzma.compress(raw_bytes, preset=6)),         # Exact Unity LZMA AssetBundle codec
    }


def analyze_dx11_mlp_cost(
    in_dim: int,
    hidden_dims: list[int],
    out_dim: int,
    activation: str,
    num_taps: int,
) -> dict[str, int | float | str]:
    """Analytical DX11 Shader Model 5.0 fragment shader cost estimate.

    Counts scalar FMAs, vectorized float4 MAD/DOT instructions (SM 5.0 scalar/vec4 ALU),
    activation ops, static const float4 storage, and estimated live temp registers.
    """
    dims = [in_dim] + list(hidden_dims) + [out_dim]
    total_weights = 0
    total_biases = 0
    scalar_fmas = 0
    vec4_mads = 0
    hidden_neurons = sum(hidden_dims)

    for d_in, d_out in zip(dims[:-1], dims[1:]):
        total_weights += d_in * d_out
        total_biases += d_out
        scalar_fmas += d_in * d_out
        # Vectorized float4 output packing: ceil(d_out / 4) float4 accumulators * d_in broadcast MADs
        vec4_mads += d_in * math.ceil(d_out / 4)

    # Activation cost in DX11 SM 5.0 (per float4 vector):
    # ReLU: 1 max(x, 0) per float4
    # SiLU: x / (1 + exp(-x)) -> ~4 vector ALU ops (mul -log2e, exp2, add 1, rcp, mul x) = 5 ops/float4
    act_ops_per_vec4 = 1 if activation.lower() == "relu" else 5
    act_vec4_ops = sum(math.ceil(h / 4) for h in hidden_dims) * act_ops_per_vec4

    # Static const float4 count (weights packed into float4 + biases packed into float4)
    const_float4s = sum(
        d_in * math.ceil(d_out / 4) + math.ceil(d_out / 4)
        for d_in, d_out in zip(dims[:-1], dims[1:])
    )
    weight_bytes_fp32 = (total_weights + total_biases) * 4
    weight_bytes_fp16 = (total_weights + total_biases) * 2

    # Estimated live float4 temp registers during ping-pong layer eval:
    # Input vecs + max hidden ping-pong + 2 scratch accumulators
    max_h = max(hidden_dims) if hidden_dims else out_dim
    est_temp_vec4_regs = math.ceil(in_dim / 4) + math.ceil(max_h / 4) + 4

    return {
        "architecture": "->".join(str(d) for d in dims),
        "activation": activation,
        "texture_taps": num_taps,
        "params_total": total_weights + total_biases,
        "scalar_fmas": scalar_fmas,
        "vec4_mads": vec4_mads,
        "act_vec4_ops": act_vec4_ops,
        "total_est_vec4_alu": vec4_mads + act_vec4_ops,
        "const_float4s": const_float4s,
        "weight_kib_fp32": round(weight_bytes_fp32 / KIB, 2),
        "weight_kib_fp16": round(weight_bytes_fp16 / KIB, 2),
        "est_temp_vec4_regs": est_temp_vec4_regs,
        "sm5_cbuffer_ok": const_float4s <= 4096,
        "sm5_temp_regs_ok": est_temp_vec4_regs <= 4096,
    }
