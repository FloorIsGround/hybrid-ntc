"""Production-grade BC1/BC5/BC7 baseline encoder/decoder using etcpak + texture2ddecoder.

Uses high-quality BC7 parameters (uber_level=4, max_partitions=64) so baselines
match Unity's High Quality BC7 compression rather than handicapping the control.
"""

from __future__ import annotations

import numpy as np
import etcpak
import texture2ddecoder
from PIL import Image


def _to_rgba_u8(arr_f32: np.ndarray) -> np.ndarray:
    """Convert HxWxC float32 [0,1] into contiguous HxWx4 uint8 RGBA."""
    h, w, c = arr_f32.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    u8 = np.clip(np.round(arr_f32 * 255.0), 0, 255).astype(np.uint8)
    out[..., : min(c, 4)] = u8[..., : min(c, 4)]
    if c < 4:
        out[..., 3] = 255
    return np.ascontiguousarray(out)


def _bgra_bytes_to_rgba_f32(raw: bytes, h: int, w: int) -> np.ndarray:
    bgra = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)
    rgba = bgra[..., [2, 1, 0, 3]]
    return rgba.astype(np.float32) / 255.0


def encode_decode_bc1(arr_f32: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Encode RGB [0,1] to BC1 (DXT1) and decode back to RGB float32 [0,1]."""
    h, w = arr_f32.shape[:2]
    rgba = _to_rgba_u8(arr_f32)
    encoded = etcpak.compress_bc1(rgba.tobytes(), w, h)
    decoded = _bgra_bytes_to_rgba_f32(texture2ddecoder.decode_bc1(encoded, w, h), h, w)
    return encoded, decoded[..., :3]


def encode_decode_bc5(xy_f32: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Encode 2-channel Normal XY [0,1] to BC5 and decode back to XY float32 [0,1]."""
    h, w = xy_f32.shape[:2]
    rgba = _to_rgba_u8(xy_f32)
    encoded = etcpak.compress_bc5(rgba.tobytes(), w, h)
    decoded = _bgra_bytes_to_rgba_f32(texture2ddecoder.decode_bc5(encoded, w, h), h, w)
    return encoded, decoded[..., :2]


def encode_decode_bc7(
    arr_f32: np.ndarray,
    *,
    perceptual: bool = False,
    uber_level: int = 4,
    max_partitions: int = 64,
) -> tuple[bytes, np.ndarray]:
    """Encode RGB or RGBA [0,1] to high-quality BC7 and decode back to float32 [0,1]."""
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


def resize_f32(arr_f32: np.ndarray, target_size: int, resample: Image.Resampling) -> np.ndarray:
    """Resize HxWxC float32 [0,1] image cleanly using Pillow per-channel or RGB/RGBA."""
    h, w, c = arr_f32.shape
    if (h, w) == (target_size, target_size):
        return arr_f32.copy()
    if c in (3, 4):
        mode = "RGB" if c == 3 else "RGBA"
        u8 = np.clip(np.round(arr_f32 * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode=mode).resize((target_size, target_size), resample)
        return np.asarray(im, dtype=np.float32) / 255.0
    chans = []
    for i in range(c):
        u8 = np.clip(np.round(arr_f32[..., i] * 255.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="L").resize((target_size, target_size), resample)
        chans.append(np.asarray(im, dtype=np.float32) / 255.0)
    return np.stack(chans, axis=-1)


def encode_decode_downscaled(
    arr_f32: np.ndarray,
    fmt: str,
    downscale: int,
    *,
    perceptual: bool = False,
) -> tuple[bytes, np.ndarray]:
    """Encode at (H/downscale, W/downscale) in BC1/BC5/BC7, then bilinearly upscale to full res.

    Models what a real GPU does when sampling a half-res or quarter-res BC texture!
    """
    h, w = arr_f32.shape[:2]
    if downscale > 1:
        small = resize_f32(arr_f32, h // downscale, Image.Resampling.LANCZOS)
    else:
        small = arr_f32

    if fmt == "BC1":
        raw, dec = encode_decode_bc1(small)
    elif fmt == "BC5":
        raw, dec = encode_decode_bc5(small)
    elif fmt == "BC7":
        raw, dec = encode_decode_bc7(small, perceptual=perceptual)
    else:
        raise ValueError(f"Unsupported fmt: {fmt}")

    if downscale > 1:
        dec = resize_f32(dec, h, Image.Resampling.BILINEAR)
    return raw, dec


def build_mip_chain_bytes(arr_f32: np.ndarray, fmt: str, downscale: int = 1, perceptual: bool = False) -> bytes:
    """Build full compressed mip chain bytes (down to 1x1) for accurate .vrca package size tests."""
    h = arr_f32.shape[0] // downscale
    cur = resize_f32(arr_f32, h, Image.Resampling.LANCZOS) if downscale > 1 else arr_f32
    chunks = []
    s = h
    while s >= 1:
        # Pad tiny <4x4 mips to 4x4 for BC block encoder
        if s < 4:
            pad = np.zeros((4, 4, cur.shape[2]), dtype=np.float32)
            pad[:s, :s] = cur
            tile = pad
        else:
            tile = cur
        if fmt == "BC1":
            raw, _ = encode_decode_bc1(tile)
        elif fmt == "BC5":
            raw, _ = encode_decode_bc5(tile)
        elif fmt == "BC7":
            raw, _ = encode_decode_bc7(tile, perceptual=perceptual, uber_level=1, max_partitions=16)
        else:
            raise ValueError(fmt)
        chunks.append(raw)
        if s == 1:
            break
        s = max(1, s // 2)
        cur = resize_f32(cur, s, Image.Resampling.BOX)
    return b"".join(chunks)


def compute_psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((gt.astype(np.float64) - pred.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return -10.0 * np.log10(mse)


def compute_normal_angular_error_deg(gt_xy: np.ndarray, pred_xy: np.ndarray) -> float:
    """Mean angular error (degrees) of reconstructed unit tangent-space normals."""
    def xy_to_xyz(xy: np.ndarray) -> np.ndarray:
        nx = xy[..., 0] * 2.0 - 1.0
        ny = xy[..., 1] * 2.0 - 1.0
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 1e-6, 1.0))
        v = np.stack([nx, ny, nz], axis=-1)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    v1 = xy_to_xyz(gt_xy.astype(np.float64))
    v2 = xy_to_xyz(pred_xy.astype(np.float64))
    dot = np.clip(np.sum(v1 * v2, axis=-1), -1.0, 1.0)
    return float(np.mean(np.degrees(np.arccos(dot))))


def compute_ssim(gt: np.ndarray, pred: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    # Compute SSIM across channels (2D spatial)
    if gt.ndim == 2 or gt.shape[2] == 1:
        g = gt.squeeze()
        p = pred.squeeze()
        return float(ssim(g, p, data_range=1.0))
    return float(ssim(gt, pred, data_range=1.0, channel_axis=-1))
