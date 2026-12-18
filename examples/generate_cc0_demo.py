#!/usr/bin/env python3
"""Generate a 100% CC0 / procedural 8-variant UV-aligned garment stress dataset.

Works completely offline using deterministic procedural twill weave + brushed metal
grain, or optionally blends Poly Haven CC0 denim_fabric / metal_plate scans when
--polyhaven-dir is provided.

Designed to exercise the hardest real-world PC VRChat multi-variant cases:
  - Pure black cloth with sharp bright white motifs (extreme ReLU/gamma shimmer stress)
  - Inverted light cloth with dark motifs (anti-correlated pair)
  - High-frequency camo, distressed grunge, ombre fades, and fine monochrome graphics
  - Realistic multi-island UV layout (~64% coverage) with seams and metallic hardware

Zero copyrighted or third-party avatar assets are used or referenced.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _star_polygon(cx: float, cy: float, r_out: float, r_in: float, rot: float = 0.0) -> list[tuple[float, float]]:
    pts = []
    for i in range(10):
        ang = rot + i * math.pi / 5.0 - math.pi / 2.0
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _fbm_noise(size: int, seed: int, octaves: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for oct_i in range(octaves):
        grid = max(8, (size // 128) * (2 ** oct_i))
        coarse = rng.random((grid, grid), dtype=np.float32)
        up = np.asarray(
            Image.fromarray((coarse * 255).astype(np.uint8), mode="L").resize(
                (size, size), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        ) / 255.0
        acc += amp * up
        norm += amp
        amp *= 0.52
    return np.clip(acc / norm, 0.0, 1.0)


def _procedural_twill_weave(size: int, seed: int = 123) -> np.ndarray:
    """Synthesize a high-frequency diagonal denim twill + slub luminance field around 1.0."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    freq = 2.0 * math.pi / 6.0
    # 2x1 diagonal twill ribs + cross-thread weave
    twill = 0.5 + 0.5 * np.sin((x + y * 1.5) * freq)
    warp = 0.5 + 0.5 * np.sin(x * (2.0 * math.pi / 4.0))
    weft = 0.5 + 0.5 * np.sin(y * (2.0 * math.pi / 4.0))
    slub = _fbm_noise(size, seed=seed, octaves=4)
    rng = np.random.default_rng(seed + 1)
    grain = rng.normal(0.0, 0.04, size=(size, size)).astype(np.float32)
    weave = 1.0 + 0.14 * (twill - 0.5) + 0.08 * (warp * weft - 0.25) + 0.16 * (slub - 0.5) + grain
    return np.clip(weave, 0.55, 1.45)[..., None]


def _procedural_brushed_metal(size: int, seed: int = 456) -> np.ndarray:
    """Synthesize a brushed cool-steel metallic texture in [0, 1]."""
    rng = np.random.default_rng(seed)
    streaks = rng.normal(0.0, 0.07, size=(size, max(8, size // 32))).astype(np.float32)
    streaks_up = np.asarray(
        Image.fromarray(np.clip((streaks + 0.5) * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
            (size, size), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0 - 0.5
    base = 0.62 + 0.22 * (_fbm_noise(size, seed=seed + 2, octaves=4) - 0.5) + streaks_up
    rgb = np.stack([base * 0.94, base * 0.97, base * 1.04], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def build_uv_mask(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (uv_mask_bool, hardware_mask_f32, seam_mask_f32) with ~64% UV coverage."""
    s = size / 2048.0
    def sc(v: float) -> int:
        return int(round(v * s))

    mask_im = Image.new("L", (size, size), 0)
    hw_im = Image.new("L", (size, size), 0)
    seam_im = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(mask_im)
    dh = ImageDraw.Draw(hw_im)
    ds = ImageDraw.Draw(seam_im)

    islands = [
        (48, 48, 480, 1780),
        (530, 48, 962, 1780),
        (1030, 48, 1462, 1780),
        (1512, 48, 1944, 1780),
        (48, 1820, 1340, 2000),
        (1390, 1820, 1660, 2000),
        (1700, 1820, 1970, 2000),
    ]
    for x0, y0, x1, y1 in islands:
        dm.rounded_rectangle((sc(x0), sc(y0), sc(x1), sc(y1)), radius=max(2, sc(28)), fill=255)
        ds.rounded_rectangle(
            (sc(x0 + 14), sc(y0 + 14), sc(x1 - 14), sc(y1 - 14)),
            radius=max(2, sc(20)), outline=255, width=max(1, sc(4)),
        )
        ds.rounded_rectangle(
            (sc(x0 + 26), sc(y0 + 26), sc(x1 - 26), sc(y1 - 26)),
            radius=max(2, sc(16)), outline=180, width=max(1, sc(2)),
        )

    for x0 in (48, 530, 1030, 1512):
        dh.rectangle((sc(x0 + 55), sc(280), sc(x0 + 365), sc(314)), fill=255)
        for tx in range(x0 + 62, x0 + 360, 12):
            dh.rectangle((sc(tx), sc(286), sc(tx + 5), sc(308)), fill=140)
        dh.rectangle((sc(x0 + 195), sc(1320), sc(x0 + 229), sc(1735)), fill=255)
        for ty in range(1328, 1730, 12):
            dh.rectangle((sc(x0 + 201), sc(ty), sc(x0 + 223), sc(ty + 5)), fill=140)
        for rx, ry in [(x0 + 52, 276), (x0 + 368, 276), (x0 + 52, 520), (x0 + 368, 520)]:
            dh.ellipse((sc(rx - 12), sc(ry - 12), sc(rx + 12), sc(ry + 12)), fill=255)

    return (
        np.asarray(mask_im) > 127,
        np.asarray(hw_im, dtype=np.float32) / 255.0,
        np.asarray(seam_im, dtype=np.float32) / 255.0,
    )


def make_star_mask(size: int, seed: int, count: int = 92) -> np.ndarray:
    s = size / 2048.0
    rng = np.random.default_rng(seed)
    im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(im)
    for _ in range(count):
        cx = float(rng.uniform(70 * s, size - 70 * s))
        cy = float(rng.uniform(70 * s, 1760 * s))
        r_out = float(rng.uniform(28 * s, 66 * s))
        r_in = r_out * float(rng.uniform(0.38, 0.46))
        rot = float(rng.uniform(0, 2 * math.pi))
        draw.polygon(_star_polygon(cx, cy, r_out, r_in, rot), fill=255)
    return np.asarray(im, dtype=np.float32) / 255.0


def make_graphic_mask(size: int) -> np.ndarray:
    """Thin high-contrast stripes, crosshairs, and crisp monochrome shapes."""
    s = size / 2048.0
    def sc(v: float) -> int:
        return int(round(v * s))

    im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(im)
    for x0 in (48, 530, 1030, 1512):
        for k in range(8):
            y = 580 + k * 34
            draw.polygon(
                [(sc(x0 + 25), sc(y)), (sc(x0 + 405), sc(y - 55)),
                 (sc(x0 + 405), sc(y - 40)), (sc(x0 + 25), sc(y + 15))],
                fill=255,
            )
        for cy in (960, 1140):
            draw.rectangle((sc(x0 + 60), sc(cy - 48), sc(x0 + 370), sc(cy + 48)), outline=255, width=max(1, sc(5)))
            draw.line((sc(x0 + 80), sc(cy), sc(x0 + 350), sc(cy)), fill=255, width=max(1, sc(3)))
            draw.line((sc(x0 + 215), sc(cy - 38), sc(x0 + 215), sc(cy + 38)), fill=255, width=max(1, sc(3)))
            for bx in range(x0 + 95, x0 + 335, 16):
                w = 3 if ((bx // 16) % 3 == 0) else 6
                draw.rectangle((sc(bx), sc(cy - 28), sc(bx + w), sc(cy + 28)), fill=255)
    return np.asarray(im, dtype=np.float32) / 255.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a 100% CC0 / procedural 8-variant garment dataset")
    ap.add_argument("--output-dir", default="demo_data/cc0_garment_8var", help="Output folder for PNGs + uv_mask.png")
    ap.add_argument("--size", type=int, default=2048, choices=[512, 1024, 2048], help="Square texture resolution")
    ap.add_argument("--polyhaven-dir", default=None, help="Optional folder with Poly Haven CC0 denim_fabric/ & metal_plate/")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = args.size

    if args.polyhaven_dir and (Path(args.polyhaven_dir) / "denim_fabric" / "albedo_2k.png").exists():
        ph = Path(args.polyhaven_dir)
        denim = np.asarray(
            Image.open(ph / "denim_fabric" / "albedo_2k.png").convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        metal = np.asarray(
            Image.open(ph / "metal_plate" / "albedo_2k.png").convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        denim_lum = 0.299 * denim[..., 0] + 0.587 * denim[..., 1] + 0.114 * denim[..., 2]
        weave = np.clip(denim_lum / max(float(denim_lum.mean()), 1e-4), 0.55, 1.45)[..., None]
        hw_rgb = np.clip(metal * 1.25 + 0.22, 0.0, 1.0)
        source_mode = "polyhaven_cc0"
    else:
        weave = _procedural_twill_weave(size)
        hw_rgb = _procedural_brushed_metal(size)
        source_mode = "procedural_cc0"

    uv_mask, hw_mask, seam_mask = build_uv_mask(size)
    stars = make_star_mask(size, seed=707, count=92)
    camo_n = _fbm_noise(size, seed=909, octaves=5)
    grunge_n = _fbm_noise(size, seed=1010, octaves=6)
    graphics = make_graphic_mask(size)
    y_grad = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]

    def compose(base_rgb: np.ndarray, seam_tint: tuple[float, float, float]) -> np.ndarray:
        img = np.clip(base_rgb, 0.0, 1.0)
        st = seam_mask[..., None] * 0.45
        img = img * (1.0 - st) + np.array(seam_tint, dtype=np.float32) * st
        hm = hw_mask[..., None]
        img = img * (1.0 - hm) + hw_rgb * hm
        img = np.where(uv_mask[..., None], img, 0.0)
        return np.clip(img, 0.0, 1.0)

    v0_base = np.full((size, size, 3), [0.89, 0.89, 0.91], dtype=np.float32) * (0.85 + 0.15 * weave)
    v0_base = v0_base * (1.0 - stars[..., None]) + np.array([0.07, 0.07, 0.08], dtype=np.float32) * stars[..., None]

    v1_base = np.full((size, size, 3), [0.015, 0.015, 0.018], dtype=np.float32) * (0.75 + 0.25 * weave)
    v1_base = v1_base * (1.0 - stars[..., None]) + np.array([0.96, 0.96, 0.98], dtype=np.float32) * (0.92 + 0.08 * weave) * stars[..., None]

    v2_base = np.full((size, size, 3), [0.34, 0.035, 0.045], dtype=np.float32) * (0.78 + 0.22 * weave)

    c_hi = (camo_n > 0.56).astype(np.float32)[..., None]
    c_mid = ((camo_n > 0.40) & (camo_n <= 0.56)).astype(np.float32)[..., None]
    c_lo = (camo_n <= 0.40).astype(np.float32)[..., None]
    v3_base = (c_hi * np.array([0.92, 0.93, 0.95]) + c_mid * np.array([0.62, 0.64, 0.68]) + c_lo * np.array([0.30, 0.32, 0.36])) * (0.82 + 0.18 * weave)

    g_w = np.clip((grunge_n - 0.48) * 6.5, 0.0, 1.0)[..., None]
    v4_base = (np.array([0.02, 0.02, 0.025]) * (1.0 - g_w) + np.array([0.92, 0.91, 0.90]) * g_w) * (0.80 + 0.20 * weave)

    v5_base = np.full((size, size, 3), [0.21, 0.025, 0.035], dtype=np.float32) * (0.78 + 0.22 * weave)

    ombre = np.clip(1.0 - (y_grad - 0.20) * 1.45, 0.0, 1.0)
    v6_base = (0.02 + 0.86 * ombre) * np.ones((size, size, 3), dtype=np.float32) * (0.80 + 0.20 * weave)
    v6_base = v6_base * (0.85 + 0.25 * (camo_n[..., None] - 0.5))

    v7_base = np.full((size, size, 3), [0.025, 0.025, 0.030], dtype=np.float32) * (0.78 + 0.22 * weave)
    v7_base = v7_base * (1.0 - graphics[..., None]) + np.array([0.95, 0.95, 0.97], dtype=np.float32) * graphics[..., None]

    variants = [
        ("v0_white_stars", compose(v0_base, (0.55, 0.55, 0.58))),
        ("v1_black_stars", compose(v1_base, (0.20, 0.20, 0.22))),
        ("v2_crimson_twill", compose(v2_base, (0.48, 0.12, 0.14))),
        ("v3_arctic_camo", compose(v3_base, (0.45, 0.46, 0.48))),
        ("v4_obsidian_grunge", compose(v4_base, (0.30, 0.30, 0.32))),
        ("v5_oxblood_dark", compose(v5_base, (0.32, 0.08, 0.10))),
        ("v6_ombre_fade", compose(v6_base, (0.40, 0.40, 0.42))),
        ("v7_mono_graphics", compose(v7_base, (0.25, 0.25, 0.28))),
    ]

    meta = {"size": size, "source": source_mode, "uv_coverage": float(uv_mask.mean()), "variants": []}
    Image.fromarray((uv_mask.astype(np.uint8) * 255), mode="L").save(out_dir / "uv_mask.png")
    for name, arr in variants:
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_dir / f"{name}.png")
        meta["variants"].append(name)

    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Generated {len(variants)} {size}x{size} {source_mode} variants (UV coverage {meta['uv_coverage']*100:.1f}%) -> {out_dir}")


if __name__ == "__main__":
    main()
