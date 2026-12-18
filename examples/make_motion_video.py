#!/usr/bin/env python3
"""Render crystal-clear side-by-side moving-camera comparison MP4 videos showing
what transition-seam and full-distance motion errors actually look like in practice.

Produces two ping-pong looping H.264 MP4s (top row = exact appearance, bottom row = 8x amplified error):
  1. transition_seam_motion.mp4  — Continuous zoom + subpixel pan across Mip 1.0 -> 2.5
                                   (straight through the 512px Laplacian transition seam).
  2. full_distance_sweep.mp4     — Continuous zoom + subpixel pan across Mip 0.5 -> 5.0
                                   (mirror close-up -> transition -> far distance).
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vrc_hybrid_ntc as h


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _heatmap(err_rgb: np.ndarray, gain: float = 8.0) -> np.ndarray:
    mag = np.clip(np.abs(err_rgb).max(axis=-1) * gain / 255.0, 0.0, 1.0)
    cmap = plt.get_cmap("inferno")
    return (cmap(mag)[..., :3] * 255.0).astype(np.uint8)


def _encode_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 20) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    H, W, _ = frames[0].shape
    # Ping-pong loop with brief pause at endpoints so viewer can track zoom-out and zoom-in cleanly
    seq = [frames[0]] * 6 + frames + [frames[-1]] * 8 + list(reversed(frames)) + [frames[0]] * 6
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "14",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in seq:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    ret = proc.wait()
    assert ret == 0, f"ffmpeg failed with exit code {ret}"
    print(f"Saved {out_mp4} ({len(seq)} frames @ {fps} fps, {W}x{H}, {out_mp4.stat().st_size/1024:.1f} KiB)")


@torch.no_grad()
def render_motion_video(
    out_mp4: Path,
    title: str,
    r_start: float,
    r_end: float,
    variant_idx: int,
    variant_label: str,
    n_steps: int,
    panel_px: int,
    display_px: int,
    data_dir: Path,
    legacy_dir: Path,
    hybrid_dir: Path,
    error_gain: float = 8.0,
) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = h.load_source_pyramid(data_dir, None, dev, bc1_reference=True)
    ref_lin = [h.srgb_to_linear_t(im.float() / 255.0) for im in src["images"]]
    ref_1k = ref_lin[1:]

    def load_bundle(bdir: Path):
        ck = torch.load(bdir / "decoder.pt", map_location="cpu", weights_only=True)
        dec = h.ConditionedHybridDecoder(
            ck["n_var"], ck["width"], ck["mode"], ck.get("activation", "relu"), ck["curve"]
        ).to(dev)
        dec.load_state_dict(ck["state_dict"])
        dec.eval()
        lats = h._load_real_latents(bdir, ck["downscales"], dev)
        coarse = h._load_real_coarse(bdir, ck["names"], ck["coarse_size"], dev)
        return dec, lats, coarse, ck["split_mip"]

    leg_dec, leg_lats, leg_coarse, leg_split = load_bundle(legacy_dir)
    hyb_dec, hyb_lats, hyb_coarse, hyb_split = load_bundle(hybrid_dir)

    yy, xx = torch.meshgrid(
        torch.arange(panel_px, device=dev),
        torch.arange(panel_px, device=dev),
        indexing="ij",
    )
    x_norm = (xx.float() + 0.5 - panel_px * 0.5) / (panel_px * 0.5)
    y_norm = (yy.float() + 0.5 - panel_px * 0.5) / (panel_px * 0.5)

    # Center camera on a rich UV patch containing stars, pocket zipper, and fabric seams!
    uv_cx0, uv_cy0 = 0.27, 0.25
    pan_total = 0.035

    col_titles = [
        "Native 2K BC1\n(21.33 MiB Ref)",
        "1K BC1 Control\n(5.33 MiB)",
        "Pure Legacy NTC\n(6.71 MiB Baseline)",
        "Laplacian 512px High\n(8.04 MiB Fixed)",
    ]
    n_cols = 4
    pad = 12
    hdr_h = 74
    sub_h = 34
    ftr_h = 30
    W = pad + n_cols * (display_px + pad)
    H = hdr_h + sub_h + display_px + ftr_h + display_px + ftr_h + pad
    # Ensure even dimensions for yuv420p
    W += W % 2
    H += H % 2

    f_title = _load_font(18)
    f_col = _load_font(13)
    f_stat = _load_font(12)
    f_badge = _load_font(13)

    frames: list[np.ndarray] = []
    for k in range(n_steps):
        t = k / max(n_steps - 1, 1)
        r = r_start * ((r_end / r_start) ** t)
        cx = uv_cx0 + pan_total * (t - 0.5)
        cy = uv_cy0 + (pan_total * 0.6) * (t - 0.5)
        u = (cx + x_norm * r) % 1.0
        v = (cy + y_norm * r) % 1.0
        du_dx = (2.0 * r) / panel_px
        lod = max(0.0, math.log2(du_dx * 2048.0))

        xy = torch.stack([u.reshape(-1), v.reshape(-1)], 1)
        ref = h.sample_reference_trilinear(xy, lod, ref_lin)[:, variant_idx].reshape(panel_px, panel_px, 3).cpu().numpy() * 255.0
        c1k = h.sample_reference_trilinear(xy, max(0.0, lod - 1.0), ref_1k)[:, variant_idx].reshape(panel_px, panel_px, 3).cpu().numpy() * 255.0
        leg = h.sample_hybrid_gpu_emulated(xy, lod, leg_lats, leg_dec, leg_coarse, leg_split)[:, variant_idx].reshape(panel_px, panel_px, 3).cpu().numpy() * 255.0
        hyb = h.sample_hybrid_gpu_emulated(xy, lod, hyb_lats, hyb_dec, hyb_coarse, hyb_split)[:, variant_idx].reshape(panel_px, panel_px, 3).cpu().numpy() * 255.0

        panels = [ref, c1k, leg, hyb]

        canvas = Image.new("RGB", (W, H), (18, 21, 28))
        draw = ImageDraw.Draw(canvas)

        # Title + live LOD indicator badge
        draw.text((pad, 10), f"{title}  •  {variant_label}", fill=(240, 245, 252), font=f_title)
        if lod < 1.0:
            phase_txt = f"LOD = Mip {lod:.2f}  |  Hybrid Mode: NEURAL MIP 0→1 (100% Detail)"
            phase_col = (56, 189, 248)
        elif lod < 2.0:
            fade_pct = (2.0 - lod) * 100.0
            phase_txt = f"LOD = Mip {lod:.2f}  |  Hybrid Mode: LINEAR BLEND ({fade_pct:4.0f}% Neural Mip1 + {100-fade_pct:4.0f}% Native 512px)"
            phase_col = (250, 204, 21)
        else:
            phase_txt = f"LOD = Mip {lod:.2f}  |  Hybrid Mode: NATIVE 512px BC1 FAST-PATH (0 MLP ALU, 0.000 Err)"
            phase_col = (74, 222, 128)
        draw.text((pad, 38), phase_txt, fill=phase_col, font=f_badge)

        # Progress bar for LOD on top-right
        bar_w = 240
        bar_x0 = W - pad - bar_w
        bar_y0 = 42
        draw.rectangle((bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + 10), fill=(36, 44, 58), outline=(70, 82, 102))
        fill_w = int(bar_w * t)
        draw.rectangle((bar_x0, bar_y0, bar_x0 + fill_w, bar_y0 + 10), fill=phase_col)

        y_top = hdr_h + sub_h
        y_err = y_top + display_px + ftr_h

        for ci, arr in enumerate(panels):
            x0 = pad + ci * (display_px + pad)
            # Column header
            for li, line in enumerate(col_titles[ci].split("\n")):
                draw.text((x0 + 4, hdr_h + li * 15), line, fill=(225, 232, 245), font=f_col)

            # Top row: exact rendered appearance (nearest-neighbor upscale so every pixel stays crisp)
            im_vis = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").resize(
                (display_px, display_px), Image.Resampling.NEAREST
            )
            canvas.paste(im_vis, (x0, y_top))
            draw.rectangle((x0 - 1, y_top - 1, x0 + display_px, y_top + display_px), outline=(54, 65, 86))

            # Bottom row: 8x amplified error heatmap
            err = arr - ref
            mae = float(np.abs(err).mean())
            peak = float(np.abs(err).max())
            im_err = Image.fromarray(_heatmap(err, gain=error_gain), mode="RGB").resize(
                (display_px, display_px), Image.Resampling.NEAREST
            )
            canvas.paste(im_err, (x0, y_err))
            draw.rectangle((x0 - 1, y_err - 1, x0 + display_px, y_err + display_px), outline=(54, 65, 86))

            # Row labels
            if ci == 0:
                draw.text((x0 + 4, y_top + display_px + 6), "Actual Appearance (top)  /  8x Error Map (below):", fill=(155, 170, 195), font=f_stat)
                draw.text((x0 + 4, y_err + display_px + 6), "Reference: 0.00 MAE | Peak 0", fill=(74, 222, 128), font=f_stat)
            else:
                col_stat = (74, 222, 128) if mae < 0.15 else ((250, 204, 21) if mae < 1.2 else (248, 113, 113))
                draw.text((x0 + 4, y_err + display_px + 6), f"MAE {mae:.2f} | Peak {peak:.0f} (8x map)", fill=col_stat, font=f_stat)

        frames.append(np.asarray(canvas))

    _encode_mp4(frames, out_mp4, fps=20)


def main() -> None:
    data_dir = ROOT / "data/cc0_shimmer_stress_8var"
    leg_dir = ROOT / "results/prototype_ablations/01_baseline_pure_legacy"
    hyb_dir = ROOT / "results/prototype_r4/r4_01_stress_lap512_high_clamped"
    out_dir = ROOT / "results/prototype_final_visuals"

    # Video 1: Microscope on the Transition Seam (Mip 1.0 -> 2.5 on v1_black_stars — hardest high-contrast motif!)
    # panel_px=256, r=0.125 -> du_dx=0.25/256 -> lod = log2(2.0) = 1.0!
    # r=0.354 -> du_dx=0.708/256 -> lod = log2(5.66) = 2.5!
    render_motion_video(
        out_mp4=out_dir / "transition_seam_motion.mp4",
        title="Transition Seam Microscope (Mip 1.0 → 2.5)",
        r_start=0.125,
        r_end=0.354,
        variant_idx=1,
        variant_label="v1_black_stars (Pure Black + White Stars + Zipper)",
        n_steps=48,
        panel_px=256,
        display_px=256,
        data_dir=data_dir,
        legacy_dir=leg_dir,
        hybrid_dir=hyb_dir,
        error_gain=8.0,
    )

    # Video 2: Full Distance Sweep (Mip 0.5 -> 5.0 on v7_mono_graphics — thin crisp white graphics!)
    # panel_px=256: r=0.0884 -> Mip 0.5; r=2.0 -> Mip 5.0!
    render_motion_video(
        out_mp4=out_dir / "full_distance_sweep.mp4",
        title="Full Distance Zoom + Pan (Mip 0.5 → 5.0)",
        r_start=0.0884,
        r_end=2.0,
        variant_idx=7,
        variant_label="v7_mono_graphics (Thin White Stripes & Graphics)",
        n_steps=64,
        panel_px=256,
        display_px=256,
        data_dir=data_dir,
        legacy_dir=leg_dir,
        hybrid_dir=hyb_dir,
        error_gain=8.0,
    )


if __name__ == "__main__":
    main()
