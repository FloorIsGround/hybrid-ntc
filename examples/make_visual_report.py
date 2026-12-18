#!/usr/bin/env python3
"""Generate publication-ready CC0 comparison visuals for vrc_hybrid_ntc.py.

Produces:
  1. closeup_comparison.png  — Side-by-side 100% / 2x crops of the hardest motifs
                               (v1_black_stars & v7_mono_graphics) + 5x amplified error heatmaps
                               comparing Native 2K BC1, 1K BC1, Baseline Pure NTC, Laplacian 512px High,
                               and Laplacian 512px Ultra.
  2. shimmer_and_pareto.png  — 3-panel summary chart:
                               (a) Mip 0 Close-up PSNR vs VRChat Texture VRAM (Pareto frontier)
                               (b) Moving-Camera Reprojected Shimmer across Near / Transition / Far
                               (c) Per-Mip Error Curve (Mip 0..6): Baseline Collapse vs Hybrid Zero Floor.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vrc_hybrid_ntc as h


def _error_heatmap(err_rgb: np.ndarray, gain: float = 5.0) -> np.ndarray:
    """Convert absolute RGB error [0..255] into a crisp perceptually-readable inferno-like heatmap."""
    mag = np.clip(np.abs(err_rgb).max(axis=-1) * gain / 255.0, 0.0, 1.0)
    cmap = plt.get_cmap("inferno")
    return (cmap(mag)[..., :3] * 255.0).astype(np.uint8)


@torch.no_grad()
def render_crop_sheet(
    data_dir: Path,
    bundles: list[tuple[str, Path]],
    out_path: Path,
) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = h.load_source_pyramid(data_dir, None, dev, bc1_reference=True)
    ref_lin_mips = [h.srgb_to_linear_t(im.float() / 255.0) for im in src["images"]]
    ref_1k_mips = ref_lin_mips[1:]

    # Pick two dramatic 192x192 crops on the hardest motifs:
    # Crop 1: v1_black_stars (index 1) — bright white star on pure black denim + pocket zipper
    # Crop 2: v7_mono_graphics (index 7) — thin crisp white stripes + geometric barcode graphics
    crops = [
        ("v1_black_stars (Star + Zipper)", 1, 140, 210, 192),
        ("v7_mono_graphics (Thin Graphics)", 7, 100, 900, 192),
    ]

    # Load all bundle models
    loaded = []
    for label, bdir in bundles:
        ckpt = torch.load(bdir / "decoder.pt", map_location="cpu", weights_only=True)
        dec = h.ConditionedHybridDecoder(
            ckpt["n_var"], ckpt["width"], ckpt["mode"], ckpt.get("activation", "relu"), ckpt["curve"]
        ).to(dev)
        dec.load_state_dict(ckpt["state_dict"])
        dec.eval()
        lats = h._load_real_latents(bdir, ckpt["downscales"], dev)
        coarse = h._load_real_coarse(bdir, ckpt["names"], ckpt["coarse_size"], dev)
        man = json.loads((bdir / "bundle_manifest.json").read_text())
        loaded.append((label, man["vram_bytes"]["total_mib"], dec, lats, coarse, ckpt["split_mip"]))

    cols = ["Native 2K BC1\n(21.33 MiB)", "1K BC1 Control\n(5.33 MiB)"] + [
        f"{lbl}\n({vram:.2f} MiB)" for lbl, vram, *_ in loaded
    ]
    n_cols = len(cols)
    n_rows = len(crops) * 2  # image row + 5x error row per crop

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.9 * n_cols, 2.9 * n_rows), dpi=160)
    fig.patch.set_facecolor("#12151c")

    for ci, (cname, vi, x0, y0, cw) in enumerate(crops):
        yy, xx = torch.meshgrid(
            torch.arange(y0, y0 + cw, device=dev),
            torch.arange(x0, x0 + cw, device=dev),
            indexing="ij",
        )
        xy = torch.stack([(xx.float() + 0.5) / 2048.0, (yy.float() + 0.5) / 2048.0], -1).reshape(-1, 2)

        gt_rgb = src["images"][0][y0 : y0 + cw, x0 : x0 + cw, vi].cpu().numpy().astype(np.float32)
        c1k_rgb = (h.sample_reference_trilinear(xy, 0.0, ref_1k_mips)[:, vi].reshape(cw, cw, 3).cpu().numpy() * 255.0)

        imgs = [gt_rgb, c1k_rgb]
        for _, _, dec, lats, coarse, split in loaded:
            pred = h.sample_hybrid_gpu_emulated(xy, 0.0, lats, dec, coarse, split)[:, vi]
            imgs.append(pred.reshape(cw, cw, 3).cpu().numpy() * 255.0)

        r_img = ci * 2
        r_err = ci * 2 + 1
        for col_i, arr in enumerate(imgs):
            ax = axes[r_img, col_i]
            ax.imshow(np.clip(arr, 0, 255).astype(np.uint8), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#2c3445")
            if ci == 0:
                ax.set_title(cols[col_i], color="#e8eef8", fontsize=9.5, fontweight="bold", pad=6)
            if col_i == 0:
                ax.set_ylabel(cname, color="#cfd8e8", fontsize=8.5, fontweight="bold")

            ax_e = axes[r_err, col_i]
            err = arr - gt_rgb
            mae = float(np.abs(err).mean())
            psnr = float(-10.0 * math.log10(max(float(np.mean((err / 255.0) ** 2)), 1e-12))) if col_i > 0 else float("inf")
            ax_e.imshow(_error_heatmap(err, gain=5.0), interpolation="nearest")
            ax_e.set_xticks([]); ax_e.set_yticks([])
            for sp in ax_e.spines.values():
                sp.set_edgecolor("#2c3445")
            lbl_txt = "Reference (0.00 MAE)" if col_i == 0 else f"5x Err | {psnr:.1f} dB | MAE {mae:.2f}"
            ax_e.set_xlabel(lbl_txt, color="#f4c97a" if col_i > 0 else "#7ee787", fontsize=8.2, labelpad=3)
            if col_i == 0:
                ax_e.set_ylabel("5x Max-Ch Error", color="#f4a261", fontsize=8.2)

    fig.suptitle(
        "CC0 8-Variant Stress Benchmark: 2K Close-Up Detail & 5x Amplified Error Maps",
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


def render_summary_charts(reports: list[tuple[str, str, Path]], out_path: Path) -> None:
    """Render 3-panel quantitative proof chart across all key methods."""
    loaded = []
    for label, color, rpath in reports:
        loaded.append((label, color, json.loads(rpath.read_text())))

    plt.rcParams.update({
        "figure.facecolor": "#12151c",
        "axes.facecolor": "#181d27",
        "axes.edgecolor": "#333d52",
        "axes.labelcolor": "#dce4f2",
        "xtick.color": "#b7c3d8",
        "ytick.color": "#b7c3d8",
        "text.color": "#e8eef8",
        "grid.color": "#283042",
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)

    # Panel 1: Pareto Frontier — Mip 0 PSNR vs Total VRChat Texture VRAM
    c1k_psnr = loaded[-1][2]["ctrl_1k_mip0"]["psnr"]
    ax1.scatter([5.33], [c1k_psnr], s=110, marker="s", color="#94a3b8", zorder=5)
    ax1.annotate("1K BC1 Control\n(5.33 MiB, 26.7 dB)", (5.33, c1k_psnr), xytext=(10, -2), textcoords="offset points", fontsize=8, color="#cbd5e1")
    offsets = {
        "Pure Legacy\n(6.71 MiB)": (12, -22),
        "Lap 256px\nHigh (7.04)": (14, -8),
        "Lap 512px\nLow (4.92)": (-2, -28),
        "Lap 512px\nHigh (8.04)": (10, 10),
        "Lap 512px\nUltra (12.04)": (10, -4),
    }
    for label, color, r in loaded:
        vram = r["vram"]["total_mib"]
        psnr = r["mip_audit"][0]["center_psnr"]
        ax1.scatter([vram], [psnr], s=125, color=color, edgecolors="#ffffff", linewidths=0.9, zorder=6)
        short = label.replace("\n", " ")
        dx, dy = offsets.get(label, (8, 4))
        ax1.annotate(
            f"{short} • {psnr:.1f} dB",
            (vram, psnr),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, alpha=0.55, lw=0.8),
        )
    ax1.axvline(21.33, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.text(20.9, 27.5, "Native 2K BC1\n(21.33 MiB)", ha="right", fontsize=7.8, color="#94a3b8")
    ax1.set_xlim(3.0, 22.5)
    ax1.set_ylim(25.0, 44.5)
    ax1.set_xlabel("Total VRChat Texture Memory (MiB, incl. fallback)")
    ax1.set_ylabel("Mip 0 (2048²) Close-Up PSNR (dB)")
    ax1.set_title("A. Close-Up Quality vs. VRAM (8 Variants)", fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Moving-Camera Reprojected Shimmer (Transition & Far)
    labels_bar = [lbl for lbl, _, _ in loaded]
    x = np.arange(len(loaded))
    w = 0.36
    tran_vals = [r["motion_transition"]["reproj_mae"] for _, _, r in loaded]
    far_vals = [r["motion_far"]["reproj_mae"] for _, _, r in loaded]
    b1 = ax2.bar(x - w / 2, tran_vals, w, color="#38bdf8", label="Transition Zoom (Mip 1.85→3.85)")
    b2 = ax2.bar(x + w / 2, far_vals, w, color="#f97316", label="Far Zoom (Mip 4.0→5.0)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.3f}" if v < 0.1 else f"{v:.2f}",
                     ha="center", va="bottom", fontsize=7.2, color="#e8eef8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_bar, fontsize=7.5)
    ax2.set_ylabel("World-Space Reprojected Motion MAE (RGB levels)")
    ax2.set_title("B. Moving-Camera Shimmer (Lower = Better)", fontweight="bold", pad=8)
    ax2.legend(fontsize=8, frameon=True, facecolor="#12151c", edgecolor="#333d52")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel 3: Per-Mip Bilinear Midpoint Error Curve (Mip 0..6)
    mips = list(range(7))
    for label, color, r in loaded:
        vals = [row["bilerp_mae"] for row in r["mip_audit"][:7]]
        ax3.plot(mips, vals, marker="o", linewidth=2.2, color=color, label=label.replace("\n", " "))
    ax3.set_xticks(mips)
    ax3.set_xticklabels([f"M{m}\n({2048>>m})" for m in mips], fontsize=7.8)
    ax3.set_xlabel("Mip Level (Logical Resolution)")
    ax3.set_ylabel("Bilinear-Midpoint MAE (8-bit RGB levels)")
    ax3.set_title("C. Why Baseline Shimmers & How Hybrid Stops It", fontweight="bold", pad=8)
    ax3.legend(fontsize=7.6, frameon=True, facecolor="#12151c", edgecolor="#333d52")
    ax3.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        "VRC Hybrid Laplacian NTC — Controlled Quantitative Proof (CC0 8-Variant Stress Benchmark)",
        color="#ffffff",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    r1 = ROOT / "results/prototype_ablations"
    r2 = ROOT / "results/prototype_r2"
    r3 = ROOT / "results/prototype_r3"
    out_dir = ROOT / "results/prototype_final_visuals"

    bundles = [
        ("Pure Legacy NTC\n(Baseline)", r1 / "01_baseline_pure_legacy"),
        ("Laplacian 512px\nLow Preset", r2 / "r2_06_laplacian_512_low_w24_relu"),
        ("Laplacian 512px\nHigh Preset", r3 / "r3_01_stress_lap512_high_w24"),
        ("Laplacian 512px\nUltra Preset", r3 / "r3_02_stress_lap512_ultra_w32"),
    ]
    render_crop_sheet(ROOT / "data/cc0_shimmer_stress_8var", bundles, out_dir / "closeup_comparison.png")

    reports = [
        ("Pure Legacy\n(6.71 MiB)", "#ef4444", r1 / "01_baseline_pure_legacy/verification_report.json"),
        ("Lap 256px\nHigh (7.04)", "#f59e0b", r2 / "r2_04_laplacian_256_high_w24_relu/verification_report.json"),
        ("Lap 512px\nLow (4.92)", "#a78bfa", r2 / "r2_06_laplacian_512_low_w24_relu/verification_report.json"),
        ("Lap 512px\nHigh (8.04)", "#38bdf8", r3 / "r3_01_stress_lap512_high_w24/verification_report.json"),
        ("Lap 512px\nUltra (12.04)", "#22c55e", r3 / "r3_02_stress_lap512_ultra_w32/verification_report.json"),
    ]
    render_summary_charts(reports, out_dir / "shimmer_and_pareto.png")


if __name__ == "__main__":
    main()
