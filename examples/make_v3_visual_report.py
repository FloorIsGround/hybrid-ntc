#!/usr/bin/env python3
"""Generate publication-ready 100% CC0 comparison visuals for V3 Per-Tile Bilinear BC5 NTC.

Produces:
  1. docs/media/v3_pareto_and_gpu.png
       Two-panel summary chart:
       (Left)  Rate-Distortion Pareto vs. Lossless 2K PNG on CC0 8-variant 2048^2 outfits
               (showing V3 Per-Tile BC5 beating V2 BC1+MLP by +14..20 dB and matching/beating
               Native 2K BC7 at 1.6x-2.3x less VRAM).
       (Right) Hardware RTX 4070 Ti DX11 ps_5_0 ForwardBase PBR Frame Time (25% VR stereo)
               comparing Native 2K BC7, V3 D=4/6/8 (0.049-0.059 ms, 2.7x-3.2x faster than
               V2 MLP, <0.55% of a 90 Hz frame).

  2. docs/media/v3_closeup_bc7_parity.png
       Real side-by-side 100% CC0 close-up crops + 8x amplified error maps comparing
       Lossless 2K PNG, Native 2K BC1 (21.3 MiB), V2 BC1+MLP (10.4 MiB),
       V3 Per-Tile BC5 D=6 2-Mip (18.5 MiB), and Native 2K BC7 (42.7 MiB).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vrc_bc5_ntc as v3
import vrc_hybrid_ntc as v2


def _error_heatmap(err_rgb: np.ndarray, gain: float = 8.0) -> np.ndarray:
    """Convert absolute RGB error [0..255] into a crisp inferno heatmap."""
    mag = np.clip(np.abs(err_rgb).max(axis=-1) * gain / 255.0, 0.0, 1.0)
    cmap = plt.get_cmap("inferno")
    return (cmap(mag)[..., :3] * 255.0).astype(np.uint8)


def _psnr_crop(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-9 else 10.0 * np.log10((255.0 ** 2) / mse)


def _mae_crop(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred.astype(np.float64) - gt.astype(np.float64))))


def render_pareto_and_gpu_chart(out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#303647",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=170)
    fig.patch.set_facecolor("#0f1219")
    for ax in (ax1, ax2):
        ax.set_facecolor("#151a24")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(True, linestyle="--", alpha=0.22, color="#94a3b8")

    # --- Panel 1: Rate-Distortion Pareto vs Lossless 2K PNG (CC0 8-variant 2048^2) ---
    # Native baselines
    ax1.axhline(48.35, color="#38bdf8", linestyle="--", linewidth=1.3, alpha=0.65)
    ax1.text(44.2, 47.4, "2K BC7 Techwear (48.4 dB @ 42.7 MiB)", color="#38bdf8",
             fontsize=8.1, ha="right", va="top", alpha=0.9)
    ax1.axhline(53.08, color="#c084fc", linestyle="--", linewidth=1.3, alpha=0.65)
    ax1.text(4.0, 53.6, "2K BC7 Shimmer-Stress (53.1 dB @ 42.7 MiB)", color="#c084fc",
             fontsize=8.1, ha="left", va="bottom", alpha=0.92)

    # Native BC points
    bc_tech = [(5.33, 25.47), (21.33, 32.66), (42.67, 48.35)]
    bc_stress = [(5.33, 26.38), (21.33, 35.73), (42.67, 53.08)]
    ax1.scatter([p[0] for p in bc_tech], [p[1] for p in bc_tech], s=58, marker="s",
                color="#94a3b8", edgecolor="#0f1219", linewidth=0.9, zorder=4, label="Native 1K/2K BC1 & 2K BC7")
    ax1.scatter([p[0] for p in bc_stress], [p[1] for p in bc_stress], s=58, marker="s",
                color="#94a3b8", edgecolor="#0f1219", linewidth=0.9, zorder=4)
    ax1.annotate("1K BC1", (5.33, 25.47), xytext=(6.8, 25.0), color="#94a3b8", fontsize=8.3)
    ax1.annotate("2K BC1\n(32.7–35.7 dB)", (21.33, 34.2), xytext=(22.6, 33.0), color="#94a3b8", fontsize=8.3)
    ax1.annotate("2K BC7", (42.67, 50.8), xytext=(40.8, 50.2), color="#cbd5e1", fontsize=8.1, ha="center")

    # V2 Hybrid BC1+MLP points
    v2_pts = [(8.03, 31.93), (10.38, 34.89)]
    ax1.scatter([p[0] for p in v2_pts], [p[1] for p in v2_pts], s=78, marker="^",
                color="#f43f5e", edgecolor="#0f1219", linewidth=0.9, zorder=5, label="V2 Hybrid BC1 + MLP")
    ax1.annotate("V2 BC1+MLP\n(31.9–34.9 dB)", (10.38, 34.89), xytext=(6.2, 37.3),
                 color="#fda4af", fontsize=8.4, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#f43f5e", lw=1.0))

    # V3 Techwear (case_b1_wardrobe_8variants)
    v3_tech = [(18.96, 50.81), (23.09, 52.82), (27.00, 54.35), (31.30, 55.40)]
    ax1.plot([p[0] for p in v3_tech], [p[1] for p in v3_tech], "-o", color="#22c55e",
             linewidth=2.2, markersize=7.5, markeredgecolor="#0f1219", zorder=6,
             label="V3 Per-Tile BC5 — Techwear 8-Var (Beats BC7!)")
    ax1.annotate("D=4 (50.8 dB)", (18.96, 50.81), xytext=(7.2, 50.2), color="#86efac",
                 fontsize=8.2, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#22c55e", lw=0.9))
    ax1.annotate("D=8 (54.4 dB,\n99.2% ≤1/255)", (27.00, 54.35), xytext=(22.0, 56.2),
                 color="#86efac", fontsize=8.1, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#22c55e", lw=0.9))

    # V3 Shimmer-Stress (cc0_shimmer_stress_8var)
    v3_stress = [(18.46, 49.16), (24.21, 50.60), (28.70, 52.60), (33.20, 53.98)]
    ax1.plot([p[0] for p in v3_stress], [p[1] for p in v3_stress], "-D", color="#3b82f6",
             linewidth=2.2, markersize=6.8, markeredgecolor="#0f1219", zorder=6,
             label="V3 Per-Tile BC5 — Shimmer-Stress 8-Var")
    ax1.annotate("2-Mip D=6\n(18.5 MiB, 49.2 dB)", (18.46, 49.16), xytext=(6.2, 43.2),
                 color="#93c5fd", fontsize=8.1, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#3b82f6", lw=0.9))
    ax1.annotate("D=10 (54.0 dB,\nbeats BC7!)", (33.20, 53.98), xytext=(35.8, 56.0),
                 color="#93c5fd", fontsize=8.1, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#3b82f6", lw=0.9))

    ax1.set_xlim(3, 45)
    ax1.set_ylim(23.5, 59.5)
    ax1.set_xlabel("Total VRChat Texture Memory — All 8× 2048² Variants (MiB)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Mip 0 PSNR vs. Lossless 2K PNG (dB)", fontsize=10, fontweight="bold")
    ax1.set_title("Quality vs. VRAM Pareto (CC0 8-Variant Outfits)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.2, facecolor="#0f1219", edgecolor="#303647", labelcolor="#e2e8f0")

    # --- Panel 2: RTX 4070 Ti Hardware DX11 ps_5_0 Timing (25% VR Stereo) ---
    labels = [
        "Native 2K BC7",
        "V3 1S D=4 (2×BC5)",
        "V3 1S D=6 (3×BC5)",
        "V3 1S D=6 (2-Mip)",
        "V3 1S D=8 (4×BC5)",
        "V3 2S Cascade",
        "V2 BC1 + MLP",
    ]
    m0 = [0.0307, 0.0492, 0.0543, 0.0594, 0.0584, 0.0696, 0.1577]
    m3 = [0.0307, 0.0328, 0.0358, 0.0358, 0.0338, 0.0358, 0.0348]
    notes = [
        "0.031 ms  (0.28% 90Hz)",
        "0.049 ms  (3.2× faster than V2!)",
        "0.054 ms  (2.9× faster, 0.49%)",
        "0.059 ms  (2.7× faster, 0.53%)",
        "0.058 ms  (2.7× faster, 0.53%)",
        "0.070 ms  (2.3× faster, 0.63%)",
        "0.158 ms  (V2 MLP baseline)",
    ]

    y = np.arange(len(labels))
    h = 0.36
    bar_colors = ["#64748b", "#22c55e", "#3b82f6", "#06b6d4", "#8b5cf6", "#f59e0b", "#f43f5e"]
    ax2.barh(y - h / 2, m0, height=h, color=bar_colors, edgecolor="#0f1219", label="Close Mip 0 (active decode)")
    ax2.barh(y + h / 2, m3, height=h, color="#334155", edgecolor="#0f1219", hatch="///", label="Far Mip 3.0 ([branch] bypass)")

    for i, (val, txt) in enumerate(zip(m0, notes)):
        ax2.text(val + 0.0035, i - h / 2, txt, va="center", ha="left",
                 fontsize=8.3, color="#f1f5f9", fontweight="bold" if i in (1, 2, 3) else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.255)
    ax2.set_xlabel("GPU Frame Time at 25% VR Coverage (ms) — 90 Hz Budget = 11.11 ms", fontsize=9.8, fontweight="bold")
    ax2.set_title("Hardware RTX 4070 Ti DX11 ps_5_0 Timing (Zero Spills)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=8.4, facecolor="#0f1219", edgecolor="#303647", labelcolor="#e2e8f0")

    fig.suptitle(
        "V3 Per-Tile Bilinear BC5 NTC — BC7-Class Quality at 2.7×–3.2× Lower GPU Cost (100% CC0)",
        fontsize=13.5, fontweight="bold", color="#f8fafc", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=170)
    plt.close(fig)
    print(f"[Saved] {out_path}")


@torch.no_grad()
def _decode_v3_crop(bundle_dir: Path, vi: int, x0: int, y0: int, cw: int) -> tuple[np.ndarray, float]:
    """Decode exact Mip-0 crop from a V3 bundle on CPU using real decoded BC5/BC7/RGBA32 bytes."""
    man = json.loads((bundle_dir / "v3_manifest.json").read_text())
    size = man["size"]
    D = man["channels"]
    n_bc5 = D // 2
    grid = man["grid"]
    flip_y = bool(man.get("flip_y", True))

    # Load BC5 latents (Mip 0)
    z_list = []
    for k in range(n_bc5):
        _, _, _, mips = v3.unpack_dds_dx10(bundle_dir / f"Lat{k}.dds")
        z_pair = v3.decode_bc5_level_rg_f32(mips[0], size)  # [H, W, 2]
        z_list.append(z_pair)
    z_full = np.concatenate(z_list, axis=-1)  # [H, W, D]

    # Load BC7 coarse Mip 0 for variant vi
    cs_info = man["coarse_slices"][vi]
    c_size = man["coarse_size"]
    _, _, _, c_mips = v3.unpack_dds_dx10(bundle_dir / "CoarseArray" / cs_info["file"])
    import texture2ddecoder
    bgra = np.frombuffer(texture2ddecoder.decode_bc7(c_mips[0], c_size, c_size), dtype=np.uint8).reshape(c_size, c_size, 4)
    c_srgb = bgra[..., [2, 1, 0]].astype(np.float32) / 255.0
    c_lin = v3.srgb_to_linear_t(torch.from_numpy(c_srgb)).permute(2, 0, 1).unsqueeze(0)  # [1,3,cs,cs]

    # Load BasisArray
    b_info = man["basis"]
    b_raw = (bundle_dir / b_info["file"]).read_bytes()
    n_slices = b_info["slices"]
    if b_info["format"] == "RGBA32":
        b_u8 = np.frombuffer(b_raw, dtype=np.uint8).reshape(n_slices, grid, grid, 4).astype(np.float32) / 255.0
        mul = np.array(b_info["mul"], dtype=np.float32)[:, None, None, :]
        bias = np.array(b_info["bias"], dtype=np.float32)[:, None, None, :]
        basis_all = b_u8 * mul + bias
    else:
        basis_all = np.frombuffer(b_raw, dtype=np.float16).reshape(n_slices, grid, grid, 4).astype(np.float32)

    b_var = torch.from_numpy(basis_all[vi * D : (vi + 1) * D]).permute(0, 3, 1, 2)  # [D, 4, g, g]

    # If bundle was flipped to Unity bottom-up, map top-down crop coords [y0..y0+cw) to bottom-up rows
    ys_td = np.arange(y0, y0 + cw)
    ys_u = (size - 1 - ys_td) if flip_y else ys_td
    xs_u = np.arange(x0, x0 + cw)

    # Sample coarse bilinearly in linear light at exact pixel centers
    u_norm = ((xs_u.astype(np.float32) + 0.5) / size) * 2.0 - 1.0
    v_norm = ((ys_u.astype(np.float32) + 0.5) / size) * 2.0 - 1.0
    gv, gu = np.meshgrid(v_norm, u_norm, indexing="ij")
    grid_t = torch.from_numpy(np.stack([gu, gv], axis=-1)).unsqueeze(0)  # [1, cw, cw, 2]

    base_lin = F.grid_sample(c_lin, grid_t, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
    base_srgb = v3.linear_to_srgb_t(base_lin).numpy()

    # Sample basis bilinearly (Clamp!)
    b_samp = F.grid_sample(b_var, grid_t.expand(D, -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=False)
    b_samp = b_samp.permute(2, 3, 0, 1).numpy()  # [cw, cw, D, 4]

    # Gather exact Mip 0 BC5 latents
    z_crop = z_full[np.ix_(ys_u, xs_u)] - 0.5  # [cw, cw, D]
    W_crop = b_samp[..., :3]                   # [cw, cw, D, 3]
    bias_crop = np.stack([b_samp[..., 0, 3], b_samp[..., 1, 3], b_samp[..., 2, 3]], axis=-1)
    res_crop = np.clip(np.einsum("hwdc,hwd->hwc", W_crop, z_crop) + bias_crop, -1.0, 1.0)
    out_srgb = np.clip(base_srgb + res_crop, 0.0, 1.0) * 255.0
    return out_srgb, float(man["vram_bytes"]["total_mib"])


@torch.no_grad()
def _decode_v2_crop(bundle_dir: Path, vi: int, x0: int, y0: int, cw: int) -> tuple[np.ndarray, float]:
    """Decode exact Mip-0 crop from a V2 BC1+MLP bundle on CPU."""
    dev = torch.device("cpu")
    ckpt = torch.load(bundle_dir / "decoder.pt", map_location="cpu", weights_only=True)
    dec = v2.ConditionedHybridDecoder(
        ckpt["n_var"], ckpt["width"], ckpt["mode"], ckpt.get("activation", "relu"), ckpt["curve"]
    ).to(dev)
    dec.load_state_dict(ckpt["state_dict"])
    dec.eval()
    lats = v2._load_real_latents(bundle_dir, ckpt["downscales"], dev)
    coarse = v2._load_real_coarse(bundle_dir, ckpt["names"], ckpt["coarse_size"], dev)
    man = json.loads((bundle_dir / "bundle_manifest.json").read_text())
    flip_y = bool(man.get("flip_y", False))

    ys_td = torch.arange(y0, y0 + cw)
    ys_u = (2047 - ys_td) if flip_y else ys_td
    yy, xx = torch.meshgrid(ys_u, torch.arange(x0, x0 + cw), indexing="ij")
    xy = torch.stack([(xx.float() + 0.5) / 2048.0, (yy.float() + 0.5) / 2048.0], -1).reshape(-1, 2)
    pred = v2.sample_hybrid_gpu_emulated(xy, 0.0, lats, dec, coarse, ckpt["split_mip"])[:, vi]
    return pred.reshape(cw, cw, 3).numpy() * 255.0, float(man["vram_bytes"]["total_mib"])


def render_closeup_bc7_parity(
    data_dir: Path,
    v2_dir: Path,
    v3_dir: Path,
    out_path: Path,
) -> None:
    pngs = sorted([p for p in data_dir.glob("*.png") if "mask" not in p.name.lower()])
    # Two dramatic 160x160 crops from CC0 cc0_shimmer_stress_8var:
    # 1. v1_black_stars (idx 1) — bright white star on pure black denim weave
    # 2. v7_mono_graphics (idx 7) — razor-thin monochrome stripes + micro geometric graphics
    crops = [
        ("v1_black_stars\n(Brass Zipper on Black Denim)", 1, 140, 210, 160),
        ("v7_mono_graphics\n(Thin Monochrome Graphics)", 7, 100, 900, 160),
    ]

    v2_man = json.loads((v2_dir / "bundle_manifest.json").read_text())
    v3_man = json.loads((v3_dir / "v3_manifest.json").read_text())
    cols = [
        "Lossless 2K PNG\n(170.7 MiB Ref)",
        "Native 2K BC1\n(21.33 MiB)",
        f"V2 BC1 + MLP\n({v2_man['vram_bytes']['total_mib']:.2f} MiB)",
        f"V3 Per-Tile BC5 D=6\n({v3_man['vram_bytes']['total_mib']:.2f} MiB, 2-Mip)",
        "Native 2K BC7\n(42.67 MiB)",
    ]

    fig, axes = plt.subplots(len(crops) * 2, len(cols), figsize=(15.0, 12.2), dpi=165)
    fig.patch.set_facecolor("#0f1219")

    for ci, (cname, vi, x0, y0, cw) in enumerate(crops):
        gt_full = np.asarray(Image.open(pngs[vi]).convert("RGB"), dtype=np.float32)
        gt_crop = gt_full[y0 : y0 + cw, x0 : x0 + cw]

        # Real DX11 Native 2K BC1 & Native 2K BC7 decoded crops (block-aligned on full 2K image)
        _, bc1_full = v3._encode_decode_bc1(gt_full / 255.0)
        bc1_crop = bc1_full[y0 : y0 + cw, x0 : x0 + cw] * 255.0
        _, bc7_full = v3._encode_decode_bc7(gt_full / 255.0, perceptual=False, uber_level=4, max_partitions=64)
        bc7_crop = bc7_full[y0 : y0 + cw, x0 : x0 + cw] * 255.0

        v2_crop, _ = _decode_v2_crop(v2_dir, vi, x0, y0, cw)
        v3_crop, _ = _decode_v3_crop(v3_dir, vi, x0, y0, cw)

        imgs = [gt_crop, bc1_crop, v2_crop, v3_crop, bc7_crop]
        r_img = ci * 2
        r_err = ci * 2 + 1

        for j, im in enumerate(imgs):
            ax_i = axes[r_img, j]
            ax_e = axes[r_err, j]
            ax_i.imshow(np.clip(im, 0, 255).astype(np.uint8), interpolation="nearest")
            ax_i.set_xticks([])
            ax_i.set_yticks([])
            for sp in ax_i.spines.values():
                sp.set_edgecolor("#22c55e" if j == 3 else "#303647")
                sp.set_linewidth(2.2 if j == 3 else 0.9)

            if ci == 0:
                ax_i.set_title(cols[j], color="#86efac" if j == 3 else "#f8fafc",
                               fontsize=10.2, fontweight="bold", pad=8)
            if j == 0:
                ax_i.set_ylabel(cname, color="#e2e8f0", fontsize=9.5, fontweight="bold", labelpad=8)

            err_map = _error_heatmap(im - gt_crop, gain=8.0)
            ax_e.imshow(err_map, interpolation="nearest")
            ax_e.set_xticks([])
            ax_e.set_yticks([])
            for sp in ax_e.spines.values():
                sp.set_edgecolor("#22c55e" if j == 3 else "#303647")
                sp.set_linewidth(2.2 if j == 3 else 0.9)

            if j == 0:
                ax_e.set_ylabel("8× Error vs. PNG\n(Black = Exact)", color="#f59e0b",
                                fontsize=9.0, fontweight="bold", labelpad=8)
                ax_e.set_xlabel("Reference (0.00 MAE)", color="#94a3b8", fontsize=8.8)
            else:
                psnr = _psnr_crop(im, gt_crop)
                mae = _mae_crop(im, gt_crop)
                ax_e.set_xlabel(f"Crop: {psnr:.2f} dB  |  MAE {mae:.2f}",
                                color="#86efac" if j == 3 else "#cbd5e1",
                                fontsize=8.8, fontweight="bold" if j == 3 else "normal")

    fig.suptitle(
        "100% CC0 Close-Up Detail & 8× Error vs. Lossless 2K PNG — V3 Per-Tile BC5 vs. BC1, V2 MLP & Native BC7",
        fontsize=12.8, fontweight="bold", color="#f8fafc", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=165)
    plt.close(fig)
    print(f"[Saved] {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate CC0 visual comparison charts for V3 Per-Tile BC5 NTC")
    ap.add_argument("--data-dir", type=Path, default=None, help="Path to CC0 cc0_shimmer_stress_8var dataset")
    ap.add_argument("--v2-bundle", type=Path, default=None, help="Path to V2 BC1+MLP bundle on the same dataset")
    ap.add_argument("--v3-bundle", type=Path, default=None, help="Path to V3 Per-Tile BC5 bundle on the same dataset")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "media")
    args = ap.parse_args()

    render_pareto_and_gpu_chart(args.out_dir / "v3_pareto_and_gpu.png")
    if args.data_dir and args.v2_bundle and args.v3_bundle:
        render_closeup_bc7_parity(
            args.data_dir, args.v2_bundle, args.v3_bundle,
            args.out_dir / "v3_closeup_bc7_parity.png",
        )


if __name__ == "__main__":
    main()
