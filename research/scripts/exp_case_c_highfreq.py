"""Case C Experiment: Sharp High-Frequency Boundary Stress Test (2048x2048 RGBA).

Evaluates per-quadrant quality across:
  Q1 (TL): Anime Eye & 1-3px Thin Eyelashes
  Q2 (TR): Crisp Micro-Typography (11-52px) & 1-4px Barcode
  Q3 (BL): Sharp Alpha-Cutout Lace / Fishnet Mesh (RGB + Binary Alpha)
  Q4 (BR): Smooth Skin / Blush Shading (Low-Frequency Control)

Establishes a concrete quantitative Hybrid Rule for VRChat avatars: what MUST stay
BC7 / packed tiles vs. what genuinely wins under Neural Texture Compression.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.bc_baselines import compute_psnr, compute_ssim, encode_decode_downscaled
from src.ntc_models import DiffBC1Pyramid, DiffQuantPyramid, NeuralTextureCodec
from src.vrc_budget import MIB, TextureSpec, analyze_dx11_mlp_cost, total_vram_bytes

ROOT = Path(__file__).resolve().parents[1]
DATA_C = ROOT / "data" / "case_c_highfreq_stress" / "stress_rgba.png"
OUT_DIR = ROOT / "results" / "case_c_highfreq"


def eval_quadrants(gt: np.ndarray, pred: np.ndarray) -> dict[str, dict[str, float]]:
    pred = np.clip(pred, 0.0, 1.0)
    h = gt.shape[0] // 2
    q_slices = {
        "Q1_anime_lashes": (slice(0, h), slice(0, h)),
        "Q2_micro_text": (slice(0, h), slice(h, None)),
        "Q3_alpha_lace": (slice(h, None), slice(0, h)),
        "Q4_smooth_skin": (slice(h, None), slice(h, None)),
    }
    out = {}
    for qname, (ys, xs) in q_slices.items():
        g = gt[ys, xs]
        p = pred[ys, xs]
        d = {
            "rgb_psnr": round(compute_psnr(g[..., :3], p[..., :3]), 3),
            "rgb_ssim": round(compute_ssim(g[..., :3], p[..., :3]), 4),
        }
        if qname == "Q3_alpha_lace":
            d["alpha_psnr"] = round(compute_psnr(g[..., 3:4], p[..., 3:4]), 3)
            # Binary alpha cutout accuracy at threshold 0.5 (what Cutout/AlphaTest shader sees!)
            g_bin = g[..., 3] >= 0.5
            p_bin = p[..., 3] >= 0.5
            d["cutout_iou"] = round(float(np.sum(g_bin & p_bin) / max(1, np.sum(g_bin | p_bin))), 4)
        out[qname] = d
    out["overall_rgba_psnr"] = round(compute_psnr(gt, pred), 3)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gt = np.asarray(Image.open(DATA_C).convert("RGBA"), dtype=np.float32) / 255.0
    size = gt.shape[0]
    results = []
    recons: dict[str, np.ndarray] = {}

    # --- BC Baselines ---
    for bname, ds, desc in [
        ("BC7_Full_2K", 1, "Standard 2048x2048 BC7 RGBA (single texture)"),
        ("BC7_Half_1K", 2, "Downscaled 1024x1024 BC7 RGBA (equal-VRAM 1.33 MiB control)"),
    ]:
        t0 = time.time()
        _, dec = encode_decode_downscaled(gt, "BC7", ds, perceptual=True)
        recons[bname] = dec
        q = eval_quadrants(gt, dec)
        vram = total_vram_bytes([TextureSpec("stress", size // ds, size // ds, "BC7", mipmaps=True)])
        rec = {
            "name": bname,
            "kind": "BC_Baseline",
            "description": desc,
            "vram_2k_mib": round(vram / MIB, 3),
            "quadrants": q,
            "shader_cost": {"texture_taps": 1, "scalar_fmas": 0, "total_est_vec4_alu": 0},
            "encode_sec": round(time.time() - t0, 2),
        }
        results.append(rec)
        print(
            f"[BC-C] {bname:22s} | {rec['vram_2k_mib']:5.2f} MiB | "
            f"Lashes={q['Q1_anime_lashes']['rgb_psnr']:.2f} | Text={q['Q2_micro_text']['rgb_psnr']:.2f} | "
            f"LaceIoU={q['Q3_alpha_lace']['cutout_iou']:.4f} | Skin={q['Q4_smooth_skin']['rgb_psnr']:.2f}"
        )

    # --- Neural Candidates (Single 4-channel RGBA texture) ---
    device = torch.device("cuda")
    gt_gpu = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device)

    nn_cfgs = [
        ("NTC_BC1_Low_24x24", "bc1", [1, 2, 4, 8], [24, 24], "silu", 2500, "4x BC1 {1,2,4,8} + 12->24->24->4 SiLU (3.58 MiB)"),
        ("NTC_RGBA8_512_24x24", "quant", [(4, 4)], [24, 24], "silu", 2500, "1x 512 RGBA8 + 4->24->24->4 SiLU (1.38 MiB, matched to 1K BC7)"),
        ("NTC_RGBA8_512_256_32", "quant", [(4, 4), (8, 4)], [32, 32], "silu", 2500, "512+256 RGBA8 + 8->32->32->4 SiLU (1.71 MiB)"),
    ]

    for cname, ptype, pcfg, hidden, act, steps, desc in nn_cfgs:
        torch.manual_seed(42)
        np.random.seed(42)
        if ptype == "bc1":
            pyr = DiffBC1Pyramid(size, pcfg).to(device)
            tex_specs = [TextureSpec(f"lat_{i}", size // d, size // d, "BC1", mipmaps=True) for i, d in enumerate(pcfg)]
        else:
            pyr = DiffQuantPyramid(size, pcfg).to(device)
            tex_specs = [TextureSpec(f"lat_{i}", size // d, size // d, "RGBA32", mipmaps=True) for i, (d, _) in enumerate(pcfg)]

        model = NeuralTextureCodec(pyr, hidden, 4, activation=act).to(device)
        opt = torch.optim.Adam([
            {"params": pyr.parameters(), "lr": 0.08 if ptype == "bc1" else 0.05},
            {"params": model.mlp.parameters(), "lr": 0.01},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

        torch.cuda.synchronize()
        t0 = time.time()
        for step in range(steps):
            use_quant = step >= int(steps * 0.12)
            uv = torch.rand(1, 512, 512, 2, device=device) * 2.0 - 1.0
            gt_s = F.grid_sample(gt_gpu, uv, mode="bilinear", padding_mode="border", align_corners=False)
            gt_flat = gt_s.squeeze(0).permute(1, 2, 0).reshape(-1, 4)
            pred = model.decode_at_uv(uv, quantize=use_quant)
            loss = F.mse_loss(pred, gt_flat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        train_sec = time.time() - t0

        pred_full = model.reconstruct_full_image(size, device, use_real_quantized=True, fp16_weights=True)
        recons[cname] = pred_full
        q = eval_quadrants(gt, pred_full)
        vram = total_vram_bytes(tex_specs, include_safety_fallback=True)
        sc = analyze_dx11_mlp_cost(pyr.out_channels, hidden, 4, act, len(pcfg))
        rec = {
            "name": cname,
            "kind": "Neural",
            "description": desc,
            "vram_2k_mib": round(vram / MIB, 3),
            "quadrants": q,
            "shader_cost": sc,
            "train_sec": round(train_sec, 2),
        }
        results.append(rec)
        print(
            f"[NN-C] {cname:22s} | {rec['vram_2k_mib']:5.2f} MiB | "
            f"Lashes={q['Q1_anime_lashes']['rgb_psnr']:.2f} | Text={q['Q2_micro_text']['rgb_psnr']:.2f} | "
            f"LaceIoU={q['Q3_alpha_lace']['cutout_iou']:.4f} | Skin={q['Q4_smooth_skin']['rgb_psnr']:.2f} | {train_sec:.1f}s"
        )

    (OUT_DIR / "case_c_results.json").write_text(json.dumps(results, indent=2))

    # Zoomed 256x256 visual failure-mode grid across all 4 quadrants
    crops = [
        ("Q1: Thin Anime Lashes", 250, 560, 280, "rgb"),
        ("Q2: Micro-Text & Barcode", 360, 1080, 320, "rgb"),
        ("Q3: Alpha-Cutout Lace (Alpha)", 1180, 180, 256, "alpha"),
        ("Q4: Smooth Skin Shading", 1320, 1320, 256, "rgb"),
    ]
    cols = [
        ("Ground Truth (2K)", gt),
        ("BC7 2K (5.33 MiB)", recons["BC7_Full_2K"]),
        ("BC7 1K (1.33 MiB)", recons["BC7_Half_1K"]),
        ("NTC-BC1 (3.58 MiB)", recons["NTC_BC1_Low_24x24"]),
        ("NTC-RGBA8 (1.38 MiB)", recons["NTC_RGBA8_512_24x24"]),
    ]
    fig, axes = plt.subplots(len(crops), len(cols), figsize=(3.1 * len(cols), 12.2), dpi=130)
    for r_idx, (rlabel, y0, x0, cs, mode) in enumerate(crops):
        for c_idx, (title, arr) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            patch = np.clip(arr[y0 : y0 + cs, x0 : x0 + cs], 0, 1)
            if mode == "alpha":
                # Show binary cutout threshold (alpha >= 0.5) on dark purple checkerboard
                a = patch[..., 3]
                ax.imshow(a, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(patch[..., :3])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.2, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(rlabel, fontsize=9.5, fontweight="bold")
    fig.suptitle("Case C: Sharp High-Frequency Boundary Stress Test — Where NTC Breaks vs. BC7", fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975], pad=0.6)
    plt.savefig(OUT_DIR / "case_c_stress_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("CASE C COMPLETE.")


if __name__ == "__main__":
    main()
