"""Case B Experiments: Hutter-Style Multi-Variant Wardrobe & Animated Flipbook Correlation.

Case B1: 8 correlated VRChat outfit colorways (2048x2048 x 8 variants; Albedo RGB + ORM + Emissive RGB
         varying across variants + shared Normal XY = 11 output channels per variant).
Case B2: 16-frame animated glowing cyber-iris flipbook (512x512 x 16 frames = 2048x2048 RGBA atlas).

Tests whether a single shared latent pyramid + conditioned tiny MLP (and optional tiny residual delta)
can crush 8x separate BC7 colorways or 16-frame BC7 flipbooks in VRChat Texture Memory.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.bc_baselines import (
    compute_normal_angular_error_deg,
    compute_psnr,
    compute_ssim,
    encode_decode_downscaled,
)
from src.ntc_models import (
    ConditionedNeuralTextureCodec,
    DiffBC1Pyramid,
    DiffQuantPyramid,
)
from src.vrc_budget import (
    MIB,
    TextureSpec,
    analyze_dx11_mlp_cost,
    total_vram_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_A = ROOT / "data" / "case_a_pbr_atlas"
DATA_B1 = ROOT / "data" / "case_b1_wardrobe_8variants"
DATA_B2 = ROOT / "data" / "case_b2_iris_flipbook_16f"
OUT_DIR = ROOT / "results" / "case_b_multivariant"


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _load_rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0


def run_case_b1() -> list[dict]:
    """Case B1: 8 correlated 2048x2048 PBR outfit colorways."""
    print("\n=== CASE B1: 8-Variant Correlated Outfit Wardrobe (2048x2048 x 8) ===")
    meta = json.loads((DATA_B1 / "variants.json").read_text())
    n_var = len(meta)
    shared_nrm = _load_rgb(DATA_A / "normal.png")[..., :2]
    size = shared_nrm.shape[0]

    # Load all 8 variants on CPU (8 * 2048 * 2048 * 9 float32 ~ 1.2 GB RAM — keep lean!)
    # Store uint8 on CPU and cast slices to float32 on GPU to stay ultra-respectful of host RAM!
    var_alb_u8, var_orm_u8, var_em_u8 = [], [], []
    for item in meta:
        vname = item["name"]
        var_alb_u8.append(np.asarray(Image.open(DATA_B1 / f"{vname}_albedo.png").convert("RGB"), dtype=np.uint8))
        var_orm_u8.append(np.asarray(Image.open(DATA_B1 / f"{vname}_orm.png").convert("RGB"), dtype=np.uint8))
        var_em_u8.append(np.asarray(Image.open(DATA_B1 / f"{vname}_emissive.png").convert("RGB"), dtype=np.uint8))
    nrm_u8 = np.asarray(Image.open(DATA_A / "normal.png").convert("RGB"), dtype=np.uint8)[..., :2]

    results = []
    # Keep reconstructions of variants [0, 2, 5] (Crimson, Arctic White, Royal Gold) for visual strip
    vis_vars = [0, 2, 5]
    vis_gt = {v: var_alb_u8[v].astype(np.float32) / 255.0 for v in vis_vars}
    vis_recons: dict[str, dict[int, np.ndarray]] = {}

    # --- BC Baselines ---
    # 1) Full 2K BC7/BC5/BC1 per variant (shared 2K BC5 normal, 8x 2K BC7 Albedo, 8x 2K BC1 ORM, 8x 1K BC1 Emissive)
    # 2) Half 1K per variant (8x 1K BC7 Albedo, 8x 1K BC1 ORM, 8x 512 BC1 Emissive, 1x 1K BC5 Normal)
    # 3) Quarter 512 per variant (8x 512 BC7 Albedo, 8x 512 BC1 ORM, 8x 256 BC1 Emissive, 1x 1K BC5 Normal) -> ~6.0 MiB matched!
    bc_cfgs = [
        ("BC_8Var_Opt_2K", 1, 1, 1, 2, "8x 2K BC7 Alb + 8x 2K BC1 ORM + 8x 1K BC1 Em + 1x 2K BC5 Nrm"),
        ("BC_8Var_Half_1K", 2, 2, 2, 4, "8x 1K BC7 Alb + 8x 1K BC1 ORM + 8x 512 BC1 Em + 1x 1K BC5 Nrm"),
        ("BC_8Var_Quarter_512", 4, 2, 4, 8, "8x 512 BC7 Alb + 8x 512 BC1 ORM + 8x 256 BC1 Em + 1x 1K BC5 Nrm"),
    ]
    for bname, ds_alb, ds_nrm, ds_orm, ds_em, desc in bc_cfgs:
        t0 = time.time()
        _, dec_nrm = encode_decode_downscaled(shared_nrm, "BC5", ds_nrm, perceptual=False)
        nrm_err = compute_normal_angular_error_deg(shared_nrm, dec_nrm)
        alb_psnrs, alb_ssims, orm_psnrs, em_psnrs, all_psnrs = [], [], [], [], []
        vis_recons[bname] = {}

        for v in range(n_var):
            gt_a = var_alb_u8[v].astype(np.float32) / 255.0
            gt_o = var_orm_u8[v].astype(np.float32) / 255.0
            gt_e = var_em_u8[v].astype(np.float32) / 255.0
            _, dec_a = encode_decode_downscaled(gt_a, "BC7", ds_alb, perceptual=True)
            _, dec_o = encode_decode_downscaled(gt_o, "BC1", ds_orm, perceptual=False)
            _, dec_e = encode_decode_downscaled(gt_e, "BC1", ds_em, perceptual=True)
            alb_psnrs.append(compute_psnr(gt_a, dec_a))
            if v in vis_vars:
                alb_ssims.append(compute_ssim(gt_a, dec_a))
                vis_recons[bname][v] = dec_a
            orm_psnrs.append(compute_psnr(gt_o, dec_o))
            em_psnrs.append(compute_psnr(gt_e, dec_e))
            gt11 = np.concatenate([gt_a, shared_nrm, gt_o, gt_e], axis=-1)
            pr11 = np.concatenate([dec_a, dec_nrm, dec_o, dec_e], axis=-1)
            all_psnrs.append(compute_psnr(gt11, pr11))

        specs_2k = [
            TextureSpec("alb_arr", size // ds_alb, size // ds_alb, "BC7", mipmaps=True, layers=n_var),
            TextureSpec("orm_arr", size // ds_orm, size // ds_orm, "BC1", mipmaps=True, layers=n_var),
            TextureSpec("em_arr", size // ds_em, size // ds_em, "BC1", mipmaps=True, layers=n_var),
            TextureSpec("nrm_shared", size // ds_nrm, size // ds_nrm, "BC5", mipmaps=True, layers=1),
        ]
        specs_4k = [
            TextureSpec("alb_arr", (size * 2) // ds_alb, (size * 2) // ds_alb, "BC7", mipmaps=True, layers=n_var),
            TextureSpec("orm_arr", (size * 2) // ds_orm, (size * 2) // ds_orm, "BC1", mipmaps=True, layers=n_var),
            TextureSpec("em_arr", (size * 2) // ds_em, (size * 2) // ds_em, "BC1", mipmaps=True, layers=n_var),
            TextureSpec("nrm_shared", (size * 2) // ds_nrm, (size * 2) // ds_nrm, "BC5", mipmaps=True, layers=1),
        ]
        rec = {
            "name": bname,
            "kind": "BC_Baseline",
            "description": desc,
            "vram_2k_mib": round(total_vram_bytes(specs_2k) / MIB, 3),
            "vram_4k_mib": round(total_vram_bytes(specs_4k) / MIB, 3),
            "mean_overall_psnr": round(float(np.mean(all_psnrs)), 3),
            "mean_albedo_psnr": round(float(np.mean(alb_psnrs)), 3),
            "min_albedo_psnr": round(float(np.min(alb_psnrs)), 3),
            "mean_albedo_ssim_sample": round(float(np.mean(alb_ssims)), 4),
            "normal_ang_err_deg": round(nrm_err, 3),
            "mean_orm_psnr": round(float(np.mean(orm_psnrs)), 3),
            "mean_emissive_psnr": round(float(np.mean(em_psnrs)), 3),
            "shader_cost": {"texture_taps": 4, "scalar_fmas": 0, "total_est_vec4_alu": 0},
            "encode_sec": round(time.time() - t0, 2),
        }
        results.append(rec)
        print(
            f"[BC-B1] {bname:24s} | 2K={rec['vram_2k_mib']:6.2f} MiB (4K={rec['vram_4k_mib']:6.2f}) | "
            f"All={rec['mean_overall_psnr']:.2f} dB | Alb={rec['mean_albedo_psnr']:.2f} (min {rec['min_albedo_psnr']:.2f}) | "
            f"Nrm={rec['normal_ang_err_deg']:.2f} deg"
        )

    # --- Neural Conditioned Multi-Variant Codecs ---
    # Move compact uint8 tensors to GPU (~380 MB total for all 8 variants!) for blazing fast sampling
    device = torch.device("cuda")
    alb_gpu = torch.stack([torch.from_numpy(a).permute(2, 0, 1) for a in var_alb_u8], dim=0).to(device)  # (8,3,H,W) u8
    orm_gpu = torch.stack([torch.from_numpy(a).permute(2, 0, 1) for a in var_orm_u8], dim=0).to(device)  # (8,3,H,W) u8
    em_gpu = torch.stack([torch.from_numpy(a).permute(2, 0, 1) for a in var_em_u8], dim=0).to(device)    # (8,3,H,W) u8
    nrm_gpu = torch.from_numpy(nrm_u8).permute(2, 0, 1).unsqueeze(0).to(device)  # (1,2,H,W) u8

    nn_cfgs = [
        (
            "CondNTC_High_SharedOnly",
            "Shared 4x BC1 {1,1,2,2} + 8-dim Variant One-Hot -> 20->32->32->11 SiLU (ZERO per-variant textures!)",
            [1, 1, 2, 2], [32, 32], "silu", 0, 3200,
        ),
        (
            "CondNTC_Low_SharedOnly",
            "Shared 4x BC1 {1,2,4,8} + 8-dim Variant One-Hot -> 20->24->24->11 SiLU (ultra-compact 3.6 MiB!)",
            [1, 2, 4, 8], [24, 24], "silu", 0, 3200,
        ),
        (
            "CondNTC_High_PlusDelta128",
            "Shared 4x BC1 {1,1,2,2} + 8x tiny 128x128 RGBA8 residual delta -> 24->32->32->11 SiLU",
            [1, 1, 2, 2], [32, 32], "silu", 128, 3200,
        ),
    ]

    ch_weights = torch.tensor([1.3, 1.3, 1.3, 1.4, 1.4, 0.8, 1.0, 0.9, 1.0, 1.0, 1.0], device=device)

    for cname, desc, downscales, hidden, act, delta_sz, steps in nn_cfgs:
        torch.manual_seed(42)
        np.random.seed(42)
        base_pyr = DiffBC1Pyramid(size, downscales).to(device)
        model = ConditionedNeuralTextureCodec(
            base_pyr,
            cond_dim=n_var,
            hidden_dims=hidden,
            out_channels=11,
            activation=act,
            num_variants=n_var,
            delta_grid_size=delta_sz,
            delta_channels=4,
        ).to(device)

        param_groups = [
            {"params": base_pyr.parameters(), "lr": 0.08},
            {"params": model.mlp.parameters(), "lr": 0.01},
        ]
        if model.delta_grids is not None:
            param_groups.append({"params": [model.delta_grids], "lr": 0.05})
        opt = torch.optim.Adam(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

        torch.cuda.synchronize()
        t0 = time.time()
        # Sample 2 random variants per step (128k px each = 256k px/step) so gradients stay smooth across variants
        for step in range(steps):
            use_quant = step >= int(steps * 0.12)
            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            chosen = np.random.choice(n_var, size=2, replace=False)
            for v_idx in chosen:
                v_i = int(v_idx)
                uv = torch.rand(1, 384, 384, 2, device=device) * 2.0 - 1.0
                gt_a = F.grid_sample(alb_gpu[v_i : v_i + 1].float() / 255.0, uv, mode="bilinear", padding_mode="border", align_corners=False)
                gt_n = F.grid_sample(nrm_gpu.float() / 255.0, uv, mode="bilinear", padding_mode="border", align_corners=False)
                gt_o = F.grid_sample(orm_gpu[v_i : v_i + 1].float() / 255.0, uv, mode="bilinear", padding_mode="border", align_corners=False)
                gt_e = F.grid_sample(em_gpu[v_i : v_i + 1].float() / 255.0, uv, mode="bilinear", padding_mode="border", align_corners=False)
                gt11 = torch.cat([gt_a, gt_n, gt_o, gt_e], dim=1).squeeze(0).permute(1, 2, 0).reshape(-1, 11)

                cond = F.one_hot(torch.tensor(v_i, device=device), num_classes=n_var).float().unsqueeze(0)
                pred = model.sample_and_decode(uv, cond, variant_idx=v_i, quantize=use_quant)
                loss = torch.mean(((pred - gt11) ** 2) * ch_weights) * 0.5
                loss.backward()
                total_loss += float(loss.item())
            opt.step()
            sched.step()

        torch.cuda.synchronize()
        train_sec = time.time() - t0

        # Evaluate ALL 8 variants from real packed BC1 + uint8 delta + FP16-baked MLP weights
        alb_psnrs, alb_ssims, nrm_errs, orm_psnrs, em_psnrs, all_psnrs = [], [], [], [], [], []
        vis_recons[cname] = {}
        for v in range(n_var):
            cond = F.one_hot(torch.tensor(v), num_classes=n_var).float()
            pred11 = model.reconstruct_variant(size, cond, v, device, fp16_weights=True)
            gt_a = var_alb_u8[v].astype(np.float32) / 255.0
            gt_o = var_orm_u8[v].astype(np.float32) / 255.0
            gt_e = var_em_u8[v].astype(np.float32) / 255.0
            gt11 = np.concatenate([gt_a, shared_nrm, gt_o, gt_e], axis=-1)

            alb_psnrs.append(compute_psnr(gt_a, pred11[..., 0:3]))
            if v in vis_vars:
                alb_ssims.append(compute_ssim(gt_a, pred11[..., 0:3]))
                vis_recons[cname][v] = np.clip(pred11[..., 0:3], 0, 1)
            nrm_errs.append(compute_normal_angular_error_deg(shared_nrm, pred11[..., 3:5]))
            orm_psnrs.append(compute_psnr(gt_o, pred11[..., 5:8]))
            em_psnrs.append(compute_psnr(gt_e, pred11[..., 8:11]))
            all_psnrs.append(compute_psnr(gt11, pred11))

        specs_2k = [TextureSpec(f"lat_{i}", size // d, size // d, "BC1", mipmaps=True) for i, d in enumerate(downscales)]
        specs_4k = [TextureSpec(f"lat_{i}", (size * 2) // d, (size * 2) // d, "BC1", mipmaps=True) for i, d in enumerate(downscales)]
        num_taps = len(downscales)
        if delta_sz > 0:
            specs_2k.append(TextureSpec("delta_arr", delta_sz, delta_sz, "RGBA32", mipmaps=True, layers=n_var))
            specs_4k.append(TextureSpec("delta_arr", delta_sz * 2, delta_sz * 2, "RGBA32", mipmaps=True, layers=n_var))
            num_taps += 1

        in_dim = base_pyr.out_channels + n_var + (4 if delta_sz > 0 else 0)
        shader_cost = analyze_dx11_mlp_cost(in_dim, hidden, 11, act, num_taps)

        rec = {
            "name": cname,
            "kind": "Neural_Conditioned",
            "description": desc,
            "vram_2k_mib": round(total_vram_bytes(specs_2k, include_safety_fallback=True) / MIB, 3),
            "vram_4k_mib": round(total_vram_bytes(specs_4k, include_safety_fallback=True) / MIB, 3),
            "mean_overall_psnr": round(float(np.mean(all_psnrs)), 3),
            "mean_albedo_psnr": round(float(np.mean(alb_psnrs)), 3),
            "min_albedo_psnr": round(float(np.min(alb_psnrs)), 3),
            "mean_albedo_ssim_sample": round(float(np.mean(alb_ssims)), 4),
            "normal_ang_err_deg": round(float(np.mean(nrm_errs)), 3),
            "mean_orm_psnr": round(float(np.mean(orm_psnrs)), 3),
            "mean_emissive_psnr": round(float(np.mean(em_psnrs)), 3),
            "shader_cost": shader_cost,
            "train_sec": round(train_sec, 2),
        }
        results.append(rec)
        print(
            f"[NN-B1] {cname:24s} | 2K={rec['vram_2k_mib']:6.2f} MiB (4K={rec['vram_4k_mib']:6.2f}) | "
            f"All={rec['mean_overall_psnr']:.2f} dB | Alb={rec['mean_albedo_psnr']:.2f} (min {rec['min_albedo_psnr']:.2f}) | "
            f"Nrm={rec['normal_ang_err_deg']:.2f} deg | {train_sec:.1f}s"
        )

    # Save visual comparison across 3 distinct colorways (zoomed 384x384 crop on leather+pipe+seam)
    y0, x0, cs = 832, 832, 384
    cols = [
        ("Ground Truth", vis_gt),
        ("BC 2K x8 (74.7 MiB)", vis_recons["BC_8Var_Opt_2K"]),
        ("BC 512 x8 (6.0 MiB)", vis_recons["BC_8Var_Quarter_512"]),
        ("CondNTC High (6.7 MiB)", vis_recons["CondNTC_High_SharedOnly"]),
        ("CondNTC Low (3.6 MiB)", vis_recons["CondNTC_Low_SharedOnly"]),
    ]
    v_labels = {0: "V0: Crimson Cyber", 2: "V2: Arctic White", 5: "V5: Royal Gold"}
    fig, axes = plt.subplots(len(vis_vars), len(cols), figsize=(3.2 * len(cols), 9.4), dpi=130)
    for r_idx, v in enumerate(vis_vars):
        for c_idx, (title, dct) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(dct[v][y0 : y0 + cs, x0 : x0 + cs], 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(v_labels[v], fontsize=10, fontweight="bold")
    fig.suptitle("Case B1: 8-Variant Wardrobe — Single Shared Latent Grid vs. 8x Separate BC7 Textures", fontsize=11.5, fontweight="bold")
    plt.tight_layout(pad=0.6)
    plt.savefig(OUT_DIR / "case_b1_wardrobe_comparison.png", bbox_inches="tight")
    plt.close(fig)

    del alb_gpu, orm_gpu, em_gpu, nrm_gpu
    torch.cuda.empty_cache()
    return results


def run_case_b2() -> list[dict]:
    """Case B2: 16-Frame Animated Glowing Cyber-Iris Flipbook (512x512 x 16 = 2048x2048 RGBA)."""
    print("\n=== CASE B2: 16-Frame Animated Iris Flipbook (512x512 x 16 RGBA) ===")
    frames = [_load_rgba(DATA_B2 / f"frame_{f:02d}.png") for f in range(16)]
    atlas = _load_rgba(DATA_B2 / "flipbook_atlas_2048.png")
    fsize = frames[0].shape[0]
    results = []
    vis_frames = [0, 5, 10]
    vis_recons: dict[str, dict[int, np.ndarray]] = {}

    # BC7 Flipbook baselines: Full 2048x2048 (512/frame) & Half 1024x1024 (256/frame) & Quarter 512x512 (128/frame)
    for bname, ds, desc in [
        ("BC7_Flipbook_2048", 1, "Standard Poiyomi 2048x2048 BC7 4x4 Flipbook (512px/frame)"),
        ("BC7_Flipbook_1024", 2, "Half-Res 1024x1024 BC7 4x4 Flipbook (256px/frame)"),
        ("BC7_Flipbook_512", 4, "Equal-VRAM 512x512 BC7 4x4 Flipbook (128px/frame)"),
    ]:
        _, dec_atlas = encode_decode_downscaled(atlas, "BC7", ds, perceptual=True)
        psnr_all = compute_psnr(atlas, dec_atlas)
        psnr_rgb = compute_psnr(atlas[..., :3], dec_atlas[..., :3])
        ssim_rgb = compute_ssim(atlas[:512, :512, :3], dec_atlas[:512, :512, :3])
        vram = total_vram_bytes([TextureSpec("flipbook", 2048 // ds, 2048 // ds, "BC7", mipmaps=True)])
        vis_recons[bname] = {}
        for f in vis_frames:
            r, c = divmod(f, 4)
            vis_recons[bname][f] = dec_atlas[r * fsize : (r + 1) * fsize, c * fsize : (c + 1) * fsize, :3]
        rec = {
            "name": bname,
            "kind": "BC_Baseline",
            "description": desc,
            "vram_mib": round(vram / MIB, 3),
            "rgba_psnr": round(psnr_all, 3),
            "rgb_psnr": round(psnr_rgb, 3),
            "rgb_ssim_f0": round(ssim_rgb, 4),
            "shader_cost": {"texture_taps": 1, "scalar_fmas": 0, "total_est_vec4_alu": 0},
        }
        results.append(rec)
        print(f"[BC-B2] {bname:24s} | VRAM={rec['vram_mib']:5.3f} MiB | RGBA={psnr_all:.2f} dB | RGB={psnr_rgb:.2f} dB | SSIM={ssim_rgb:.4f}")

    # Time-Conditioned Neural Flipbook: 1x 256x256 RGBA8 + 1x 128x128 RGBA8 (0.42 MiB) + Fourier time(4) -> 12->24->24->4 SiLU
    device = torch.device("cuda")
    frames_gpu = torch.stack([torch.from_numpy(f).permute(2, 0, 1) for f in frames], dim=0).to(device)  # (16,4,512,512)

    def time_encoding(frame_idx: int) -> torch.Tensor:
        t = 2.0 * math.pi * frame_idx / 16.0
        return torch.tensor([math.sin(t), math.cos(t), math.sin(2 * t), math.cos(2 * t)], dtype=torch.float32)

    for cname, specs, hidden, steps, desc in [
        (
            "TimeCondNTC_256_128",
            [(2, 4), (4, 4)], [24, 24], 2500,
            "256x256 + 128x128 RGBA8 shared latents + 4-dim Fourier time -> 12->24->24->4 SiLU (continuous FPS!)",
        ),
        (
            "TimeCondNTC_512_256",
            [(1, 4), (2, 4)], [32, 32], 2500,
            "512x512 + 256x256 RGBA8 shared latents + 4-dim Fourier time -> 12->32->32->4 SiLU",
        ),
    ]:
        torch.manual_seed(42)
        np.random.seed(42)
        pyr = DiffQuantPyramid(fsize, specs).to(device)
        model = ConditionedNeuralTextureCodec(
            pyr, cond_dim=4, hidden_dims=hidden, out_channels=4, activation="silu"
        ).to(device)
        opt = torch.optim.Adam([
            {"params": pyr.parameters(), "lr": 0.05},
            {"params": model.mlp.parameters(), "lr": 0.01},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

        torch.cuda.synchronize()
        t0 = time.time()
        for step in range(steps):
            use_quant = step >= int(steps * 0.12)
            opt.zero_grad(set_to_none=True)
            chosen = np.random.choice(16, size=4, replace=False)
            for f_idx in chosen:
                fi = int(f_idx)
                uv = torch.rand(1, 256, 256, 2, device=device) * 2.0 - 1.0
                gt = F.grid_sample(frames_gpu[fi : fi + 1], uv, mode="bilinear", padding_mode="border", align_corners=False)
                gt_flat = gt.squeeze(0).permute(1, 2, 0).reshape(-1, 4)
                cond = time_encoding(fi).to(device).unsqueeze(0)
                pred = model.sample_and_decode(uv, cond, quantize=use_quant)
                loss = F.mse_loss(pred, gt_flat) * 0.25
                loss.backward()
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        train_sec = time.time() - t0

        psnrs_all, psnrs_rgb = [], []
        vis_recons[cname] = {}
        for f in range(16):
            pred_f = model.reconstruct_variant(fsize, time_encoding(f), None, device, fp16_weights=True)
            psnrs_all.append(compute_psnr(frames[f], pred_f))
            psnrs_rgb.append(compute_psnr(frames[f][..., :3], pred_f[..., :3]))
            if f in vis_frames:
                vis_recons[cname][f] = np.clip(pred_f[..., :3], 0, 1)
        ssim_f0 = compute_ssim(frames[0][..., :3], vis_recons[cname][0])

        tex_specs = [TextureSpec(f"lat_{i}", fsize // d, fsize // d, "RGBA32", mipmaps=True) for i, (d, _) in enumerate(specs)]
        vram = total_vram_bytes(tex_specs, include_safety_fallback=True)
        sc = analyze_dx11_mlp_cost(pyr.out_channels + 4, hidden, 4, "silu", len(specs))
        rec = {
            "name": cname,
            "kind": "Neural_TimeConditioned",
            "description": desc,
            "vram_mib": round(vram / MIB, 3),
            "rgba_psnr": round(float(np.mean(psnrs_all)), 3),
            "rgb_psnr": round(float(np.mean(psnrs_rgb)), 3),
            "rgb_ssim_f0": round(ssim_f0, 4),
            "shader_cost": sc,
            "train_sec": round(train_sec, 2),
        }
        results.append(rec)
        print(
            f"[NN-B2] {cname:24s} | VRAM={rec['vram_mib']:5.3f} MiB | RGBA={rec['rgba_psnr']:.2f} dB | "
            f"RGB={rec['rgb_psnr']:.2f} dB | SSIM={ssim_f0:.4f} | {train_sec:.1f}s"
        )

    # Save visual comparison of frames 0, 5, 10
    cols = [
        ("Ground Truth (512/f)", {f: frames[f][..., :3] for f in vis_frames}),
        ("BC7 2048 (5.33 MiB)", vis_recons["BC7_Flipbook_2048"]),
        ("BC7 512 (0.33 MiB)", vis_recons["BC7_Flipbook_512"]),
        ("TimeCond 0.46 MiB", vis_recons["TimeCondNTC_256_128"]),
        ("TimeCond 1.71 MiB", vis_recons["TimeCondNTC_512_256"]),
    ]
    fig, axes = plt.subplots(len(vis_frames), len(cols), figsize=(3.1 * len(cols), 9.0), dpi=130)
    for r_idx, f in enumerate(vis_frames):
        for c_idx, (title, dct) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(dct[f], 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=9.5, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"Frame {f:02d}/16", fontsize=10, fontweight="bold")
    fig.suptitle("Case B2: 16-Frame Animated Cyber-Iris Flipbook — Time-Conditioned NTC vs. BC7 Atlas", fontsize=11.5, fontweight="bold")
    plt.tight_layout(pad=0.6)
    plt.savefig(OUT_DIR / "case_b2_flipbook_comparison.png", bbox_inches="tight")
    plt.close(fig)
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b1 = run_case_b1()
    b2 = run_case_b2()
    (OUT_DIR / "case_b_results.json").write_text(json.dumps({"case_b1_wardrobe": b1, "case_b2_flipbook": b2}, indent=2))
    print("CASE B COMPLETE.")


if __name__ == "__main__":
    main()
