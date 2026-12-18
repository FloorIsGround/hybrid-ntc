"""Case A Experiment: Deep 11-Channel PBR Avatar Outfit UV Atlas (2048x2048 + 4K scaling).

Compares honest VRChat BC7/BC5/BC1 + channel packing baselines (full-res and VRAM-matched
downscaled) against Intel TSNC-faithful BC1 latent pyramids and custom VRChat RGBA8 tiny-MLP
architectures, including mipmap-aware training and FP16 weight baking verification.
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
    build_mip_chain_bytes,
    compute_normal_angular_error_deg,
    compute_psnr,
    compute_ssim,
    encode_decode_downscaled,
)
from src.ntc_models import DiffBC1Pyramid, DiffQuantPyramid, NeuralTextureCodec
from src.vrc_budget import (
    MIB,
    SAFETY_FALLBACK_256_BC1_BYTES,
    TextureSpec,
    analyze_dx11_mlp_cost,
    estimate_package_sizes,
    total_vram_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "case_a_pbr_atlas"
OUT_DIR = ROOT / "results" / "case_a_pbr"


def load_case_a() -> dict[str, np.ndarray]:
    def _load(name: str) -> np.ndarray:
        return np.asarray(Image.open(DATA_DIR / name).convert("RGB"), dtype=np.float32) / 255.0

    albedo = _load("albedo.png")
    normal = _load("normal.png")
    orm = _load("orm.png")
    emissive = _load("emissive.png")
    # 11-channel packed target: Albedo(3) + NormalXY(2) + ORM(3) + Emissive(3)
    target11 = np.concatenate([albedo, normal[..., :2], orm, emissive], axis=-1)
    return {
        "albedo": albedo,
        "normal_xy": normal[..., :2],
        "orm": orm,
        "emissive": emissive,
        "target11": target11,
    }


def eval_pbr11(gt11: np.ndarray, pred11: np.ndarray) -> dict[str, float]:
    pred11 = np.clip(pred11, 0.0, 1.0)
    return {
        "overall_psnr": round(compute_psnr(gt11, pred11), 3),
        "albedo_psnr": round(compute_psnr(gt11[..., 0:3], pred11[..., 0:3]), 3),
        "albedo_ssim": round(compute_ssim(gt11[..., 0:3], pred11[..., 0:3]), 4),
        "normal_xy_psnr": round(compute_psnr(gt11[..., 3:5], pred11[..., 3:5]), 3),
        "normal_ang_err_deg": round(compute_normal_angular_error_deg(gt11[..., 3:5], pred11[..., 3:5]), 3),
        "orm_psnr": round(compute_psnr(gt11[..., 5:8], pred11[..., 5:8]), 3),
        "emissive_psnr": round(compute_psnr(gt11[..., 8:11], pred11[..., 8:11]), 3),
    }


def run_bc_baselines(data: dict[str, np.ndarray]) -> tuple[list[dict], dict[str, np.ndarray]]:
    gt11 = data["target11"]
    size = gt11.shape[0]
    results = []
    recons: dict[str, np.ndarray] = {}

    configs = [
        (
            "BC_Naive_4xBC7_2K",
            "Naive 4x 2K BC7 (no packing)",
            [("albedo", "BC7", 1, True), ("normal_xy", "BC7", 1, False), ("orm", "BC7", 1, False), ("emissive", "BC7", 1, True)],
        ),
        (
            "BC_Packed_Opt_2K",
            "True VRC Baseline: 2K BC7 Alb + 2K BC5 Nrm + 2K BC1 ORM + 1K BC1 Em",
            [("albedo", "BC7", 1, True), ("normal_xy", "BC5", 1, False), ("orm", "BC1", 1, False), ("emissive", "BC1", 2, True)],
        ),
        (
            "BC_Packed_Half_1K",
            "Equal-VRAM Control: 1K BC7 Alb + 1K BC5 Nrm + 1K BC1 ORM + 512 BC1 Em",
            [("albedo", "BC7", 2, True), ("normal_xy", "BC5", 2, False), ("orm", "BC1", 2, False), ("emissive", "BC1", 4, True)],
        ),
        (
            "BC_Packed_Ultra_1K_BC1",
            "Aggressive BC: 1K BC1 Alb + 1K BC5 Nrm + 512 BC1 ORM + 512 BC1 Em",
            [("albedo", "BC1", 2, True), ("normal_xy", "BC5", 2, False), ("orm", "BC1", 4, False), ("emissive", "BC1", 4, True)],
        ),
    ]

    for key, desc, map_specs in configs:
        t0 = time.time()
        decoded_parts = []
        tex_specs_2k = []
        tex_specs_4k = []
        pkg_bytes = bytearray()

        for role, fmt, ds, perc in map_specs:
            arr = data[role]
            if role == "normal_xy" and fmt == "BC7":
                # Pack normal XY into RGB (Z=1) for naive BC7 normal test
                arr_in = np.concatenate([arr, np.ones_like(arr[..., :1])], axis=-1)
                _, dec = encode_decode_downscaled(arr_in, fmt, ds, perceptual=perc)
                dec = dec[..., :2]
                pkg_bytes.extend(build_mip_chain_bytes(arr_in, fmt, downscale=ds, perceptual=perc))
            else:
                _, dec = encode_decode_downscaled(arr, fmt, ds, perceptual=perc)
                pkg_bytes.extend(build_mip_chain_bytes(arr, fmt, downscale=ds, perceptual=perc))
            decoded_parts.append(dec)
            tex_specs_2k.append(TextureSpec(role, size // ds, size // ds, fmt, mipmaps=True))
            tex_specs_4k.append(TextureSpec(role, (size * 2) // ds, (size * 2) // ds, fmt, mipmaps=True))

        pred11 = np.concatenate(decoded_parts, axis=-1)
        recons[key] = pred11
        metrics = eval_pbr11(gt11, pred11)
        vram_2k = total_vram_bytes(tex_specs_2k)
        vram_4k = total_vram_bytes(tex_specs_4k)
        pkg = estimate_package_sizes(bytes(pkg_bytes))

        rec = {
            "name": key,
            "kind": "BC_Baseline",
            "description": desc,
            "vram_2k_mib": round(vram_2k / MIB, 3),
            "vram_4k_mib": round(vram_4k / MIB, 3),
            "pkg_2k_zlib_fast_mib": round(pkg["zlib_fast_bytes"] / MIB, 3),
            "pkg_2k_lzma_mib": round(pkg["lzma_bytes"] / MIB, 3),
            "metrics_mip0": metrics,
            "shader_cost": {
                "texture_taps": len(map_specs),
                "scalar_fmas": 0,
                "total_est_vec4_alu": 0,
                "weight_kib_fp32": 0.0,
            },
            "encode_sec": round(time.time() - t0, 2),
        }
        results.append(rec)
        print(
            f"[BC] {key:24s} | 2K={rec['vram_2k_mib']:5.2f} MiB (4K={rec['vram_4k_mib']:5.2f}) | "
            f"All={metrics['overall_psnr']:.2f} dB | Alb={metrics['albedo_psnr']:.2f} dB ({metrics['albedo_ssim']:.4f}) | "
            f"Nrm={metrics['normal_ang_err_deg']:.2f} deg | ORM={metrics['orm_psnr']:.2f} | Em={metrics['emissive_psnr']:.2f}"
        )

    return results, recons


def train_neural_case_a(
    gt11: np.ndarray,
    *,
    name: str,
    desc: str,
    pyramid_type: str,
    pyramid_cfg: list,
    hidden_dims: list[int],
    activation: str,
    steps: int = 2500,
    batch_side: int = 512,
    seed: int = 42,
    train_mips: bool = False,
    save_weights_path: Path | None = None,
) -> tuple[dict, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    size = gt11.shape[0]

    # Build multi-mip ground truth pyramid on GPU (only ~180 MB for 2K x 11ch)
    gt_t = torch.from_numpy(gt11).permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 11, H, W)
    gt_mips = [gt_t]
    cur = gt_t
    for _ in range(3):
        cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
        gt_mips.append(cur)

    if pyramid_type == "bc1":
        pyramid = DiffBC1Pyramid(size, pyramid_cfg).to(device)
        tex_specs_2k = [TextureSpec(f"latent_{i}", size // d, size // d, "BC1", mipmaps=True) for i, d in enumerate(pyramid_cfg)]
        tex_specs_4k = [TextureSpec(f"latent_{i}", (size * 2) // d, (size * 2) // d, "BC1", mipmaps=True) for i, d in enumerate(pyramid_cfg)]
        num_taps = len(pyramid_cfg)
    elif pyramid_type == "quant":
        pyramid = DiffQuantPyramid(size, pyramid_cfg).to(device)
        fmt_map = {1: "R8", 2: "RG16", 4: "RGBA32"}
        tex_specs_2k = [TextureSpec(f"latent_{i}", size // d, size // d, fmt_map[ch], mipmaps=True) for i, (d, ch) in enumerate(pyramid_cfg)]
        tex_specs_4k = [TextureSpec(f"latent_{i}", (size * 2) // d, (size * 2) // d, fmt_map[ch], mipmaps=True) for i, (d, ch) in enumerate(pyramid_cfg)]
        num_taps = len(pyramid_cfg)
    else:
        raise ValueError(pyramid_type)

    model = NeuralTextureCodec(pyramid, hidden_dims, 11, activation=activation).to(device)

    # Intel TSNC-style separate LR for latents (faster) and MLP weights
    opt = torch.optim.Adam([
        {"params": pyramid.parameters(), "lr": 0.08 if pyramid_type == "bc1" else 0.05},
        {"params": model.mlp.parameters(), "lr": 0.01},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    # Slight perceptual weighting: prioritize Albedo + Normal XY slightly (standard PBR weighting)
    ch_weights = torch.tensor(
        [1.2, 1.2, 1.2, 1.4, 1.4, 0.8, 1.0, 0.9, 1.0, 1.0, 1.0],
        device=device,
        dtype=torch.float32,
    )

    torch.cuda.synchronize()
    t0 = time.time()
    for step in range(steps):
        # First 15% soft warmup without hard STE quantization, then full QAT STE
        use_quant = step >= int(steps * 0.12)

        if train_mips and (step % 4 == 3):
            mip = int(np.random.choice([1, 2, 3], p=[0.55, 0.30, 0.15]))
        else:
            mip = 0

        # Sample random continuous UVs (matches hardware bilinear filtering + breaks grid alignment bias)
        uv = torch.rand(1, batch_side, batch_side, 2, device=device) * 2.0 - 1.0
        gt_samp = F.grid_sample(gt_mips[mip], uv, mode="bilinear", padding_mode="border", align_corners=False)
        gt_flat = gt_samp.squeeze(0).permute(1, 2, 0).reshape(-1, 11)

        pred = model.decode_at_uv(uv, quantize=use_quant, mip_level=mip)
        loss = torch.mean(((pred - gt_flat) ** 2) * ch_weights)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    train_sec = time.time() - t0

    # Evaluate using REAL packed BC1 / uint8 decoded latents + both FP32 and FP16 baked MLP weights
    pred_fp32 = model.reconstruct_full_image(size, device, use_real_quantized=True, fp16_weights=False, mip_level=0)
    pred_fp16 = model.reconstruct_full_image(size, device, use_real_quantized=True, fp16_weights=True, mip_level=0)
    metrics_fp32 = eval_pbr11(gt11, pred_fp32)
    metrics_fp16 = eval_pbr11(gt11, pred_fp16)

    # Evaluate Mip 1 (1024x1024) and Mip 2 (512x512) quality under hardware box-filtered latent mipmaps
    gt_mip1 = gt_mips[1].squeeze(0).permute(1, 2, 0).cpu().numpy()
    gt_mip2 = gt_mips[2].squeeze(0).permute(1, 2, 0).cpu().numpy()
    pred_mip1 = model.reconstruct_full_image(size, device, use_real_quantized=True, fp16_weights=True, mip_level=1)
    pred_mip2 = model.reconstruct_full_image(size, device, use_real_quantized=True, fp16_weights=True, mip_level=2)
    mip1_psnr = round(compute_psnr(gt_mip1, pred_mip1), 3)
    mip2_psnr = round(compute_psnr(gt_mip2, pred_mip2), 3)

    # Package size estimate: real exported latent bytes (+ approx 1/3 mip overhead + tiny 256px BC1 fallback + weights)
    raw_chunks = bytearray()
    if isinstance(pyramid, DiffBC1Pyramid):
        for b in pyramid.export_all_bc1():
            raw_chunks.extend(b)
    else:
        for arr in pyramid.export_u8_arrays():
            raw_chunks.extend(arr.tobytes())
    # Include safety fallback 256x256 BC1 raw size + MLP FP32 weights
    shader_cost = analyze_dx11_mlp_cost(pyramid.out_channels, hidden_dims, 11, activation, num_taps)
    # Approximate mip chain package contribution (~1.333x base compressed size for high-entropy latents)
    pkg_base = estimate_package_sizes(bytes(raw_chunks))
    mip_mult = 4.0 / 3.0
    pkg_zlib_mib = (pkg_base["zlib_fast_bytes"] * mip_mult + SAFETY_FALLBACK_256_BC1_BYTES * 0.6 + shader_cost["params_total"] * 4) / MIB
    pkg_lzma_mib = (pkg_base["lzma_bytes"] * mip_mult + SAFETY_FALLBACK_256_BC1_BYTES * 0.5 + shader_cost["params_total"] * 4) / MIB

    vram_2k = total_vram_bytes(tex_specs_2k, include_safety_fallback=True)
    vram_4k = total_vram_bytes(tex_specs_4k, include_safety_fallback=True)

    if save_weights_path is not None:
        save_weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "name": name,
            "pyramid_type": pyramid_type,
            "pyramid_cfg": pyramid_cfg,
            "in_dim": pyramid.out_channels,
            "hidden_dims": hidden_dims,
            "out_dim": 11,
            "activation": activation,
            "mlp_state": {k: v.cpu() for k, v in model.mlp.state_dict().items()},
        }, save_weights_path)
        # Also save a small test sample of latent + expected output for HLSL parity testing
        with torch.no_grad():
            test_z = torch.linspace(0.05, 0.95, pyramid.out_channels, device=device).unsqueeze(0)
            test_y_fp32 = model.mlp(test_z).squeeze(0).cpu().tolist()
            test_y_fp16 = model.mlp.forward_fp16_weights(test_z).squeeze(0).cpu().tolist()
        (save_weights_path.with_suffix(".parity.json")).write_text(json.dumps({
            "test_input": test_z.squeeze(0).cpu().tolist(),
            "expected_output_fp32": test_y_fp32,
            "expected_output_fp16": test_y_fp16,
        }, indent=2))

    rec = {
        "name": name,
        "kind": "Neural",
        "description": desc,
        "pyramid_type": pyramid_type,
        "pyramid_cfg": pyramid_cfg,
        "train_mips": train_mips,
        "steps": steps,
        "train_sec": round(train_sec, 2),
        "vram_2k_mib": round(vram_2k / MIB, 3),
        "vram_4k_mib": round(vram_4k / MIB, 3),
        "pkg_2k_zlib_fast_mib": round(pkg_zlib_mib, 3),
        "pkg_2k_lzma_mib": round(pkg_lzma_mib, 3),
        "metrics_mip0": metrics_fp32,
        "metrics_mip0_fp16": metrics_fp16,
        "mip1_psnr": mip1_psnr,
        "mip2_psnr": mip2_psnr,
        "shader_cost": shader_cost,
    }
    print(
        f"[NN] {name:24s} | 2K={rec['vram_2k_mib']:5.2f} MiB (4K={rec['vram_4k_mib']:5.2f}) | "
        f"All={metrics_fp32['overall_psnr']:.2f} (fp16={metrics_fp16['overall_psnr']:.2f}) dB | "
        f"Alb={metrics_fp32['albedo_psnr']:.2f} ({metrics_fp32['albedo_ssim']:.4f}) | "
        f"Nrm={metrics_fp32['normal_ang_err_deg']:.2f} deg | Mip1={mip1_psnr:.2f} | {train_sec:.1f}s"
    )
    return rec, pred_fp32


def save_case_a_visuals(
    gt11: np.ndarray,
    recons: dict[str, np.ndarray],
    results: list[dict],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Pick a high-detail 384x384 crop spanning seam + leather + glowing pipe + denim boundary (around center)
    # And a second 384x384 crop on fine denim weave + metal scratches
    crops = [
        ("seam_leather_pipe", 832, 832, 384),
        ("denim_weave", 256, 1280, 384),
    ]
    selected = [
        ("Ground Truth (2K)", gt11),
        ("BC7/5/1 Opt 2K (14.0 MiB)", recons["BC_Packed_Opt_2K"]),
        ("BC7/5/1 Half 1K (3.5 MiB)", recons["BC_Packed_Half_1K"]),
        ("TSNC-High BC1 (6.7 MiB)", recons["TSNC_High_BC1_32x32"]),
        ("TSNC-Low24 BC1 (3.6 MiB)", recons["TSNC_Low_BC1_24x24_SiLU"]),
        ("VRC-RGBA8 2L (6.7 MiB)", recons["VRC_RGBA8_2L_24_SiLU"]),
    ]

    for crop_name, y0, x0, cs in crops:
        fig, axes = plt.subplots(3, len(selected), figsize=(3.2 * len(selected), 9.6), dpi=130)
        row_labels = ["Albedo RGB", "Normal (XY->RGB)", "ORM (AO/Rough/Met)"]
        for col_idx, (title, arr) in enumerate(selected):
            alb = np.clip(arr[y0 : y0 + cs, x0 : x0 + cs, 0:3], 0, 1)
            nxy = np.clip(arr[y0 : y0 + cs, x0 : x0 + cs, 3:5], 0, 1)
            nx, ny = nxy[..., 0] * 2 - 1, nxy[..., 1] * 2 - 1
            nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0)) * 0.5 + 0.5
            nrm = np.stack([nxy[..., 0], nxy[..., 1], nz], axis=-1)
            orm = np.clip(arr[y0 : y0 + cs, x0 : x0 + cs, 5:8], 0, 1)

            for row_idx, panel in enumerate([alb, nrm, orm]):
                ax = axes[row_idx, col_idx]
                ax.imshow(panel)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(title, fontsize=9.5, fontweight="bold")
                if col_idx == 0:
                    ax.set_ylabel(row_labels[row_idx], fontsize=10, fontweight="bold")

        plt.tight_layout(pad=0.6)
        plt.savefig(OUT_DIR / f"crop_{crop_name}.png", bbox_inches="tight")
        plt.close(fig)

    # Rate-Distortion Curve (VRAM MiB vs Overall PSNR & Albedo PSNR)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    bc_rows = [r for r in results if r["kind"] == "BC_Baseline"]
    nn_bc1 = [r for r in results if r["kind"] == "Neural" and r.get("pyramid_type") == "bc1" and not r.get("train_mips")]
    nn_q = [r for r in results if r["kind"] == "Neural" and r.get("pyramid_type") == "quant"]

    for ax, metric_key, ylabel in [
        (ax1, "overall_psnr", "Overall 11-Channel PBR PSNR (dB)"),
        (ax2, "albedo_psnr", "Albedo RGB PSNR (dB)"),
    ]:
        bc_sorted = sorted(bc_rows, key=lambda r: r["vram_2k_mib"])
        ax.plot(
            [r["vram_2k_mib"] for r in bc_sorted],
            [r["metrics_mip0"][metric_key] for r in bc_sorted],
            "o-", color="#d95f02", lw=2.2, ms=7, label="Conventional BC7/BC5/BC1 + Packing"
        )
        for r in bc_sorted:
            ax.annotate(r["name"].replace("BC_", ""), (r["vram_2k_mib"], r["metrics_mip0"][metric_key]),
                        textcoords="offset points", xytext=(5, -12), fontsize=7.5, color="#9e4200")

        ax.scatter(
            [r["vram_2k_mib"] for r in nn_bc1],
            [r["metrics_mip0"][metric_key] for r in nn_bc1],
            s=85, marker="s", color="#1b9e77", zorder=5, label="Neural BC1 Pyramid (TSNC-style)"
        )
        for r in nn_bc1:
            ax.annotate(r["name"].replace("_BC1", ""), (r["vram_2k_mib"], r["metrics_mip0"][metric_key]),
                        textcoords="offset points", xytext=(6, 5), fontsize=7.5, color="#0d6b4f")

        ax.scatter(
            [r["vram_2k_mib"] for r in nn_q],
            [r["metrics_mip0"][metric_key] for r in nn_q],
            s=90, marker="^", color="#7570b3", zorder=5, label="Neural Uncompressed RGBA8 Pyramid"
        )
        for r in nn_q:
            ax.annotate(r["name"].replace("VRC_", ""), (r["vram_2k_mib"], r["metrics_mip0"][metric_key]),
                        textcoords="offset points", xytext=(6, -11), fontsize=7.5, color="#4a4482")

        ax.set_xlabel("VRChat Texture Memory at 2K w/ Mipmaps (MiB)  [4K = 4x]", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle("Case A: 11-Channel PBR Outfit Atlas — Rate-Distortion vs. Real BC7/BC5/BC1 Baselines", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "case_a_rd_curve.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Case A visuals to {OUT_DIR}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_case_a()
    gt11 = data["target11"]

    results, recons = run_bc_baselines(data)

    neural_configs = [
        dict(
            name="TSNC_High_BC1_32x32",
            desc="Intel TSNC High: 4x BC1 {1,1,2,2}, 3L MLP 12->32->32->11 SiLU",
            pyramid_type="bc1", pyramid_cfg=[1, 1, 2, 2],
            hidden_dims=[32, 32], activation="silu", steps=2500, train_mips=False,
            save_weights_path=OUT_DIR / "weights_tsnc_high_32x32.pt",
        ),
        dict(
            name="TSNC_Low_BC1_16x16_ReLU",
            desc="Intel TSNC Low: 4x BC1 {1,2,4,8}, 3L MLP 12->16->16->11 ReLU",
            pyramid_type="bc1", pyramid_cfg=[1, 2, 4, 8],
            hidden_dims=[16, 16], activation="relu", steps=2500, train_mips=False,
        ),
        dict(
            name="TSNC_Low_BC1_24x24_SiLU",
            desc="VRC-Tuned TSNC: 4x BC1 {1,2,4,8}, 3L MLP 12->24->24->11 SiLU",
            pyramid_type="bc1", pyramid_cfg=[1, 2, 4, 8],
            hidden_dims=[24, 24], activation="silu", steps=2500, train_mips=False,
            save_weights_path=OUT_DIR / "weights_tsnc_low_24x24.pt",
        ),
        dict(
            name="TSNC_Low_MipAware_24x24",
            desc="Mip-Trained TSNC: 4x BC1 {1,2,4,8}, 3L MLP 12->24->24->11 SiLU (Mip 0..3)",
            pyramid_type="bc1", pyramid_cfg=[1, 2, 4, 8],
            hidden_dims=[24, 24], activation="silu", steps=2500, train_mips=True,
        ),
        dict(
            name="VRC_RGBA8_2L_24_SiLU",
            desc="Tiny RGBA8 (2 taps): 1024+512 RGBA8, 2L MLP 8->24->11 SiLU",
            pyramid_type="quant", pyramid_cfg=[(2, 4), (4, 4)],
            hidden_dims=[24], activation="silu", steps=2500, train_mips=False,
        ),
        dict(
            name="VRC_RGBA8_3L_32_SiLU",
            desc="Tiny RGBA8 (2 taps): 1024+512 RGBA8, 3L MLP 8->32->32->11 SiLU",
            pyramid_type="quant", pyramid_cfg=[(2, 4), (4, 4)],
            hidden_dims=[32, 32], activation="silu", steps=2500, train_mips=False,
        ),
        dict(
            name="VRC_RGBA8_512x2_3L_24",
            desc="Ultra-Tiny RGBA8 (2 taps): 2x 512 RGBA8, 3L MLP 8->24->24->11 SiLU",
            pyramid_type="quant", pyramid_cfg=[(4, 4), (4, 4)],
            hidden_dims=[24, 24], activation="silu", steps=2500, train_mips=False,
        ),
    ]

    for cfg in neural_configs:
        rec, pred = train_neural_case_a(gt11, **cfg)
        results.append(rec)
        recons[cfg["name"]] = pred

    (OUT_DIR / "case_a_results.json").write_text(json.dumps(results, indent=2))
    save_case_a_visuals(gt11, recons, results)
    print("CASE A COMPLETE.")


if __name__ == "__main__":
    main()
