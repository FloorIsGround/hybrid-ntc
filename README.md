# VRC Hybrid Laplacian NTC: Reproducible Prototype & Guide

A general-purpose, open, reproducible prototype for compressing **multi-variant PC VRChat avatar textures** (4–16+ UV-aligned outfit colorways/designs) into **DX11 Shader Model 5.0** textures and shaders, **eliminating the moving-camera distance shimmer** that plagues pure neural texture compression while dramatically outperforming conventional downscaling.

> **100% CC0-verified & publishable:** All scripts, benchmarks, shaders, and comparison visuals in this repository use CC0 Poly Haven textures and procedural motifs (see [`ASSETS_LICENSE.md`](ASSETS_LICENSE.md)). Code is MIT-licensed ([`LICENSE`](LICENSE)). No private or third-party licensed avatar assets are included.

---

## 1. Why Pure Neural Texture Compression Shimmers on Moving Cameras

When evaluating conventional conditioned neural texture codecs (4 differentiable BC1 latent textures + tiny ReLU MLP) across continuous zoom/pan camera trajectories, three compounding mechanisms drive coarse-mip flicker (`Mip 3–6`, `256² → 32²`):

1. **Coarse-Mip BC1 4×4 1D-Line Collapse:** At Mip 0 (`2048²`), a 4×4 BC1 block spans ~2 mm of cloth, so 3 packed latent channels fit cleanly along one 1D line segment per block. At Mip 5 (`64²`), one 4×4 BC1 block spans `128×128` original texels across *all* packed designs simultaneously. A 1D BC1 line segment physically cannot represent 3 uncorrelated 2D patterns at once, injecting spatially uncorrelated white noise across texels and mip levels.
2. **Non-Commutativity of `Decode(MLP(filter(z)))` vs. `filter(Decode(MLP(z)))`:** Hardware bilinear/trilinear filtering averages latents *before* the nonlinear ReLU MLP and color curve, whereas standard sRGB textures filter in **linear light**. On high-contrast dark cloth with bright motifs (e.g., white stars on black denim), convex ReLU dead zones + output clamping + sRGB/quadratic curve curvature cause large downward midpoint sags between texel centers.
3. **Frozen-MLP Subpixel Calibration Ripple:** Trying to fix midpoint sag by calibrating coarse BC1 mips with a frozen nonlinear MLP forces exact texel centers to overshoot upward (`+5` to `+10` RGB levels), baking an egg-crate ripple into every coarse texel cell that flickers whenever the camera pans or zooms.

---

## 2. The Solution: Laplacian Residual Hybrid Mip-Split NTC

Instead of asking a neural codec to fight coarse-mip BC1 physics, **Hybrid Laplacian NTC** splits the mip pyramid cleanly where each representation is strongest:

```text
  Camera Distance (DX11 Hardware LOD from ddx/ddy)
  ├── Close / Mirror (Mip 0 for 1024² split, or Mip 0..1 for 512² split)
  │     ntcLin = SrgbToLinear(saturate(CoarseBase(u, v, variant) + MLP_detail(Lat0..3, variant)))
  │     outLin = lerp(baseLin, ntcLin, saturate(split_mip - lod))
  │     • 100% of neural BC1 latents + MLP focus ONLY on zero-mean high-frequency detail
  │     • When coarse=1024px (split_mip=1), Lat0..Lat3 export as single-mip (Mip 0 only),
  │       saving 25% latent VRAM and sampling via SampleLevel(..., 0) with zero exp2 clamp ALU
  │     • SVD-initialized per-variant linear skip + ReLU residual (automatic for any N variants)
  │     • Patchwork hard-edge importance sampling (30% of samples mined from top-20% edges)
  │     • Optional direct reprojection-consistency loss, spike-hinge loss, and midpoint-aware BC1 refine
  │
  ├── Smooth Transition (1 octave: Mip 0.0 → 1.0 for 1024² split, or Mip 1.0 → 2.0 for 512²)
  │     • Exact linear-light trilinear fade into native CoarseArray
  │
  └── Mid / Far / Crowded Instances (lod >= split_mip)
        [branch] skips ALL 4 latent reads and the ENTIRE MLP!
        • Compiled DX11 ps_5_0 far branch = 3 instructions, 1 coarse tap, 0 neural ops
        • Exact 0.0000 distance/motion shimmer, matches Native 2K BC1 GPU cost (0.035 ms at 25% VR cov)
```

**Why this costs so little VRAM:**
For 8 variants, an entire native sRGB BC1 `Texture2DArray` costs **`1.333 MiB`** at `512²` (`Mip 2..11`) or **`5.333 MiB`** at `1024²` (`Mip 1..11`). Because `_CoarseArray` is already in VRAM for distance stability, reusing it as the **Laplacian base layer** at Mip 0 is **0 extra bytes of VRAM**. At `1024²` (`split_mip=1`), `Lat0..Lat3` never need Mips 1–11, dropping 25% of latent VRAM so `Low + 1024px` (`8.03 MiB`) costs the exact same VRAM as `High + 512px` (`8.04 MiB`) while delivering `0.0000` error from Mip 1 to infinity.

---

## 3. Verified CC0 Benchmark Results (RTX 4070 Ti)

### Benchmark A: CC0 8-Variant High-Contrast Shimmer-Stress Garment (`2048²`, ~79% UV coverage)
Includes pure black denim + bright white stars (`v1`), inverted light denim + black stars (`v0`), crimson/oxblood twill, arctic camo, distressed grunge, ombre fade, and thin crisp monochrome graphics (`v7`).

| Method (All 8 Variants) | VRChat VRAM | Mip 0 PSNR | Mip 0 MAE (`v1`) | Near Motion Reproj (`M0→1.5`) | Near `>10px` | Transition Reproj (`M1.85→3.85`) | Far Reproj (`M4→5`) | Far `>10px` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native 2K BC7 *(unpacked)* | 42.67 MiB | - | - | - | - | - | - | - |
| Native 2K BC1 *(reference)* | 21.33 MiB | ∞ | 0.00 | 0.000 | 0.000% | 0.000 | 0.000 | 0.000% |
| **1K BC1 Control** | **5.33 MiB** | **26.67 dB** | **5.14** | 0.519 | 0.486% | 0.000 | 0.000 | 0.000% |
| Pure Legacy NTC + Mipfit *(baseline)* | 6.71 MiB | 36.04 dB | 2.35 (1.39) | - | - | 1.101 *(1.61%)* | **1.979** | **4.005%** |
| **Laplacian 512px Low** *(`< 1K BC1 VRAM!`)* | **4.92 MiB** | **34.65 dB** | 2.59 (1.29) | 0.809 | - | **0.051** *(0.000%)* | **0.000** | **0.000%** |
| **Laplacian 512px High** *(8 MiB static winner)* | **8.04 MiB** | **38.12 dB** | 1.77 (0.93) | 0.679 | 0.610% | **0.028** *(0.000%)* | **0.000** | **0.000%** |
| **Laplacian 1024px Low** *(8 MiB motion winner)* | **8.03 MiB** | **36.62 dB** | 2.09 (1.08) | **0.319** | **0.179%** | **0.000** *(0.000%)* | **0.000** | **0.000%** |
| **Laplacian 1024px High** *(Recommended)* | **10.38 MiB** | **39.58 dB** | **1.50 (0.87)** | **0.259** | **0.151%** | **0.000** *(0.000%)* | **0.000** | **0.000%** |
| **Laplacian 1024px High + Reproj/Spike** | **10.38 MiB** | **39.19 dB** | 1.64 (0.97) | 0.269 | **0.118%** *(−22%)* | **0.000** *(0.000%)* | **0.000** | **0.000%** |
| **Laplacian 1024px Ultra (`w=32`)** *(Near-Lossless)* | **13.38 MiB** | **41.61 dB** | **1.24 (0.73)** | **0.231** | **0.097%** | **0.000** *(0.000%)* | **0.000** | **0.000%** |

### Benchmark B: CC0 8-Colorway Full-Color Techwear Wardrobe (`data/case_b1_wardrobe_8variants`)
- **Conventional 1K BC1 (`5.33 MiB`):** Mip 0 = `24.45 dB` (`10.40 MAE`), Near Motion Reproj = `1.073` (`1.87% >10px`).
- **Laplacian 512px High (`8.04 MiB`):** Mip 0 = **`39.12 dB`** (`+14.67 dB` over 1K BC1), Near Motion Reproj = `0.886` (`0.45% >10px`, 4.2× fewer flickers), Transition = `0.069` (`0.000% >10px`), Far = `0.0000`.
- **Laplacian 1024px Low (`8.03 MiB`):** Mip 0 = **`35.62 dB`** (`+11.17 dB` over 1K BC1), Near Motion Reproj = **`0.487`** (**`0.217% >10px`**, **8.6× fewer flickers than 1K BC1!**), Transition = **`0.0000`**, Far = **`0.0000`**.

### Benchmark C: Real Unity 2022.3.22f1 + VRChat SDK 3.10.6 `.vrca` & Hardware RTX 4070 Ti DX11 `ps_5_0` Perf
All 7 variants were built offline into real Win64 `.vrca` bundles on a rigged CC0 procedural Humanoid mannequin, audited with exact VRChat `mip_bytes()` accounting + SHA-256 BC1 payload checks, disassembled with Unity's `D3DCompiler_47.dll`, and timed with hardware `D3D11_QUERY_TIMESTAMP` on an RTX 4070 Ti via Wine64 + DXVK 2.6.2 ([`docs/dx11_perf_report.md`](docs/dx11_perf_report.md)):

| Variant | VRC SDK Rank | Exact VRAM | `.vrca` Download | BC1 Bit-Exact | `ps_5_0` Ops / Temps / Spills | Close GPU (`Mip 0`, 25% / 100% VR) | Transition GPU (`Mip 1.5`, 25% / 100%) | Far GPU (`Mip 3.0`, 25% / 100%) |
|---|---|---:|---:|---|---|---:|---:|---:|
| Native 2K BC1 | Excellent | 21.33 MiB | 7.49 MiB | PASS | 143 / 9 / 0 | 0.035 / 0.137 ms | 0.035 / 0.138 ms | 0.035 / 0.137 ms |
| Pure Legacy NTC | Excellent | 6.71 MiB | 4.94 MiB | PASS | 293 / 9 / 0 | 0.095 / 0.392 ms | 0.096 / 0.397 ms | 0.100 / 0.397 ms |
| **Laplacian 512px High** | Excellent | 8.04 MiB | 4.93 MiB | PASS | 462 / 19 / 0 | 0.162 / 0.660 ms | 0.169 / 0.672 ms | **0.036 / 0.143 ms** |
| **Laplacian 1024px Low** | Excellent | 8.03 MiB | 3.80 MiB | PASS | 456 / 19 / 0 | 0.162 / 0.671 ms | **0.035 / 0.141 ms** | **0.035 / 0.141 ms** |
| **Laplacian 1024px High** | Excellent | **10.38 MiB** | 5.57 MiB | PASS | 456 / 19 / 0 | 0.161 / 0.666 ms | **0.035 / 0.142 ms** | **0.035 / 0.143 ms** |

- **73/73 BC1 DDS payloads survived SHA-256 byte-for-byte** inside the built `.vrca` files (zero Unity recompression).
- **Zero register spills (`dcl_indexableTemp = 0`)**; dynamic `[branch]` strictly isolates all 4 latent taps + MLP (far branch = **3 instructions, 1 tap, 0 neural ops**).
- **`High + 1024px` drops −79% GPU frame time already at `Mip 1.5`** to **`0.035 ms`** (25% VR coverage), matching Native 2K BC1 (`0.035 ms`), and achieves **`0.000` temporal MAE** across Transition and Far in real Unity 3D Vulkan captures ([`docs/media/unity_3d_comparison.png`](docs/media/unity_3d_comparison.png)).

![Real Unity 3D Moving-Camera Comparison](docs/media/unity_3d_comparison.png)

![RTX 4070 Ti D3D11 GPU Timing Benchmark](docs/media/gpu_timing_chart.png)

![CC0 Quantitative Pareto & Shimmer Proof](docs/media/shimmer_and_pareto.png)

![CC0 Close-Up Detail & 5x Error Maps](docs/media/closeup_comparison.png)

### Moving-Camera Comparison Videos
- **Transition Seam Microscope (`Mip 1.0 → 2.5` on `v1_black_stars`):** [`transition_seam_motion.mp4`](docs/media/transition_seam_motion.mp4)
- **Full Distance Sweep (`Mip 0.5 → 5.0` on `v7_mono_graphics`):** [`full_distance_sweep.mp4`](docs/media/full_distance_sweep.mp4)
- **Unity 3D Curved Mannequin Motion Sweep:** [`unity_3d_motion_sweep.mp4`](docs/media/unity_3d_motion_sweep.mp4)

---

## 4. Quickstart for Creators & Agents

All commands run offline using Python (`pip install -r requirements.txt`, with PyTorch + `etcpak` + `texture2ddecoder`).

### Step 0: Optional Offline CC0 Demo Dataset (No Avatar Assets Needed)
```bash
python examples/generate_cc0_demo.py --output-dir demo_data/cc0_garment_8var
```

### Step 1: Pre-Flight Analysis (Should you use NTC on this outfit?)
```bash
python vrc_hybrid_ntc.py analyze --input-dir /path/to/variant_pngs --mask /path/to/uv_mask.png
```
**Decision Rule:**
- **< 4 variants or single toon face/eyes/lace/micro-barcodes:** Keep conventional BC7/BC1.
- **4–16 UV-aligned outfit variants (`2048²` or `4096²`):**
  - **Best all-around (zero transition/far error + native GPU cost from Mip 1.5+):** `--preset high --coarse-size 1024 --width 24` (`10.38 MiB` for 8×2K; 2.06× vs 2K BC1, 4.11× vs 2K BC7). Add `--reproj-weight 0.50 --spike-weight 4.0 --bilerp-refine 0.50` to cut close-up `>10px` edge sparkles by −22%.
  - **Balanced 8 MiB (motion + GPU speed priority):** `--preset low --coarse-size 1024 --width 24` (`8.03 MiB` for 8×2K)
  - **Balanced 8 MiB (max static Mip 0 sharpness):** `--preset high --coarse-size 512 --width 24` (`8.04 MiB` for 8×2K)
  - **Tightest budget (`< 1K BC1` VRAM!):** `--preset low --coarse-size 512 --width 24` (`4.92 MiB` for 8×2K)
  - **Hero / near-lossless close-ups:** `--preset ultra --coarse-size 1024 --width 32` (`13.38 MiB` for 8×2K, `41.61 dB`, `< 0.1%` near sparkles)

### Step 2: Encode & Export DDS + DX11 SM 5.0 Shader
```bash
python vrc_hybrid_ntc.py encode \
  --input-dir /path/to/variant_pngs \
  --mask /path/to/uv_mask.png \
  --output-dir /path/to/output_bundle \
  --preset high \
  --mode laplacian_srgb \
  --activation relu \
  --width 24 \
  --coarse-size 1024 \
  --steps 7000 \
  --hard-frac 0.30 \
  --refine-passes 3
```
*(By default, `--input-row-order top_down` with `--flip-y` ON flips standard top-down PNGs from Blender/Substance/Krita into Unity's bottom-up `Texture2D.LoadRawTextureData` row order so they align with standard mesh UVs and `_BumpMap`. Pass `--input-row-order unity_bottom_up` if your inputs were already extracted in Unity's raw bottom-up row order.)*

This exports a self-contained bundle folder (~2 minutes on an RTX 4070 Ti):
- `Lat0.dds .. Lat3.dds`: bit-exact DX11 DXT1 linear latent maps (Mip 0 only at `--coarse-size 1024`)
- `CoarseArray/v00_*.dds ..`: bit-exact native sRGB DXT1 coarse mip chains (`1024²`, `512²`, or `256²`)
- `Fallback_256.dds`: mandatory `43.7 KiB` `_MainTex` VRChat shader-blocked fallback
- `VRC_HybridNTC_Decoder.cginc`: FP16-rounded baked constants (0 B VRAM, zero `dcl_indexableTemp`)
- `VRC_HybridNTC_Wardrobe.shader`: VRChat PC VR-ready Unity 2022.3 / DX11 SM 5.0 PBR shader (NTC in `ForwardBase`, zero-NTC native `_CoarseArray` in `ForwardAdd`, zero-NTC `ShadowCaster`)
- `bundle_manifest.json`: exact VRAM accounting, row order, & SHA-256 checksums

### Step 3: Verify Quality, Shimmer, & C++ HLSL Parity
```bash
python vrc_hybrid_ntc.py verify --bundle-dir /path/to/output_bundle
```
Supports both single-bank (`bundle_manifest.json`) and multi-bank (`multibank_manifest.json`) bundles. Outputs `verification_report.json` checking:
1. Exact VRChat `mip_bytes()` VRAM breakdown (and DDS / `WeightLUT` SHA-256 verification).
2. Per-mip (`Mip 0..6`) Center, Bilinear-Midpoint, and Trilinear-Midpoint error (single-bank).
3. Three 21-frame continuous-zoom + subpixel-pan moving-camera world-space reprojection trajectories (`Near M0→1.5`, `Transition M1.85→3.85`, `Far M4→5`).
4. Direct `g++ -std=c++17 -O2` compilation & execution parity of the generated `.cginc` (`max_abs_diff < 1e-5`).

### Step 4: Optional Multi-Bank Packing (Full Multi-Garment Wardrobes)
To pack multiple garment families (e.g., Tops, Jeans, Pajamas, each trained on its own UV layout) into one shared `Texture2DArray` shader without multiplying texture slots:
```bash
python vrc_hybrid_ntc.py pack-banks \
  --banks /path/to/bank0 /path/to/bank1 /path/to/bank2 \
  --output-dir /path/to/multibank_bundle \
  --weight-mode auto   # auto selects lut for multi-bank; icb available explicitly
```
- Packs `Lat0..Lat3` into four `Texture2DArray`s (1 slice per bank) + one unified `CoarseArray` (`Texture2DArray`) + `VRC_HybridNTC_MultiBank.cginc` (with automatic `kMbVarToBank` lookup so creators drive a single `_VariantIndex`) + `VRC_HybridNTC_MultiBank.shader` (full stereo-instanced `UNITY_BRDF_PBS` in `ForwardBase`, zero-NTC native `_CoarseArray` in `ForwardAdd`, zero-NTC `ShadowCaster`).
- **Why `--weight-mode lut` (`RGBAHalf` `WeightLUT`) is the default for multi-bank** (verified via Unity's `D3DCompiler_47` + RTX 4070 Ti `D3D11_QUERY_TIMESTAMP` + live Unity 2022.3 Win64 bundle build):

| Multi-Bank Mode (RTX 4070 Ti D3D11) | Weight Storage | FXC Compile (2 shaders) | Close `Mip 0` (25% / 100% VR) | Transition `Mip 1.5` (25% / 100%) | Far `Mip 3.0` (25% / 100%) | GPU & Unity Parity (`icb` vs `lut`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 2-Bank `icb` *(16 variants)* | `12.5 KiB` ICB (`0 B` VRAM) | `9.68 s` | `0.740 / 2.761 ms` | `0.011 / 0.044 ms` | `0.009 / 0.039 ms` | baseline |
| **2-Bank `lut`** *(16 variants)* | **`36.0 KiB`** `RGBAHalf` | **`0.35 s`** *(27× faster)* | **`0.442 / 1.774 ms`** *(−40%)* | `0.012 / 0.048 ms` | `0.010 / 0.039 ms` | **`0.00e+00`** |
| 4-Bank `icb` *(32 variants)* | `24.9 KiB` ICB (`0 B` VRAM) | `18.98 s` | `0.760 / 3.008 ms` | `0.010 / 0.042 ms` | `0.010 / 0.039 ms` | baseline |
| **4-Bank `lut`** *(32 variants)* | **`72.0 KiB`** `RGBAHalf` | **`0.35 s`** *(54× faster)* | **`0.442 / 1.778 ms`** *(−42%)* | `0.012 / 0.048 ms` | `0.010 / 0.039 ms` | **`0.00e+00`** |

- `WeightLUT.rgba16f` (`RGBAHalf`) survived **SHA-256 bit-exact** inside a Unity 2022.3.22f1 Win64 AssetBundle, matched `icb` to **`0.000E+000`** in both raw D3D11 and live Unity `Camera.Render` readbacks across banks, removes DX11's `64 KiB` ICB limit, and eliminates OpenGLCore/Vulkan large-constant warnings.

### Step 5: One-Click Unity 2022.3 Import & Demo Preview (Single-Bank & Multi-Bank)
Copy [`unity/Editor/ImportHybridNTC.cs`](unity/Editor/ImportHybridNTC.cs) (and optionally [`unity/Editor/HybridNTCDemoPreview.cs`](unity/Editor/HybridNTCDemoPreview.cs)) into any `Assets/Editor/` folder in your Unity 2022.3 project, then run:
- **`Tools → VRC Hybrid NTC → Import Bundle Folder...`:** Auto-detects single-bank (`bundle_manifest.json`) or multi-bank (`multibank_manifest.json`), loads DDS DXT1 blocks verbatim (zero PNG recompression), preserves existing asset GUIDs & material tweaks on reimport, sets Linear (`sRGB=OFF`) + Streaming OFF on `Lat0..Lat3`, packs `CoarseArray/*.dds` in exact manifest order, imports `WeightLUT.rgba16f` as point-filtered `RGBAHalf` when `weight_mode == "lut"`, wires `_MainTex` to `Fallback_256`, and creates/updates the material.
- **`Tools → VRC Hybrid NTC → Create Demo Preview Scene`:** Optional zero-copyright procedural curved cloth swatch scene so you can test the imported material in Unity without an avatar model or VRChat SDK.

---

## 5. Verification Boundaries & Next Steps

- **Verified:**
  - Exact BC1 DDS byte round-trip (`0.00/255` vs `texture2ddecoder`) and **73/73 SHA-256 bit-exact survival** inside compiled Win64 `.vrca` bundles built via Unity 2022.3.22f1 + VRChat SDK 3.10.6 (offline, blank blueprint, `Excellent` rank).
  - Live Win64 DX11 `ps_5_0` bytecode disassembly via Unity's `D3DCompiler_47.dll` (`0` register spills, clean 3-instruction `[branch]` far isolation) + real RTX 4070 Ti `D3D11_QUERY_TIMESTAMP` frame-time benchmarks via Wine64 + DXVK 2.6.2 (`< 0.00032/255` hardware-input MLP parity; `0.00e+00` `icb` vs. `lut` parity on both D3D11 and Unity `Camera.Render`).
  - Real Unity 3D Vulkan moving-camera captures ([`docs/media/unity_3d_motion_sweep.mp4`](docs/media/unity_3d_motion_sweep.mp4)) and direct `g++` HLSL parity (`≤ 1.2e-7`).
- **Remaining for live VRChat testing:** Native Windows VRChat headset client mirror & crowded-instance profiling, plus optional Poiyomi shader module integration.
- **Platform scope:** PC VRChat only (DX11 SM 5.0); VRChat Quest/Android forbids custom shaders.
- **Repository layout & licensing:** Core CLI in [`vrc_hybrid_ntc.py`](vrc_hybrid_ntc.py), Unity Editor tools in [`unity/Editor/`](unity/Editor/), offline CC0 demo & visual report generators in [`examples/`](examples/), DX11 hardware timing report in [`docs/dx11_perf_report.md`](docs/dx11_perf_report.md), Phase 1 foundational study in [`research/`](research/README.md), code under [`LICENSE`](LICENSE) (MIT), and media provenance in [`ASSETS_LICENSE.md`](ASSETS_LICENSE.md) (CC0 1.0).
