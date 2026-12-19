# V3 Per-Tile Bilinear BC5 NTC — Architecture, Benchmarks & DX11 Hardware Report

This report documents the empirical discovery, ablations, compiled Win64 DX11 `ps_5_0` bytecode audit, and measured **RTX 4070 Ti** hardware GPU timings behind **V3 Per-Tile Bilinear BC5 NTC** (`vrc_bc5_ntc.py`), which replaces V2's BC1+MLP codec (`vrc_hybrid_ntc.py`) for BC7-grade and near-lossless 8-bit PNG quality.

> **100% CC0 datasets only:** All numbers below were measured on CC0 datasets (`case_b1_wardrobe_8variants`, `cc0_shimmer_stress_8var`, and Phase 1 `case_a_pbr_11ch`) evaluated strictly against **lossless 8-bit PNG** targets using real decoded DX11 `BC5_UNORM`, `BC7_UNORM_SRGB`, and `BC1` bytes.

---

## 1. Why V2 (BC1 + MLP) Hit a Quality & Speed Ceiling

V2 Hybrid Laplacian NTC solved coarse-mip shimmer and comfortably beat 1K BC1, but hit two fundamental ceilings when measured against **lossless 8-bit PNG** rather than BC1:

1. **BC1 1D-Line Latent Bottleneck (~32–35 dB vs. PNG):** Every 4×4 BC1 block projects 3 orthogonal latent channels onto a single 1D line segment in RGB565 space. That caps quality around Native 2K BC1 (`32.7–35.7 dB` vs. PNG) — ~15–18 dB short of Native 2K BC7 (`48.3–53.1 dB`).
2. **Nonlinear MLP Compute Cost (`0.158 ms` at 25% VR):** Evaluating a width-24 ReLU MLP per close-up pixel takes `456` `ps_5_0` instructions (`285` MADs, `19` temp registers, `2.4 KiB` ICB or `WeightLUT` reads).

---

## 2. The V3 Architecture: Per-Tile Bilinear Basis + Differentiable `BC5_UNORM`

Instead of forcing one global nonlinear MLP to reconstruct every local pattern on an entire `2048²` garment from BC1 blocks, V3 uses **spatial specialization + independent per-channel BC5 quantization**:

```text
  Residual(u, v, variant) = bias(u, v) + Σ_{d=0..D-1} W_d(u, v) * (z_d(u, v) - 0.5)
  Output_sRGB(u, v)       = saturate(LinearToSrgb(CoarseBC7(u, v)) + clamp(Residual, -1, 1))
```

1. **Independent Per-Channel `BC5_UNORM` (`RGTC2`) Latents (`D = 4, 6, 8` = `2, 3, 4 × BC5`):**
   - Each BC5 block stores **two completely independent 8-bit endpoint + 3-bit (8-level) linear selector channels** with exact `floor((e0*(7-s) + e1*s + 3.5)/7) / 255` hardware reconstruction.
   - Eliminates BC1's 1D-line crosstalk and BC7's 4-channel partition contention.
   - Trained end-to-end with straight-through QAT (`DiffBC5Stack`) followed by exact per-block discrete coordinate descent (`refine_bc5_exact`) and frozen-byte basis refitting.
2. **Per-Tile Continuous Bilinear Basis Field (`64×64` `RGBA32` `UNORM` scaled, `Clamp`):**
   - Every `32×32` texel region gets its own specialized linear decoder matrix `W_d(u, v) ∈ R^3` and `bias(u, v) ∈ R^3`, stored in a tiny `64×64` `Texture2DArray` (`16 KiB/slice` in `RGBA32`, `32 KiB/slice` in `RGBAHalf`) that stays **L1-cache resident** on the GPU.
   - **Continuous bilinear interpolation (`SampleLevel(..., 0)`)** eliminates hard tile-boundary seams (`−1.03 dB` seam drop → `−0.16 dB`, visually invisible).
   - **Exact-zero `RGBA32` quantization (`q = 128 → 0.0`):** Halves basis VRAM vs. `RGBAHalf` (`0.50–0.75 MiB` for 8 variants at `D=4..6`), unpacks with a single `mad(raw, kMul, kBias)`, loses only `0.03–0.13 dB`, and runs at identical GPU speed (`0.054 ms`).
3. **Zero Nonlinear MLP (`2.9×–3.2×` Faster GPU):**
   - Ablating a `TinyMLP(width=12)` on top of the per-tile bilinear basis yielded only `+0.09 dB` on `case_b1` and `-0.17 dB` on `cc0_shimmer_stress` while tripling ALU cost. Removing the MLP cuts total `ps_5_0` instructions from `456 → 183–199` and MADs by **`−87%` (`285 → 34–38`)**.
4. **Native `BC7_UNORM_SRGB` Coarse Anchor + Mip Split (`split_mip = 1` or `2`):**
   - **`split_mip = 2` (2-Mip `BC5` `[Mip 0 + Mip 1]` over `512² BC7` coarse — Recommended Default):** Compresses **both Mip 0 (`2048²`) and Mip 1 (`1024²`)**, cutting coarse VRAM by **4×** (`2.67 MiB` vs. `10.67 MiB` for 8 variants) while maintaining `0.000` far shimmer and `< 0.11/255` transition error (`0.000% >10px`).
   - **`split_mip = 1` (1-Mip `BC5` `[Mip 0]` over `1024² BC7` coarse):** Uses native `1024² BC7` from Mip 1 outward (`0.000` transition & far shimmer; bypasses all BC5/basis reads already at `Mip 1.5`).

---

## 3. Verified CC0 Quality, Raw 8-Bit PNG Parity & Case A PBR Results

### A. CC0 8-Variant Techwear Wardrobe (`case_b1_wardrobe_8variants`, `2048²`, vs. Lossless PNG)

| Method (All 8 Variants) | VRChat VRAM | vs. 2K BC7 | Mip 0 PSNR | Mip 0 MAE | Exact `0/255` `uint8` | Within `±1/255` `uint8` |
|---|---:|---:|---:|---:|---:|---:|
| Raw Uncompressed `8×2K RGBA8` | 170.67 MiB | 0.25× | ∞ | 0.00 | 100.0% | 100.0% |
| Native 2K BC7 *(target)* | 42.67 MiB | 1.00× | **48.35 dB** | 0.65 | 51.5% | 90.1% |
| Native 2K BC1 | 21.33 MiB | 2.00× | 32.66 dB | 3.74 | — | — |
| V2 Hybrid BC1 + MLP (`1024px Low`) | 8.03 MiB | 5.31× | 31.93 dB | 4.10 | — | — |
| **V3 1-Stage `D=4` (`2×BC5`, 1-Mip + `1K BC7`)** | **18.96 MiB** | **2.25×** | **50.81 dB** *(+2.46 dB vs BC7!)* | 0.45 | — | — |
| **V3 1-Stage `D=6` (`3×BC5`, 1-Mip + `1K BC7`)** | **23.09 MiB** | **1.85×** | **52.82 dB** *(+4.47 dB vs BC7!)* | 0.35 | — | — |
| **V3 1-Stage `D=8` (`4×BC5`, `RGBA8` Basis)** | **27.00 MiB** | **1.58×** | **54.35 dB** *(+6.00 dB vs BC7!)* | **0.29** | **71.3%** | **99.2%** |
| **V3 1-Stage `D=10` (`5×BC5`, Raw Parity)** | **31.30 MiB** | **1.36×** | **55.4+ dB** | **0.25** | **75.1%** | **99.4%** |

### B. CC0 8-Variant High-Contrast Shimmer-Stress (`cc0_shimmer_stress_8var`, `2048²`, vs. Lossless PNG)

| Method (All 8 Variants) | VRChat VRAM | Mip 0 PSNR | Mip 1 PSNR | Exact `0/255` | Within `±1/255` | Near Reproj | Trans Reproj (`>10px`) | Far Reproj |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native 2K BC7 *(target)* | 42.67 MiB | **53.08 dB** | **51.5+ dB** | **76.1%** | **98.1%** | 0.14 | 0.098 (`0.000%`) | 0.000 |
| Native 2K BC1 | 21.33 MiB | 35.73 dB | — | — | — | — | — | — |
| V2 Hybrid BC1 + MLP (`1024px High`) | 10.38 MiB | 34.89 dB | — | — | — | — | 0.000 (`0.000%`) | 0.000 |
| **V3 2-Mip `D=4` (`2×BC5` + `512² BC7`, `RGBA32`)** | **13.21 MiB** | 45.6+ dB | 46.5+ dB | — | — | — | — | **0.000** |
| **V3 2-Mip `D=6` (`3×BC5` + `512² BC7`, `RGBA32`)** | **18.46 MiB** | **49.16 dB** | **49.58 dB** | — | — | **0.268** | **0.106 (`0.000%`)** | **0.000** |
| **V3 1-Mip `D=6` (`3×BC5` + `1K BC7`)** | **24.21 MiB** | **50.60 dB** | *(1K BC7)* | 67.8% | 95.7% | 0.23 | **0.000 (`0.000%`)** | **0.000** |
| **V3 1-Mip `D=8` (`4×BC5` + `1K BC7`)** | **28.70 MiB** | **52.6+ dB** | *(1K BC7)* | 73.7% | 97.6% | — | **0.000 (`0.000%`)** | **0.000** |
| **V3 1-Mip `D=10` (`5×BC5` + `1K BC7`, Raw Parity)** | **33.20 MiB** | **53.98 dB** *(beats BC7!)* | *(1K BC7)* | **78.3%** | **98.5%** | — | **0.000 (`0.000%`)** | **0.000** |

### C. Why 1-Stage 2-Mip (`Mip 0 + Mip 1`) Beats Multi-Stage Cascade & Why Mip 2 Stays Native BC7
- Comparing **1-Stage 2-Mip `BC5` (`18.46 MiB`)** vs. **2-Stage Cascade (`512→1K→2K`, `18.46 MiB`)** on `cc0_shimmer_stress_8var`:
  - **Mip 1 PSNR:** `49.58 dB` vs. `44.46 dB` (**`+5.12 dB`** better!)
  - **Near Motion Shimmer:** `−21%` lower
  - **Texture Taps & Shader Cost:** `12` taps (`0.059 ms`) vs. `18` taps (`0.070 ms`)
  - **Mip 2 (`512²`) Compression Ablation:** Pushing BC5 compression up to Mip 2 (`256²` coarse) saves only `1.25 MiB` across 8 variants while increasing transition shimmer by **`5×`**. Stopping at `split_mip = 2` (`512² BC7` coarse) is the clear sweet spot.

### D. Phase 1 Case A — 11-Channel PBR (Albedo + Normal XY + ORM + Emissive) Breakthrough
Phase 1's global MLP struggled with high-frequency tangent-space normals (`4.41°` mean angular error). Applying V3 Per-Tile Bilinear `BC5` directly to 11-channel PBR solves normal-map reconstruction completely:

| Method (`2048²` 11-Channel PBR) | VRAM | Overall PSNR vs. PNG | Mean Normal Error |
|---|---:|---:|---:|
| Phase 1 `TSNC_High` (Global MLP) | 6.70 MiB | 31.63 dB | 4.41° |
| Native `BC_Packed_Opt_2K` (BC1/BC5/BC7 mix) | 14.00 MiB | 31.17 dB | 0.95° |
| Native `BC_Naive_4×BC7_2K` | 21.33 MiB | 38.61 dB | 1.70° |
| **V3 Bilinear `64²` `2×BC5`** | **13.20 MiB** | **42.30 dB** | 1.39° |
| **V3 Bilinear `32²` `3×BC5`** | **16.90 MiB** | **44.22 dB** | **0.94°** *(matches dedicated 2K BC5!)* |

---

## 4. Compiled DX11 `ps_5_0` Bytecode Audit & Measured RTX 4070 Ti GPU Timings

All shaders were compiled with Unity 2022.3's `D3DCompiler_47.dll -O3` (`ps_5_0`, full `ForwardBase` `UNITY_BRDF_PBS` PBR + normal mapping + SH9 + specular cubemap) and timed directly on an **NVIDIA GeForce RTX 4070 Ti** (`Driver 595.112.07`, DXVK `2.6.2`) using hardware `D3D11_QUERY_TIMESTAMP` queries.

### A. `ps_5_0` Disassembly Audit (Zero Spills, Zero ICB)

| Shader (`ForwardBase` PBR) | Total Ops | MADs | Texture Taps | Temp Regs | Spills (`indexableTemp`) | ICB Bytes |
|---|---:|---:|---:|---:|---:|---:|
| Native 2K BC7 / BC1 | 126 | 22 | 3 | 8 | **0** | 0 B |
| **V3 1S `D=4` (`2×BC5`)** | **183** | **34** | 9 | 9 | **0** | **0 B** |
| **V3 1S `D=6` (`3×BC5`)** | **191** | **36** | 12 | 11 | **0** | **0 B** |
| **V3 1S `D=6` (`3×BC5` 2-Mip)** | **195** | **36** | 12 | 11 | **0** | **0 B** |
| **V3 1S `D=8` (`4×BC5`)** | **199** | **38** | 15 | 14 | **0** | **0 B** |
| V3 2S Cascade (`512→1K→2K`) | 233 | 45 | 18 | 13 | **0** | **0 B** |
| V2 Hybrid BC1 + MLP (`r5_02`) | 456 | 285 | 9 | 19 | 0 | 2,496 B |

### B. Measured RTX 4070 Ti Hardware Frame Time vs. 90 Hz VR Budget (`11.11 ms`)

| Shader | 25% VR `Mip 0` | 25% VR `Mip 1.5` | 25% VR `Mip 3.0` | % of 90 Hz (`25% VR M0`) | 100% 4K×2K Stereo `M0` | 16px Divergent Tiles (`100%`) | Speedup vs. V2 MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 2K BC7 | `0.0307 ms` | `0.0317 ms` | `0.0307 ms` | 0.28% | `0.1239 ms` | `0.1526 ms` | — |
| Native 2K BC1 | `0.0338 ms` | `0.0338 ms` | `0.0328 ms` | 0.30% | — | — | — |
| **V3 1S `D=4` (`2×BC5`)** | **`0.0492 ms`** | `0.0338 ms` | `0.0328 ms` | **0.44%** | **`0.1905 ms`** | `0.1935 ms` | **3.21×** |
| **V3 1S `D=6` (`3×BC5`)** | **`0.0543 ms`** | `0.0358 ms` | `0.0358 ms` | **0.49%** | **`0.2161 ms`** | `0.2038 ms` | **2.90×** |
| **V3 1S `D=6` (`RGBA8` Basis)** | **`0.0543 ms`** | `0.0358 ms` | `0.0358 ms` | **0.49%** | **`0.2161 ms`** | `0.2038 ms` | **2.90×** |
| **V3 1S `D=6` (`3×BC5` 2-Mip)** | **`0.0594 ms`** | `0.0594 ms` | `0.0358 ms` | **0.53%** | **`0.2345 ms`** | — | **2.65×** |
| **V3 1S `D=8` (`4×BC5` Raw)** | **`0.0584 ms`** | `0.0338 ms` | `0.0338 ms` | **0.53%** | **`0.2345 ms`** | `0.2150 ms` | **2.70×** |
| V3 2S Cascade (`D4+D6`) | `0.0696 ms` | `0.0522 ms` | `0.0358 ms` | 0.63% | `0.2775 ms` | `0.2365 ms` | 2.27× |
| V2 Hybrid BC1 + MLP (`r5_02`) | `0.1577 ms` | `0.0348 ms` | `0.0348 ms` | 1.42% | `0.6625 ms` | `0.4905 ms` | 1.00× |

Even covering **100% of an entire 4K×2K stereo VR display (`8,388,608 px`)** at `Mip 0`, every V3 shader stays within **`1.71%–2.11%`** of a 90 Hz frame budget (`0.44%–0.53%` at realistic 25% VR avatar screen coverage).

---

## 5. Shimmer Guardrails & Real-World Unity 2022.3 Pitfalls Solved

1. **sRGB Residuals vs. Linear Residuals:** Keep BC5 residuals in **sRGB** (`LinearToSrgb(CoarseBC7) + Residual`). Encoding 8-bit BC5 residuals in linear light lost `−9.38 dB` on dark cloth due to poor dark-end precision.
2. **Hardware Shimmer Root Causes Resolved:**
   - Replaced BC1 `2/3`-endpoint hardware drift (`+5/255` on RTX 40-series vs. software decoders) and `BC1_UNORM_SRGB` 8-bit linear-floor dark-green shifts (`5.6–6.1/255`) with exact `BC5_UNORM` + `BC7_UNORM_SRGB`.
   - Use plain linear fade `saturate(split_mip - lod)` — early smoothstep fading degraded transition matching.
   - Always dilate UV-island gutters (`2–4 px`) before encoding so bilinear filters near UV seams never pull black gutter pixels into cloth edges.
3. **Mandatory `TextureWrapMode.Clamp` on `V3_BasisArray`:** Repeat wrap mode on the `64×64` per-tile basis bleeds opposite UV borders (`u=0 ↔ u=1`) across the outer ring of tiles. `ImportV3BC5NTC.cs` enforces `Clamp`.
4. **Exact `GraphicsFormatUtility` `mipCount` in Unity `Texture2DArray`:** Unity's `new Texture2DArray(w, h, depth, TextureFormat, mipChain: true, linear)` allocates a **full 12-mip chain** (`1.333×`) even for 2-mip BC5 latents (`1.25×`), wasting `+6.7%` VRAM and leaving mips `2..11` uninitialized. `ImportV3BC5NTC.cs` uses `GraphicsFormatUtility.GetGraphicsFormat(...)` + explicit `first.mipCount` so Unity serializes exact `m2` `RG_BC5_UNorm` arrays into `.vrca` bundles.
5. **No RL Needed for Inner-Loop BC5 Quantization:** Straight-through QAT + exact per-channel discrete coordinate descent (`refine_bc5_exact`) + alternating frozen-byte basis refitting solves the 4×4 block optimization deterministically and faster than RL policy gradients.
