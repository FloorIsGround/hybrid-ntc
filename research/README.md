# Neural Texture Compression (NTC) for Busy PC VRChat Avatars

> **Looking for the ready-to-use, shimmer-free V2 prototype & Unity importer?** See [**`../README.md`**](../README.md) for **VRC Hybrid Laplacian Mip-Split NTC** (Mip-0-only neural detail + native `1024²` BC1 coarse pyramid + multi-bank `RGBAHalf` `WeightLUT` + verified Unity 2022.3 `.vrca` & RTX 4070 Ti DX11 timing results). This document records the Phase 1 foundational study.

**Target Platform:** VRChat PC (Unity `2022.3.22f1` Built-in Render Pipeline, DirectX 11 / Shader Model 5.0, `#pragma target 5.0`)  
**Hardware Benchmarked:** NVIDIA GeForce RTX 4070 Ti (12 GB VRAM), PyTorch `2.14.0+cu130`, production `etcpak` BC7 (`uber_level=4, max_partitions=64`) / BC5 / BC1 + `texture2ddecoder`  
**VRAM Accounting:** Exact VRChat client-side `mip_bytes()` formula in [`src/vrc_budget.py`](src/vrc_budget.py) (full mipmaps, 4×4 block rounding, array slices, plus a mandatory 256×256 BC1 `_MainTex` VRChat safety fallback = `43.7 KiB`).  
**Live VR Frame-Time Testing:** Phase 1 runtime shader costs below are analytical DX11 SM 5.0 counts; see [`../README.md`](../README.md) and [`../docs/dx11_perf_report.md`](../docs/dx11_perf_report.md) for subsequent Phase 2 hardware RTX 4070 Ti D3D11 timestamp benchmarks and Unity 2022.3 `.vrca` audits.

---

## Executive Summary & Honest Verdict

Can neural texture compression (exploiting **Hutter-style learned cross-map and cross-variant correlation**) genuinely help busy PC VRChat avatars fit under VRChat's **75 MiB PC Good** or **40 MiB PC Excellent** Texture Memory limits?

**Yes: dramatically so in two specific regimes, and clearly *not* worth it in two others.**

| Avatar Texture Regime | Verdict | Measured VRAM Savings vs. Real BC7/BC5/BC1+Packing | Quality vs. Equal-VRAM BC |
|---|---|---:|---|
| **1. Correlated Multi-Variant Outfits / Colorways** *(Case B1: 8 colorways sharing UV weave/seams/normals)* | **Killer App: Huge Win** | **11.1× to 20.8× smaller** *(74.7 MiB → 6.7 / 3.6 MiB at 2K; 298.7 → 26.7 / 14.2 MiB at 4K)* | **+6.47 dB** overall (+7.24 dB Albedo) over VRAM-matched BC; **+4.70 dB** over 2.8×-larger 1K BC |
| **2. Deep Multi-Map 4K PBR Outfits** *(Case A: 4–6+ maps / 9–12 correlated channels sharing UVs)* | **Strong Win when VRAM-starved** | **2.1× to 3.9× smaller** *(56.0 MiB → 26.7 / 14.2 MiB at 4K; 85.3 MiB unpacked BC7 → 14.2 MiB = **6.0×**)* | **+4.42 dB** overall (+4.72 dB Albedo, **+0.274 SSIM**) over VRAM-matched downscaled BC |
| **3. Spatially Moving Flipbooks / Rotating FX** *(Case B2: 16-frame animated iris)* | **Loss: Keep BC7** | Static latent grid smears moving rings | **-4.5 dB worse** than 0.33 MiB BC7 flipbook |
| **4. Single-Map Toon Faces, Thin Eyelashes, Micro-Text, Alpha-Cutout Lace** *(Case C: 3–4 channels)* | **Loss: Keep BC7** | Only 0×–1.5× smaller than single BC7 | **-16.5 to -30 dB worse** than full-res BC7; rainbow aliasing on barcodes at low VRAM |

![Busy PC VRChat Avatar Budget Scenario](../docs/media/master_avatar_budget_impact.png)

**Concrete Busy-Avatar Impact (chart above):** A realistic heavy PC avatar combining BC7 Face/Body/Hair/Iris (`23.3 MiB`), one 4K 11-channel PBR outfit (`56.0 MiB` packed BC), and one 2K 8-colorway techwear set (`74.7 MiB` packed BC) sits at **154.0 MiB (Very Poor)**. Switching *only* the two heavy outfits to a **Hybrid NTC + BC7** strategy (keeping face, body, hair/lace, and flipbook in BC7) cuts total VRChat Texture Memory to **56.8 MiB (PC Good)** with TSNC-High, or **41.1 MiB (borderline PC Excellent)** with TSNC-Low, preserving crisp 4K/2K micro-texture that conventional downscaling destroys.

### Four Key Empirical Surprises Discovered in This Study
1. **Full-resolution BC1 latents crush half-resolution uncompressed RGBA8 latents at identical VRAM.** Contrary to the intuitive guess that "small uncompressed RGBA8 latent grids avoid BC artifacts," uncompressed RGBA8 costs 8× more bits/pixel than BC1 (`32 bpp` vs. `4 bpp`). At matched **6.71 MiB**, Intel TSNC-style differentiable BC1 (`{1,1,2,2}`) beats RGBA8 (`1024+512`) by **+3.43 dB overall and +5.69 dB on Albedo (`0.909` vs `0.681` SSIM)**: spatial Nyquist density dominates per-texel bit depth.
2. **Spatial alignment is the dividing line for Hutter-style multi-variant compression.** When 8 outfit colorways share UV-aligned seams, stitches, and fabric weave (Case B1), a single shared BC1 latent pyramid + 8-dim conditioning vector compresses all 8 outfits into **1× VRAM** (`6.71 MiB` vs `74.67 MiB`). When features *translate or rotate* across frames (Case B2), a static spatial latent grid smears motion and loses to a plain `0.33 MiB` BC7 flipbook.
3. **Normal maps are BC's strongest fortress (and NTC's subtle weak spot).** Dedicated 2-channel 2K **BC5** hits `0.95°` mean angular error, whereas 11-channel TSNC hits `4.41°–4.68°` (with faint cross-channel seam bleed under aggressive `{1,2,4,8}` latents). Conversely, NTC *beats* conventional BC1-packed ORM (`29.87 dB` vs `26.47 dB`) because BC1 suffers severe cross-channel ringing where uncorrelated AO, Roughness, and Metallic edges meet.
4. **FP16 weight baking is completely free (`0.00 dB` loss).** Across all 7 neural models in Case A, rounding MLP weights from FP32 to FP16 changed PSNR by `≤ 0.002 dB`.

---

## 1. Architecture & Ecosystem Survey (DX11 SM 5.0 Practical Reality)

### Primary-Source Inspection of Intel TSNC (`github.com/intel/tsnc`)
We cloned Intel's MIT-licensed TSNC SDK locally ([`ref/intel-tsnc/`](ref/intel-tsnc/)) and audited its encoder (`source/tsnc_compress/tsnc_compress_private.cpp`), training shaders (`include/gpu/tsnc_compress/tsnc_training.hlsl`), and inference headers (`include/gpu/tsnc_decompress/tsnc_inference.hlsl`). Key primary-source facts:

- **Latent Storage:** Always **4 standard BC1 (DXT1) textures** (3 channels × 4 = **12 latent channels**), supporting 6–12 source PBR channels packed into 2–4 RGB targets. Because latents are ordinary BC1 textures, Unity 2022.3 / DX11 natively gives hardware texture decompression, caching, bilinear/trilinear/anisotropic filtering, and mipmaps.
- **Differentiable BC1 Training:** Intel does *not* train float latents and compress to BC1 afterward (which wrecks quality). Instead, [`tsnc_training.hlsl`](ref/intel-tsnc/include/gpu/tsnc_compress/tsnc_training.hlsl) parameterizes every 4×4 block directly as two RGB565 endpoints + 16 2-bit selectors (`MlpBcBlock`, 22 floats/block) and backpropagates through exact BC1 4-color interpolation with a Straight-Through Estimator (STE) across the mip pyramid. Our PyTorch [`DiffBC1Surface`](src/ntc_models.py) reproduces this exact scheme and packs bit-exact DX11 4-color opaque BC1 blocks verified against `texture2ddecoder.decode_bc1` (`max_diff = 0.67/255`).
- **Official Intel TSNC Presets** (from [`tsnc_compress_private.cpp:225-265`](ref/intel-tsnc/source/tsnc_compress/tsnc_compress_private.cpp#L225-L265)):
  - **High:** Hidden `32 → 32`, `SiLU`, BC1 downscales `{1, 1, 2, 2}` (`2.50×` a single BC1 map = `6.67 MiB` w/ mips at 2K, `26.67 MiB` at 4K).
  - **Medium:** Hidden `32 → 32`, `SiLU`, BC1 downscales `{1, 1, 2, 4}` (`2.31×` BC1 = `6.17 MiB` at 2K, `24.67 MiB` at 4K).
  - **Low:** Hidden `16 → 16`, `ReLU`, BC1 downscales `{1, 2, 4, 8}` (`1.33×` BC1 = `3.54 MiB` at 2K, `14.17 MiB` at 4K).
- **Runtime Decode Paths vs. VRChat PC:**
  - `TSNC_LINALG_IMPLEMENTATION` uses DX12 SM 6.10 Cooperative Vectors (`dx::linalg`), which is **unavailable in VRChat** (Unity 2022.3 PC is DX11 / SM 5.0).
  - `TSNC_FMA_IMPLEMENTATION` uses regular HLSL multiply-add loops over `StructuredBuffer` weights (SM 6.2+ in Intel's header due to native FP16). **Porting this to DX11 SM 5.0 for VRChat is straightforward:** bake the tiny `~667–2,091` weights directly into HLSL `static const float4` arrays (`2.6–8.2 KiB` in shader bytecode, **0 bytes of VRChat Texture Memory**!) and evaluate with unrolled `float4` `mad()` ops.

### VRChat-Specific Engineering Constraints
1. **Shader-Blocked Safety Fallback (Mandatory):** When another VRChat user's Safety settings block custom shaders, VRChat replaces the shader with `Standard` and displays `_MainTex`. If a latent texture sits in `_MainTex`, blocked viewers see rainbow static. **Fix:** Bind a `256×256` BC1 copy of the albedo to `_MainTex` (`43,720 bytes = 0.042 MiB` with full mip chain, included in every neural VRAM figure in this report!) and bind latents to `_Latent0..3` (imported as Linear / `sRGB = OFF`, BC1, MipMaps ON).
2. **Mipmapping & Hardware Filtering:** Standard GPU bilinear/trilinear filtering averages *latent space* before the nonlinear MLP. In Case A we verified empirically that training Mip-0-only already yields decent Mip 1 (`32.55 dB`), and adding 25% multi-mip training steps (`TSNC_Low_MipAware_24x24`) lifts Mip 1 to **`33.69 dB` (+1.14 dB)** and Mip 2 from `31.97 → 36.11 dB` (+4.14 dB) at a `-0.45 dB` Mip 0 tradeoff.
3. **`.vrca` AssetBundle Download Size:** Just as Intel found in [`performance.md`](ref/intel-tsnc/docs/programming_guide/what/performance.md), neural latents have higher entropy than raw BC7 textures and compress less under outer LZ4/LZMA (`~1.12×` vs `~1.26×` for packed BC). Even so, TSNC still cuts `.vrca` payload size by **2.0×–3.6×** over packed BC7/BC5/BC1.
4. **Poiyomi vs. Custom Shader Path:** Poiyomi Pro/Toon's shader-lock workflow expects conventional `sampler2D` slots (`_MainTex`, `_BumpMap`, `_MetallicGlossMap`, `_EmissionMap`). Because NTC decodes all channels simultaneously from `_Latent0..3`, integration requires either a custom VRChat shader (such as our SM 5.0 prototype in [`shaders/VRC_NTC_StandardPBR.shader`](shaders/VRC_NTC_StandardPBR.shader)) or a custom Poiyomi Thry/module hook that replaces the texture-fetch stage before lighting.
5. **VRChat Quest / Mobile:** Completely unsupported (VRChat Mobile forbids custom shaders).

---

## 2. Case A: Deep 11-Channel PBR Material Set

**Test Asset ([`data/case_a_pbr_atlas/`](data/case_a_pbr_atlas/)):** A realistic 2048×2048 4-quadrant VRChat techwear outfit UV atlas built from four lossless 2K CC0 scanned Poly Haven PBR sets (`leather_red_02`, `denim_fabric`, `metal_plate`, `book_pattern`) with panel seams and correlated glowing cyan/magenta/amber emissive piping, totaling **11 active channels** (`Albedo RGB + Normal XY + AO/Roughness/Metallic + Emissive RGB`). Every neural model is evaluated from **real packed BC1 / uint8 decoded latents** (`texture2ddecoder.decode_bc1`) and **FP16-rounded MLP weights**, plus `0.042 MiB` for the 256px BC1 `_MainTex` fallback.

### Quantitative Results (2048×2048 Measured + Exact 4096×4096 VRAM Scaling)

| Method | 2K VRAM (MiB) | 4K VRAM (MiB) | `.vrca` Proxy LZ4 / LZMA (2K MiB) | Overall 11-ch PSNR (dB) | Albedo PSNR / SSIM | Normal Err (°) | ORM PSNR (dB) | Emissive PSNR (dB) | Mip 1 PSNR (dB) | DX11 Vec4 ALU / Taps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC_Naive_4xBC7_2K` *(unpacked)* | 21.33 | 85.33 | 14.08 / 12.29 | 38.61 | 42.82 / 0.9925 | 1.70° | 35.00 | 65.68 | - | 0 / 4 |
| **`BC_Packed_Opt_2K` *(True VRC Baseline)*** | **14.00** | **56.00** | **12.24 / 11.11** | **31.17** | **42.82 / 0.9925** | **0.95°** | **26.47** | **33.39** | - | **0 / 4** |
| **`BC_Packed_Half_1K` *(Equal-VRAM Control)*** | **3.50** | **14.00** | **3.02 / 2.75** | **26.05** | **25.44 / 0.5938** | **3.81°** | **23.28** | **30.26** | - | **0 / 4** |
| `BC_Packed_Ultra_1K_BC1` | 2.33 | 9.33 | 1.97 / 1.81 | 25.09 | 25.03 / 0.5837 | 3.81° | 21.75 | 30.26 | - | 0 / 4 |
| **`TSNC_High_BC1_32x32`** *(BC1 `{1,1,2,2}`, SiLU)* | **6.71** | **26.71** | **6.00 / 5.57** | **31.63** | **31.84 / 0.9090** | **4.41°** | **29.87** | **40.53** | 33.56 | 528 / 4 |
| **`TSNC_Low_BC1_24x24_SiLU`** *(BC1 `{1,2,4,8}`, SiLU)* | **3.58** | **14.21** | **3.28 / 3.09** | **30.47** | **30.17 / 0.8673** | **4.68°** | **28.56** | **40.74** | 32.55 | 348 / 4 |
| `TSNC_Low_BC1_16x16_ReLU` *(Intel Low)* | 3.58 | 14.21 | 3.29 / 3.13 | 29.81 | 29.46 / 0.8560 | 5.05° | 28.02 | 38.33 | 30.77 | **168 / 4** |
| `TSNC_Low_MipAware_24x24` *(Mip 0..3 trained)* | 3.58 | 14.21 | 3.23 / 3.01 | 30.02 | 29.37 / 0.8404 | 4.73° | 28.11 | 41.20 | **33.69** | 348 / 4 |
| `VRC_RGBA8_3L_32_SiLU` *(1024+512 RGBA8)* | 6.71 | 26.71 | 6.07 / 5.86 | 28.21 | 26.15 / 0.6805 | 4.18° | 26.72 | 35.46 | 28.00 | 496 / 2 |
| `VRC_RGBA8_2L_24_SiLU` *(1024+512 RGBA8, 2-layer)* | 6.71 | 26.71 | 6.01 / 5.81 | 27.74 | 25.80 / 0.6483 | 4.33° | 26.05 | 35.32 | 28.12 | **150 / 2** |
| `VRC_RGBA8_512x2_3L_24` *(2×512 RGBA8)* | 2.71 | 10.71 | 2.52 / 2.40 | 24.29 | 24.53 / 0.4815 | 4.61° | 23.85 | 22.88 | 24.58 | 324 / 2 |

*(Full JSON metrics including FP16-vs-FP32 diffs: [`results/case_a_pbr/case_a_results.json`](results/case_a_pbr/case_a_results.json). Training time on RTX 4070 Ti: 29s for TSNC-Low, 52s for TSNC-High.)*

### Rate-Distortion Curve & Side-by-Side Zoomed Crops

![Case A Rate-Distortion Curve](results/case_a_pbr/case_a_rd_curve.png)

![Case A Zoomed Seam/Leather/Pipe Crop](results/case_a_pbr/crop_seam_leather_pipe.png)

![Case A Zoomed Denim Weave Crop](results/case_a_pbr/crop_denim_weave.png)

### Honest Visual Takeaways from Case A
- **At equal VRAM (`~3.5 MiB` at 2K / `~14 MiB` at 4K), TSNC-BC1 is in a different league than downscaled BC:** `TSNC_Low_BC1_24x24_SiLU` (`3.58 MiB`) beats `BC_Packed_Half_1K` (`3.50 MiB`) by **+4.42 dB overall** and **+4.72 dB on Albedo (`0.867` vs `0.594` SSIM)**, preserving crisp leather pores, woven denim twill, and glowing piping where 1K BC turns muddy.
- **ORM packing wins outright:** In the bottom row of `crop_seam_leather_pipe.png`, `BC_Packed_Opt_2K` (`14.0 MiB`) shows ugly red/green BC1 block ringing along the glowing piping seam because AO, Roughness, and Metallic change independently inside 4×4 blocks. Both `TSNC_High` (`29.87 dB`) and `TSNC_Low` (`28.56 dB`) beat 14 MiB BC1 ORM (`26.47 dB`) cleanly!
- **Normal-map caveat (be honest!):** In the middle row of `crop_seam_leather_pipe.png`, 2K `BC5` (`0.95°`) is visibly crisper on fine leather micro-bump than TSNC (`4.41°–4.68°`), and `TSNC_Low` (`{1,2,4,8}`) exhibits faint cross-channel ghosting of the emissive piping inside the Normal map. `TSNC_High` (`{1,1,2,2}`) removes almost all seam bleed.
- **Best VRChat speed/quality sweet spot:** Switching Intel's Low preset from `16×16 ReLU` to `24×24 SiLU` adds **+0.66 dB** at zero extra VRAM (while `16×16 ReLU` stays ultra-light at just **168 vec4 ALU ops** for low-end VR GPUs).

---

## 3. Case B: Hutter-Style Multi-Variant & Temporal Correlation

### Case B1: 8 Correlated Outfit Colorways (2048×2048 × 8 Variants, The Killer Application)
Busy VRChat avatars routinely ship **6–10 colorways/material toggles** of the same jacket or dress (`Albedo + ORM + Emissive` changing per colorway, sharing `Normal` and underlying fabric weave/creases). Storing 8 separate 2K BC7/BC1 sets burns **74.67 MiB** (blowing past VRChat's 75 MiB PC Good limit on *one* outfit; **298.67 MiB** at 4K!).

We tested a single shared BC1 latent pyramid + an 8-dim variant conditioning vector (`_VariantIndex` from an Avatar 3.0 FX Animator/Radial Puppet) fed into a baked MLP, plus an ablation adding tiny `128×128 RGBA8` per-variant residual deltas (`CondNTC_High_PlusDelta128`):

| Method (All 8 Variants × 11 Channels) | 2K VRAM (MiB) | 4K VRAM (MiB) | Savings vs. 2K BC | Mean Overall PSNR (dB) | Mean Albedo PSNR (min) | Albedo SSIM | Normal Err (°) | ORM / Emissive PSNR (dB) | DX11 Vec4 ALU / Taps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BC_8Var_Opt_2K` *(8×2K BC7+BC1 + 1×BC5)* | 74.67 | 298.67 | 1.0× | 31.89 | 48.30 (45.06) | 0.9979 | 0.95° | 27.00 / 34.93 | 0 / 4 |
| `BC_8Var_Half_1K` *(8×1K BC7+BC1 + 1×1K BC5)* | 18.67 | 74.67 | 4.0× | 26.83 | 26.80 (22.51) | 0.6353 | 3.81° | 24.06 / 31.86 | 0 / 4 |
| `BC_8Var_Quarter_512` *(VRAM-matched BC)* | 5.67 | 22.67 | 13.2× | 25.06 | 25.20 (21.20) | 0.4631 | 3.81° | 22.59 / 27.38 | 0 / 4 |
| **`CondNTC_High_SharedOnly`** *(`{1,1,2,2}`, `20→32→32→11`)* | **6.71** | **26.71** | **11.1×** | **31.53** | **32.44 (28.84)** | **0.8868** | 4.48° | **29.54 / 42.91** | 592 / 4 |
| **`CondNTC_Low_SharedOnly`** *(`{1,2,4,8}`, `20→24→24→11`)* | **3.58** | **14.21** | **20.8×** | **30.14** | **30.39 (26.28)** | **0.8299** | 5.01° | **28.48 / 39.43** | 396 / 4 |
| `CondNTC_High_PlusDelta128` *(+8×128 RGBA8 delta)* | 7.38 | 29.38 | 10.1× | 31.68 | 32.68 (28.86) | 0.8977 | 4.36° | 29.69 / 41.18 | 624 / 5 |

![Case B1 8-Variant Wardrobe Comparison](results/case_b_multivariant/case_b1_wardrobe_comparison.png)

**Why Case B1 is a massive breakthrough for VRChat avatars:**
- **`CondNTC_High_SharedOnly` fits all 8 full-detail 2K outfits into `6.71 MiB`** (down from `74.67 MiB`, an **11.1× reduction**!) while matching full-res 2K BC's overall PSNR (`31.53` vs `31.89 dB`) and beating VRAM-matched BC (`5.67 MiB`) by **+6.47 dB overall / +7.24 dB Albedo / +0.424 SSIM**!
- Even **`CondNTC_Low_SharedOnly` at `3.58 MiB`** (**20.8× smaller** than 2K BC!) beats `18.67 MiB` 1K BC by **+3.31 dB overall** using **5.2× less VRAM**.
- Adding `128×128` per-variant delta grids only gave `+0.15 dB` for `+0.67 MiB` and +1 texture tap, proving that for UV-aligned material swaps, the shared latent pyramid + conditioning vector already captures ~99% of the shared structure.
- **Bonus Avatar 3.0 feature:** Because `_VariantIndex` is a continuous shader float ([`shaders/VRC_NTC_WardrobeVariant.shader`](shaders/VRC_NTC_WardrobeVariant.shader)), fractional values smoothly morph between colorways at runtime with zero extra textures. *(Note: if colorways differ ONLY by a simple global HSV hue shift, Poiyomi's built-in Hue Shift costs zero extra VRAM and negligible ALU; `CondNTC` shines when each colorway changes per-panel tints, metallic/roughness finishes, and emissive accents independently across the UV sheet!)*

---

### Case B2: 16-Frame Animated Cyber-Iris Flipbook (512×512 × 16 RGBA, Important Counterexample)
What if the correlation is *temporal* across a 16-frame Poiyomi-style animated glowing iris flipbook with rotating segmented HUD rings and expanding pulses?

| Method (16 Frames × 512×512 RGBA) | VRAM (MiB) | RGBA PSNR (dB) | RGB PSNR (dB) | Frame-0 SSIM | DX11 Vec4 ALU / Taps |
|---|---:|---:|---:|---:|---:|
| `BC7_Flipbook_2048` *(512px/frame)* | 5.333 | 44.16 | 44.95 | 0.9965 | 0 / 1 |
| `BC7_Flipbook_1024` *(256px/frame)* | 1.333 | 37.94 | 37.89 | 0.9835 | 0 / 1 |
| **`BC7_Flipbook_512` *(128px/frame)*** | **0.333** | **31.66** | **31.29** | **0.9521** | **0 / 1** |
| `TimeCondNTC_256_128` *(256+128 RGBA8 + Fourier t)* | 0.458 | 27.12 | 26.93 | 0.8898 | 300 / 2 |
| `TimeCondNTC_512_256` *(512+256 RGBA8 + Fourier t)* | 1.708 | 26.66 | 26.65 | 0.8741 | 464 / 2 |

![Case B2 Animated Flipbook Comparison](results/case_b_multivariant/case_b2_flipbook_comparison.png)

**Honest lesson from Case B2:** Static spatial latent grids **lose** (`-4.5 dB` vs. smaller BC7!) when high-contrast features **translate or rotate across UV space over time**. Every moving ring has to fight over the same 8 static latent channels at each `(u, v)`, producing ghostly radial motion trails. For rotating/pulsing eye FX in VRChat, use either a compact `512–1024px` BC7 flipbook (`0.33–1.33 MiB`) or analytical UV rotation/polar math in the shader, *not* a static-grid NTC!

---

## 4. Case C: Sharp High-Frequency Boundary & Concrete Hybrid Rule

To pin down exactly where NTC breaks down on VRChat avatars, we tested a single 2048×2048 RGBA stress sheet ([`data/case_c_highfreq_stress/stress_rgba.png`](data/case_c_highfreq_stress/stress_rgba.png)) divided into four quadrants: **Q1** thin 1–3px anime eyelashes & eyes, **Q2** 11px–52px crisp micro-text & 1–4px barcode, **Q3** sharp alpha-cutout lace/fishnet, and **Q4** smooth skin/blush shading (control).

| Method (Single 2K RGBA Sheet) | 2K VRAM (MiB) | Q1 Anime Lashes (dB / SSIM) | Q2 Micro-Text & Barcode (dB / SSIM) | Q3 Alpha Lace Cutout IoU (α PSNR) | Q4 Smooth Skin Control (dB) | DX11 Vec4 ALU / Taps |
|---|---:|---:|---:|---:|---:|---:|
| **`BC7_Full_2K`** | **5.33** | **70.94 / 1.0000** | **52.83 / 0.9999** | **1.0000 (52.39 dB)** | **62.05** | **0 / 1** |
| `BC7_Half_1K` | 1.33 | 27.45 / 0.9717 | 19.42 / 0.9009 | 0.9542 (14.74 dB) | 44.19 | 0 / 1 |
| `NTC_BC1_Low_24x24` *(`{1,2,4,8}`)* | 3.58 | 40.80 / 0.9789 | 36.33 / 0.9725 | 1.0000 (31.83 dB) | 45.60 | 300 / 4 |
| `NTC_RGBA8_512_24x24` *(matched to 1K BC7)* | 1.38 | 28.02 / 0.9542 | 20.56 / 0.8511 | 0.9545 (18.35 dB) | 41.35 | 252 / 1 |
| `NTC_RGBA8_512_256_32` | 1.71 | 28.30 / 0.9516 | 21.25 / 0.8875 | 0.9601 (18.79 dB) | 40.49 | 432 / 2 |

![Case C High-Frequency Stress Test Comparison](results/case_c_highfreq/case_c_stress_comparison.png)

Look closely at row 2 (`Q2: Micro-Text & Barcode`) and row 1 (`Q1: Thin Anime Lashes`) above:
- Low-res `NTC-RGBA8 (1.38 MiB)` produces severe **rainbow chromatic aliasing** inside the black-and-white barcode and destroys 11px text.
- Full-res `NTC-BC1 (3.58 MiB)` actually keeps text readable and hits `1.0000` lace cutout IoU, but compared to `BC7_Full_2K (5.33 MiB)`, it loses **-16.5 dB on text** and **-30 dB on 1–2px lashes**, burns **300 vec4 ALU ops + 4 taps**, and saves only **1.75 MiB**!

### Concrete VRChat Hybrid Rule (Production Decision Matrix)

| Keep **Standard BC7 / BC5 / BC1 + Packing** | Use **Neural Texture Compression (TSNC-BC1 / CondNTC)** |
|---|---|
| Face, anime eyes, 1–3px eyelashes, eyebrow cards | Heavy **4K PBR outfits** with **4–6+ correlated maps (9–12 channels)** sharing UVs |
| Crisp garment text, logos, decals, patches, barcodes | **Multi-variant wardrobes (4–12+ colorways/material swaps)** sharing UV geometry/weave (**10×–20× VRAM win!**) |
| Alpha-cutout lace, fishnets, hair alpha cards | Materials where conventional BC1 ORM packing shows cross-channel seam ringing |
| Single-map toon/anime materials (≤ 4 channels) | Only on **PC-only** avatars (or PC build target; keep standard BC/fallback for Quest) |
| Moving/rotating flipbooks & hero close-up normal maps needing `< 1°` precision | Always pair with a `256×256` BC1 `_MainTex` safety fallback (`0.042 MiB`) |

---

## 5. DX11 SM 5.0 HLSL Prototype & Analytical Cost Audit

We built an end-to-end weight exporter ([`scripts/export_hlsl.py`](scripts/export_hlsl.py)) and two clean Unity 2022.3 / DX11 SM 5.0 shaders:
- [`shaders/VRC_NTC_Decoder.cginc`](shaders/VRC_NTC_Decoder.cginc): Auto-generated `12 → 24 → 24 → 11` SiLU baked decoder (`22 KB` HLSL source, **0 B VRAM**).
- [`shaders/VRC_NTC_Decoder_High32.cginc`](shaders/VRC_NTC_Decoder_High32.cginc): Auto-generated `12 → 32 → 32 → 11` SiLU baked decoder (`32 KB` HLSL source, **0 B VRAM**).
- [`shaders/VRC_NTC_StandardPBR.shader`](shaders/VRC_NTC_StandardPBR.shader): Complete VRChat PC ForwardBase PBS shader with `256px` BC1 `_MainTex` safety fallback, linear `_Latent0..3` BC1 samplers, tangent-space normal Z reconstruction, and Stereo Instancing macros.
- [`shaders/VRC_NTC_WardrobeVariant.shader`](shaders/VRC_NTC_WardrobeVariant.shader): Case B1 8-variant wardrobe shader driven by a single continuous Avatar 3.0 `_VariantIndex` float (`0..7`).

### Analytical DX11 Shader Model 5.0 Resource & ALU Budget

*(DX11 SM 5.0 hard limits: 4,096 constant buffer `float4`s, 4,096 temp registers max, with `≤ 32–64` `float4` temps ideal for GPU occupancy, 128 SRVs, 16 samplers.)*

| Decoder Architecture | Activation | Params | Baked `static const float4`s | Weight Bytecode (FP32 / FP16) | Texture Taps | Scalar FMAs | Vector `float4` MADs | Est. Activation `float4` Ops | Total Est. `float4` ALU | Est. Live Temp `float4` Regs | VR Plausibility Note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8 → 24 → 11` (2-layer) | SiLU | 491 | 129 | 1.9 / 1.0 KiB | 2 | 456 | 120 | 30 | **150** | ~12 | Very light (RGBA8 quality weaker) |
| **`12 → 16 → 16 → 11`** (TSNC Low) | **ReLU** | **667** | **171** | **2.6 / 1.3 KiB** | **4** | **624** | **160** | **8** | **168** | **~11** | **Best VR frame-time budget** |
| **`12 → 24 → 24 → 11`** (VRC Sweet Spot) | **SiLU** | **1,187** | **303** | **4.6 / 2.3 KiB** | **4** | **1,128** | **288** | **60** | **348** | **~13** | **Balanced quality / VR ALU** |
| `12 → 32 → 32 → 11` (TSNC High) | SiLU | 1,835 | 467 | 7.2 / 3.6 KiB | 4 | 1,760 | 448 | 80 | **528** | ~15 | Heavy (hero outfit; comparable to loaded Poiyomi) |
| `20 → 24 → 24 → 11` (8-Var Low) | SiLU | 1,379 | 351 | 5.4 / 2.7 KiB | 4 | 1,320 | 336 | 60 | **396** | ~15 | Huge VRAM win at moderate ALU |
| `20 → 32 → 32 → 11` (8-Var High) | SiLU | 2,091 | 531 | 8.2 / 4.1 KiB | 4 | 2,016 | 512 | 80 | **592** | ~17 | Highest 8-variant quality |

**DX11 FXC Codegen Detail:** In [`export_hlsl.py`](scripts/export_hlsl.py), hidden layers loop over packed `float4` vectors with explicit `.x/.y/.z/.w` swizzles inside `[unroll]` loops, avoiding dynamic vector indexing (`h0[i >> 2][i & 3]`) that can cause FXC to spill intermediate activations into slow indexable temporary registers (`x#`).

### Verification Status (Explicit & Transparent)
- **PyTorch vs. Real Packed BC1 Decoding:** Verified via unit test (`DiffBC1Surface.export_bc1_bytes()` → `texture2ddecoder.decode_bc1`): `max_diff = 0.00261` (`0.67/255`). Every neural metric in Cases A, B, and C uses real decoded BC1 / uint8 latents and FP16-rounded weights.
- **Generated HLSL `.cginc` Execution Parity:** Compiled and executed the actual generated [`VRC_NTC_Decoder.cginc`](shaders/VRC_NTC_Decoder.cginc) and [`VRC_NTC_Decoder_High32.cginc`](shaders/VRC_NTC_Decoder_High32.cginc) directly via `g++ -std=c++17 -O2 -Wall -Wextra` using our HLSL `float4`/`mad`/`saturate` shim ([`scripts/verify_hlsl_parity.cpp`](scripts/verify_hlsl_parity.cpp)):
  - `VRC_NTC_Decoder.cginc`: **PASS** (`max_abs_diff = 1.16e-06` vs. PyTorch)
  - `VRC_NTC_Decoder_High32.cginc`: **PASS** (`max_abs_diff = 2.12e-06` vs. PyTorch)
- **Unity 2022.3.22f1 Live D3D11 Shader Compilation & Timing:** Deferred in Phase 1 and subsequently verified in Phase 2. See [`../README.md`](../README.md) and [`../docs/dx11_perf_report.md`](../docs/dx11_perf_report.md) for compiled Win64 DX11 `ps_5_0` bytecode audits, real `.vrca` builds, and RTX 4070 Ti `D3D11_QUERY_TIMESTAMP` frame-time measurements.

---

## 6. Reproducibility & File Map

All Phase 1 study code is self-contained inside `research/`:

- [`../README.md`](../README.md) & [`../vrc_hybrid_ntc.py`](../vrc_hybrid_ntc.py): **Phase 2 VRC Hybrid Laplacian NTC** CLI (`analyze`, `encode`, `verify`, `pack-banks`) and one-click Unity 2022.3 importer ([`../unity/Editor/ImportHybridNTC.cs`](../unity/Editor/ImportHybridNTC.cs)).

- [`scripts/build_datasets.py`](scripts/build_datasets.py): Downloads lossless 2K CC0 Poly Haven PBR textures and builds Case A, B1, B2, and C datasets.
- [`src/vrc_budget.py`](src/vrc_budget.py): Exact VRChat `mip_bytes()` VRAM calculator, `.vrca` package compression estimator, and DX11 SM 5.0 analytical cost model.
- [`src/bc_baselines.py`](src/bc_baselines.py): High-quality `etcpak` BC7/BC5/BC1 + `texture2ddecoder` baseline codec.
- [`src/ntc_models.py`](src/ntc_models.py): Differentiable BC1 pyramid (`DiffBC1Pyramid`), 8-bit QAT pyramid (`DiffQuantPyramid`), `TinyMLP`, and `ConditionedNeuralTextureCodec`.
- [`scripts/exp_case_a_pbr.py`](scripts/exp_case_a_pbr.py) → [`results/case_a_pbr/`](results/case_a_pbr/)
- [`scripts/exp_case_b_multivariant.py`](scripts/exp_case_b_multivariant.py) → [`results/case_b_multivariant/`](results/case_b_multivariant/)
- [`scripts/exp_case_c_highfreq.py`](scripts/exp_case_c_highfreq.py) → [`results/case_c_highfreq/`](results/case_c_highfreq/)
- [`scripts/export_hlsl.py`](scripts/export_hlsl.py) & [`scripts/verify_hlsl_parity.cpp`](scripts/verify_hlsl_parity.cpp) → [`shaders/`](shaders/)
- [`ref/intel-tsnc/`](ref/intel-tsnc/): Shallow clone of Intel's MIT-licensed TSNC SDK for primary-source reference.

### Recommended Next Steps (Phase 2: When Ready for Unity/VRChat Testing)
1. **Unity DX11 FXC Compile & Register Check:** Compile `VRC_NTC_StandardPBR.shader` in an empty Unity 2022.3.22f1 project (`Show Compiled Code` → D3D11) to confirm exact `ps_5_0` ALU/temp-register counts for `16×16 ReLU` vs `24×24 SiLU` vs `32×32 SiLU`.
2. **Real Avatar Pilot (Case B1 Sweet Spot):** Pick one real busy multi-colorway PBR outfit (4–8 toggles) and run `CondNTC_Low` (`3.58 MiB`) vs `CondNTC_High` (`6.71 MiB`) in VRChat's local **Build & Test** to measure real stereo VR GPU frame-time (`ms/frame` via SteamVR/fpsVR) across desktop and crowded-instance views.
3. **Hybrid Normal-Map Option:** For hero close-up outfits where `4.4°` neural normal error is noticeable under sharp specular lights, test a **Hybrid BC5 Normal + NTC Albedo/ORM/Emissive** split (keeps crisp `0.95°` normals while still collapsing 8 colorways + ORM + Emissive into one tiny BC1 pyramid).
