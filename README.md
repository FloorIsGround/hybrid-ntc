# VRC Hybrid NTC: Per-Tile Bilinear BC5 (V3) & Laplacian Hybrid Texture Compression

A general-purpose, open, reproducible toolkit for compressing **multi-variant PC VRChat avatar textures** (4–16+ UV-aligned outfit colorways/designs, or 11-channel PBR sets) into native **DX11 Shader Model 5.0** textures and Unity 2022.3 shaders — achieving **BC7-class and near-lossless 8-bit PNG quality (`49–55 dB`)** at **`1.6×–3.2×` smaller VRAM than Native 2K BC7**, **`2.7×–3.2×` faster GPU frame times** than neural MLPs (`0.049–0.059 ms` at 25% VR on RTX 4070 Ti), and **zero distance shimmer**.

> **100% CC0-verified & publishable:** All scripts, benchmarks, shaders, and comparison visuals in this repository use CC0 Poly Haven textures and procedural motifs (see [`ASSETS_LICENSE.md`](ASSETS_LICENSE.md)). Code is MIT-licensed ([`LICENSE`](LICENSE)). No private or third-party licensed avatar assets are included.

---

## What's New in V3: Per-Tile Bilinear BC5 (`vrc_bc5_ntc.py`)

Earlier neural texture compression (including our V2 BC1+MLP codec) was bottlenecked by two physics limits: **BC1's 1D-line 4×4 blocks** capped quality around `32–35 dB` vs. lossless PNG (~15–18 dB below Native BC7), and running a **per-pixel ReLU MLP** cost `~0.16 ms` at 25% VR.

**V3 replaces both BC1 latents and the nonlinear MLP** with a simpler, faster, higher-precision architecture:

```text
  Camera Distance (DX11 Hardware LOD from ddx/ddy)
  ├── Close / Mirror (Mip 0 for 1K BC7 split, or Mip 0..1 for 512² BC7 2-Mip split)
  │     res_sRGB = bias(u,v) + Σ_{d=0..D-1} W_d(u,v) * (BC5_Latent_d(u,v) - 0.5)
  │     fullLin  = SrgbToLinear(saturate(LinearToSrgb(CoarseBC7(u,v)) + clamp(res_sRGB, -1, 1)))
  │     outLin   = lerp(CoarseBC7_Lin, fullLin, saturate(split_mip - lod))
  │     • Bit-exact Differentiable BC5_UNORM (RGTC2) latents: 2 independent 8-bit endpoint
  │       + 3-bit (8-level) linear channels per block — zero BC1 1D-line collapse
  │     • Per-tile continuous bilinear basis field (64×64 RGBA32 UNORM, exact-zero q=128,
  │       mandatory Clamp): every 32×32 texel patch gets its own linear decoder in L1 cache
  │     • ZERO nonlinear MLP: 4–6 vec3 MADs total (−87% MADs, 0 register spills, 0 B ICB)
  │     • 2-Mip BC5 default (split_mip=2) compresses BOTH Mip 0 (2048²) and Mip 1 (1024²)
  │       over a tiny 512² BC7_UNORM_SRGB coarse array!
  │
  └── Mid / Far / Crowded Instances (lod >= split_mip)
        [branch] skips ALL BC5 latent reads and ALL basis reads!
        • Native BC7_UNORM_SRGB coarse mip pyramid: exact 0.000 far shimmer, 0.033–0.036 ms GPU
```

![V3 Per-Tile Bilinear BC5 Pareto & RTX 4070 Ti GPU Timing](docs/media/v3_pareto_and_gpu.png)

![100% CC0 Close-Up Detail & 8x Error vs Lossless 2K PNG](docs/media/v3_closeup_bc7_parity.png)

---

## 1. Verified CC0 Benchmark Results (Measured Strictly vs. Lossless 2K PNG)

Full ablations, bytecode disassembly, and hardware profiling live in [`docs/v3_bc5_report.md`](docs/v3_bc5_report.md).

### Benchmark A: CC0 8-Variant Full-Color Techwear Wardrobe (`2048²`, vs. Lossless PNG)

| Method (All 8 Variants) | VRChat VRAM | vs. 2K BC7 | Mip 0 PSNR | Mip 0 MAE | Exact `0/255` | Within `±1/255` |
|---|---:|---:|---:|---:|---:|---:|
| Raw Uncompressed `8×2K RGBA8` | 170.67 MiB | 0.25× | ∞ | 0.00 | 100.0% | 100.0% |
| Native 2K BC7 *(quality target)* | 42.67 MiB | 1.00× | **48.35 dB** | 0.65 | 51.5% | 90.1% |
| Native 2K BC1 | 21.33 MiB | 2.00× | 32.66 dB | 3.74 | — | — |
| V2 Hybrid BC1 + MLP (`1024px Low`) | 8.03 MiB | 5.31× | 31.93 dB | 4.10 | — | — |
| **V3 `D=4` (`2×BC5`, 1-Mip + `1K BC7`)** | **18.96 MiB** | **2.25×** | **50.81 dB** *(beats BC7!)* | 0.45 | — | — |
| **V3 `D=6` (`3×BC5`, 1-Mip + `1K BC7`)** | **23.09 MiB** | **1.85×** | **52.82 dB** *(+4.5 dB vs BC7)* | 0.35 | — | — |
| **V3 `D=8` (`4×BC5`, `RGBA32` Basis)** | **27.00 MiB** | **1.58×** | **54.35 dB** *(+6.0 dB vs BC7)* | **0.29** | **71.3%** | **99.2%** |
| **V3 `D=10` (`5×BC5`, Raw Parity)** | **31.30 MiB** | **1.36×** | **55.4+ dB** | **0.25** | **75.1%** | **99.4%** |

### Benchmark B: CC0 8-Variant High-Contrast Shimmer-Stress (`2048²`, vs. Lossless PNG)
Includes pure black denim + bright white stars, brass zipper weave, crimson/oxblood twill, arctic camo, ombre fade, and thin crisp monochrome graphics (`v7`).

| Method (All 8 Variants) | VRChat VRAM | Mip 0 PSNR | Mip 1 PSNR | Exact `0/255` | Within `±1/255` | Transition `>10px` | Far Reproj |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 2K BC7 *(target)* | 42.67 MiB | **53.08 dB** | **51.5+ dB** | 76.1% | 98.1% | 0.000% | 0.000 |
| Native 2K BC1 | 21.33 MiB | 35.73 dB | — | — | — | — | — |
| V2 Hybrid BC1 + MLP (`1024px High`) | 10.38 MiB | 34.89 dB | — | — | — | 0.000% | 0.000 |
| **V3 2-Mip `D=6` (`3×BC5` + `512² BC7`)** *(Default)* | **18.46 MiB** | **49.16 dB** | **49.58 dB** | 60.8% | 93.4% | **0.000%** | **0.000** |
| **V3 1-Mip `D=6` (`3×BC5` + `1K BC7`)** | **24.21 MiB** | **50.60 dB** | *(1K BC7)* | 67.8% | 95.7% | **0.000%** | **0.000** |
| **V3 1-Mip `D=8` (`4×BC5` + `1K BC7`)** | **28.70 MiB** | **52.6+ dB** | *(1K BC7)* | 73.7% | 97.6% | **0.000%** | **0.000** |
| **V3 1-Mip `D=10` (`5×BC5`, Raw Parity)** | **33.20 MiB** | **53.98 dB** *(beats BC7!)* | *(1K BC7)* | **78.3%** | **98.5%** | **0.000%** | **0.000** |

### Benchmark C: Phase 1 Case A — 11-Channel PBR (Albedo + Normal XY + ORM + Emissive)
Per-Tile Bilinear BC5 also solves pure NTC's historic normal-map weakness (`4.41°` mean error in Phase 1):
- **V3 Bilinear `32²` `3×BC5` (`16.9 MiB`):** **`44.22 dB`** overall vs. PNG with **`0.94°` normal error** — matching dedicated 2K BC5 (`0.95°`) while beating `4×2K BC7` (`21.3 MiB`, `38.61 dB`, `1.70°`).

### Benchmark D: Compiled Win64 DX11 `ps_5_0` & RTX 4070 Ti Hardware GPU Timing
Compiled with Unity 2022.3's `D3DCompiler_47.dll -O3` (full `ForwardBase` `UNITY_BRDF_PBS` PBR) and measured via hardware `D3D11_QUERY_TIMESTAMP` on an **RTX 4070 Ti** (`Driver 595.112.07`, DXVK `2.6.2`). All V3 shaders have **`0` register spills**, **`0 B` ICB**, and clean `[branch]` far-path isolation:

| Shader (`ForwardBase` PBR) | `ps_5_0` Ops (MADs) | Temps / Spills | Close `M0` (25% VR) | Far `M3` (25% VR) | 100% 4K×2K Stereo `M0` | % of 90 Hz (`25% / 100%`) | Speedup vs. V2 MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native 2K BC7 | 126 (22) | 8 / 0 | `0.031 ms` | `0.031 ms` | `0.124 ms` | `0.28% / 1.12%` | — |
| **V3 1S `D=4` (`2×BC5`)** | **183 (34)** | **9 / 0** | **`0.049 ms`** | `0.033 ms` | **`0.191 ms`** | **`0.44% / 1.71%`** | **3.21×** |
| **V3 1S `D=6` (`3×BC5`, `RGBA32`)** | **191 (36)** | **11 / 0** | **`0.054 ms`** | `0.036 ms` | **`0.216 ms`** | **`0.49% / 1.94%`** | **2.90×** |
| **V3 1S `D=6` (`3×BC5` 2-Mip)** | **195 (36)** | **11 / 0** | **`0.059 ms`** | `0.036 ms` | **`0.235 ms`** | **`0.53% / 2.11%`** | **2.65×** |
| **V3 1S `D=8` (`4×BC5` Raw)** | **199 (38)** | **14 / 0** | **`0.058 ms`** | `0.034 ms` | **`0.235 ms`** | **`0.53% / 2.11%`** | **2.70×** |
| V2 Hybrid BC1 + MLP (`r5_02`) | 456 (285) | 19 / 0 | `0.158 ms` | `0.035 ms` | `0.663 ms` | `1.42% / 5.96%` | 1.00× |

---

## 2. Quickstart: V3 Per-Tile Bilinear BC5 (Recommended)

All commands run offline using Python (`pip install -r requirements.txt`, with PyTorch + `etcpak` + `texture2ddecoder`).

### Step 0: Optional Offline CC0 Demo Dataset (Zero External Downloads Needed)
```bash
python examples/generate_cc0_demo.py --output-dir demo_data/cc0_garment_8var
```

### Step 1: Encode a Multi-Variant Garment Bank (`vrc_bc5_ntc.py encode`)
Always encode directly from your **lossless source PNGs** (not previously DXT1-compressed textures) so V3 preserves true BC7/PNG fidelity:

```bash
# Recommended balanced BC7-class preset (2-Mip BC5 over 512² BC7 coarse, RGBA32 Clamp basis)
# For 8×2K variants: ~13.2 MiB at D=4 (2×BC5) or ~18.5 MiB at D=6 (3×BC5) vs 42.7 MiB native 2K BC7!
python vrc_bc5_ntc.py encode \
  --input-dir /path/to/variant_pngs \
  --mask /path/to/uv_mask.png \
  --output-dir /path/to/v3_bank_out \
  --size 2048 \
  --channels 6 \
  --split-mip 2 \
  --grid 64 \
  --basis-format rgba32 \
  --steps 2500 \
  --input-row-order top_down
```

**Choosing `--channels` & `--split-mip`:**
- **`--channels 4 --split-mip 2`** *(PC Good budget, ~13.2 MiB for 8×2K, ~14.8 MiB for 12×2K)*: 2× `BC5` (2-mip) over `512² BC7`, `0.049 ms` GPU. Huge jump over BC1/V2 (`+12–18 dB`).
- **`--channels 6 --split-mip 2`** *(Recommended all-around, ~18.5 MiB for 8×2K, ~20.2 MiB for 12×2K)*: 3× `BC5` (2-mip) over `512² BC7`, `49–53 dB` BC7-class across both Mip 0 & Mip 1.
- **`--channels 8 --split-mip 1`** *(Hero / near-lossless 8-bit PNG parity, ~27–29 MiB for 8×2K)*: 4× `BC5` (1-mip) over `1024² BC7`, `0.000` transition & far shimmer, `97.6%–99.2%` within `±1/255`.
- *Row order:* `--input-row-order top_down` (default) flips standard Blender/Substance/Krita PNGs into Unity's bottom-up DDS row order. Pass `--input-row-order unity_bottom_up` only if inputs were already extracted bottom-up.

This exports a self-contained V3 bundle:
- `Lat0.dds .. Lat{K-1}.dds`: DX10 `BC5_UNORM` (`dxgiFormat=83`) linear latent maps (exact 1-mip or 2-mip)
- `CoarseArray/v00_*.dds ..`: DX10 `BC7_UNORM_SRGB` (`dxgiFormat=99`) full coarse mip chains
- `BasisArray.rgba32` *(or `.rgba16f`)*: `64×64` per-tile continuous bilinear basis field
- `Fallback_256.dds`: `43.7 KiB` DXT1 `_MainTex` fallback for VRChat shader-blocked safety settings
- `VRC_BC5NTC_Decoder.cginc` + `VRC_BC5NTC_Wardrobe.shader`: VRChat PC DX11 SM 5.0 PBR shader (`ForwardBase` V3 decode, zero-NTC native `_CoarseArray` in `ForwardAdd`, zero-NTC `ShadowCaster`)
- `v3_manifest.json`: exact VRAM breakdown, quantization scales, & SHA-256 checksums

### Step 2: Verify Against Lossless PNG, Moving-Camera Shimmer, & C++ HLSL Parity
```bash
python vrc_bc5_ntc.py verify --bundle-dir /path/to/v3_bank_out
```
Checks SHA-256 byte integrity, Mip 0 & Mip 1 PSNR/MAE/`uint8` exact-match vs. lossless PNG, seam-centered moving-camera motion trajectories (`Near`, `Seam`, `Far`), and compiles + runs the generated `.cginc` directly via `g++ -std=c++17 -O2` (`0.00e+00` parity).

### Step 3: Optional Multi-Bank Packing (Full Multi-Garment Wardrobes)
Pack multiple UV-distinct garment families (e.g., Tops, Jeans, Pajamas — even with mixed `D=4` and `D=6` channels!) into one unified `Texture2DArray` shader:
```bash
python vrc_bc5_ntc.py pack-banks \
  --banks /path/to/bank0_tops /path/to/bank1_jeans /path/to/bank2_pajamas \
  --output-dir /path/to/v3_multibank_bundle
```
Outputs shared `V3_Lat*.dds` arrays, unified `V3_CoarseArray`, unified `BasisArray.rgba32`, `VRC_BC5NTC_MultiBank.cginc` (for integrating into custom/Poiyomi shaders), and a standalone `VRC_BC5NTC_MultiBank.shader`.

### Step 4: One-Click Unity 2022.3 Import
Copy [`unity/Editor/ImportV3BC5NTC.cs`](unity/Editor/ImportV3BC5NTC.cs) into any `Assets/Editor/` folder in Unity 2022.3, then run:
- **`Tools → VRC Hybrid NTC → Import V3 BC5 Bundle Folder...`**
  - Auto-detects both single-bank (`v3_manifest.json`) and multi-bank (`v3_multibank_manifest.json`).
  - Loads raw DX10 `BC5_UNORM`, `BC7_UNORM_SRGB`, and `DXT1` DDS bytes verbatim (zero PNG recompression).
  - Uses `GraphicsFormatUtility.GetGraphicsFormat` with explicit `mipCount` so 2-mip BC5 arrays serialize at exact `1.25×` VRAM (avoiding Unity's 12-mip over-allocation bug).
  - Enforces **`TextureWrapMode.Clamp`** on `V3_BasisArray` (zero wrap bleed at tile boundaries).
  - Preserves existing asset GUIDs on reimport and wires up a ready-to-use PBR Material.

---

## 3. Legacy / Ultra-Tight-VRAM V2: Hybrid Laplacian BC1 + MLP (`vrc_hybrid_ntc.py`)

If your VRAM budget is **under `1K BC1`** (`4.9–10.4 MiB` for 8×2K variants) and BC1-level fidelity (`34–41 dB` vs. BC1, `32–35 dB` vs. PNG) is sufficient, the original V2 Laplacian BC1+MLP toolchain remains fully supported alongside V3:

- **CLI & Unity Importer:** [`vrc_hybrid_ntc.py`](vrc_hybrid_ntc.py) (`analyze`, `encode`, `verify`, `pack-banks` with `RGBAHalf` `WeightLUT`) + [`unity/Editor/ImportHybridNTC.cs`](unity/Editor/ImportHybridNTC.cs) + [`unity/Editor/HybridNTCDemoPreview.cs`](unity/Editor/HybridNTCDemoPreview.cs).
- **V2 Benchmarks & Moving-Camera Proofs:** Full V2 DX11 hardware timing & `.vrca` audit in [`docs/dx11_perf_report.md`](docs/dx11_perf_report.md), visual reports ([`shimmer_and_pareto.png`](docs/media/shimmer_and_pareto.png), [`closeup_comparison.png`](docs/media/closeup_comparison.png), [`unity_3d_comparison.png`](docs/media/unity_3d_comparison.png), [`gpu_timing_chart.png`](docs/media/gpu_timing_chart.png)), and moving-camera MP4 captures ([`transition_seam_motion.mp4`](docs/media/transition_seam_motion.mp4), [`full_distance_sweep.mp4`](docs/media/full_distance_sweep.mp4), [`unity_3d_motion_sweep.mp4`](docs/media/unity_3d_motion_sweep.mp4)).

<details>
<summary>V2 BC1+MLP Quickstart Commands (click to expand)</summary>

```bash
python vrc_hybrid_ntc.py analyze --input-dir /path/to/variant_pngs --mask /path/to/uv_mask.png
python vrc_hybrid_ntc.py encode \
  --input-dir /path/to/variant_pngs --mask /path/to/uv_mask.png \
  --output-dir /path/to/v2_bundle --preset high --mode laplacian_srgb \
  --coarse-size 1024 --width 24 --steps 7000 --refine-passes 3
python vrc_hybrid_ntc.py verify --bundle-dir /path/to/v2_bundle
```

</details>

---

## 4. Verification Boundaries & Repository Layout

- **Verified:**
  - Exact DX10 `BC5_UNORM`, `BC7_UNORM_SRGB`, `RGBA32` (`Clamp`) DDS/raw round-trips and C++ HLSL parity (`0.00e+00`) in `vrc_bc5_ntc.py verify`.
  - Real Unity 2022.3.22f1 + VRChat SDK Win64 DX11 shader compilation (`0` errors / `0` warnings across all passes) and `.vrca` binary verification (`RG_BC5_UNorm` exact `m2`, `RGBA_BC7_SRGB`, `R8G8B8A8_UNorm` `Clamp`, zero stale textures).
  - Live Win64 DX11 `ps_5_0` bytecode disassembly via Unity's `D3DCompiler_47.dll -O3` (`0` register spills, `0 B` ICB, verified `[branch]` far isolation) + measured RTX 4070 Ti `D3D11_QUERY_TIMESTAMP` frame timings via Wine64 + DXVK 2.6.2.
- **Platform scope:** PC VRChat only (DX11 SM 5.0); VRChat Quest/Android forbids custom shaders.
- **Repository layout & licensing:**
  - **V3 (Recommended):** [`vrc_bc5_ntc.py`](vrc_bc5_ntc.py), [`unity/Editor/ImportV3BC5NTC.cs`](unity/Editor/ImportV3BC5NTC.cs), [`examples/make_v3_visual_report.py`](examples/make_v3_visual_report.py), [`docs/v3_bc5_report.md`](docs/v3_bc5_report.md)
  - **V2 (Legacy BC1+MLP):** [`vrc_hybrid_ntc.py`](vrc_hybrid_ntc.py), [`unity/Editor/ImportHybridNTC.cs`](unity/Editor/ImportHybridNTC.cs), [`examples/`](examples/), [`docs/dx11_perf_report.md`](docs/dx11_perf_report.md)
  - **Phase 1 foundational study:** [`research/`](research/README.md)
  - **Licensing:** Code under [`LICENSE`](LICENSE) (MIT); all included visual media under [`ASSETS_LICENSE.md`](ASSETS_LICENSE.md) (CC0 1.0).
