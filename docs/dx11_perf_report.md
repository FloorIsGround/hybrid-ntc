# RTX 4070 Ti shader measurements

The R5 1024 split bypassed the entire neural decoder at mip 1.5. The R4 512 split still ran it at that distance. At mip 3 both used one coarse albedo sample. The full ForwardBase pass also sampled a normal map and environment cube.

## DIRECTIONAL ForwardBase bytecode

The total counts cover all static DXBC instructions including control flow. Far and near columns cover albedo setup and the selected path, including structural tokens. Each pair gives instructions / sample operations. Native and legacy each have one path.

|Shader|Ops|MAD|Taps|Temps|Indexable|Immediate bytes|Isolated|Far|Near|
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
|[Native_2K_BC1](disasm/Native_2K_BC1.asm)|143|27|4|9|0|0|n/a|9/1|9/1|
|[Native_1K_BC1](disasm/Native_1K_BC1.asm)|143|27|4|9|0|0|n/a|9/1|9/1|
|[01_baseline_pure_legacy](disasm/01_baseline_pure_legacy.asm)|293|158|7|9|0|512|n/a|159/4|159/4|
|[r2_06_lap512_low](disasm/r2_06_lap512_low.asm)|454|286|9|19|0|2432|PASS|20/1|317/5|
|[r4_01_lap512_high](disasm/r4_01_lap512_high.asm)|463|286|9|19|0|2432|PASS|20/1|325/5|
|[r5_01_lap1024_low](disasm/r5_01_lap1024_low.asm)|463|286|9|19|0|2432|PASS|20/1|325/5|
|[r5_02_lap1024_high](disasm/r5_02_lap1024_high.asm)|463|286|9|19|0|2432|PASS|20/1|325/5|

All declare 1,104 bytes across five constant buffers. Zero indexable temps does not establish whether the native driver spilled registers. Each split shader has a three-instruction far body. FXC compiled the early return as two complementary blocks on the same predicate. The clean source removed warning X4000 in controlled O3 compiles. R4 went from 463 to 462 ops and both R5 shaders went from 463 to 456. Temps remained at 19. Timings use the built versions.

## GPU timings

Values are median / p95 in milliseconds. Columns give mip levels or an even split between mips 0 and 3.

One offscreen draw per sample, 2048x1024 and 4096x2048. Measured at both pixel counts directly. Flat screen-space geometry with repeating UVs, not headset or application frame time.
The PBR pixel shader is the original DIRECTIONAL-only DXBC directly from each bundle. Dynamic variant 1, smoothness 0.2, metallic 0, neutral normal texture, synthetic 64x64 mipped cubemap, directional light and SH, probe volume disabled. No shadows.
Decode-only uses original shader function and decoder, FXC O3 with integer split macro for preprocessing. Native controls use SampleGrad. Unmodified DDS payloads, BC1_UNORM latents and BC1_UNORM_SRGB array. Trilinear wrap, no anisotropy.
VS sets UV derivatives to 2^mip / 2048. Mixed halves are two rectangles at mips 0 and 3. Checker uses instanced 16px squares at the same two mips. Timings include tiling geometry, query effects and render-target writes. Checker does not guarantee intra-warp divergence.
Warm-cache throughput under repeated draws, no frame pacing or present. Comparisons at the microsecond scale are sensitive to quantization and clocks.

### ForwardBase PBR at 2,097,152 pixels

|Shader|0|0.5|1.5|3|Halves|16 px tiles|
|---|---:|---:|---:|---:|---:|---:|
|Native_2K_BC1|0.0348 / 0.0348|0.0348 / 0.0348|0.0348 / 0.0348|0.0348 / 0.0348|0.0348 / 0.0348|0.0389 / 0.0389|
|Native_1K_BC1|0.0338 / 0.0348|0.0338 / 0.0348|0.0338 / 0.0348|0.0338 / 0.0348|0.0328 / 0.0338|0.0369 / 0.0379|
|01_baseline_pure_legacy|0.0952 / 0.0963|0.0963 / 0.0963|0.0963 / 0.0983|0.1004 / 0.1004|0.0993 / 0.1004|0.1106 / 0.1116|
|r2_06_lap512_low|0.1577 / 0.1587|0.1577 / 0.1587|0.1638 / 0.1659|0.0358 / 0.0369|0.1014 / 0.1024|0.1219 / 0.1239|
|r4_01_lap512_high|0.1618 / 0.1618|0.1608 / 0.1618|0.1690 / 0.1700|0.0358 / 0.0369|0.1024 / 0.1034|0.1239 / 0.1260|
|r5_01_lap1024_low|0.1618 / 0.1618|0.1613 / 0.1618|0.0348 / 0.0358|0.0348 / 0.0348|0.0993 / 0.1004|0.1239 / 0.1260|
|r5_02_lap1024_high|0.1608 / 0.1638|0.1608 / 0.1618|0.0348 / 0.0358|0.0348 / 0.0348|0.0973 / 0.0983|0.1188 / 0.1208|

### ForwardBase PBR at 8,388,608 pixels

|Shader|0|0.5|1.5|3|Halves|16 px tiles|
|---|---:|---:|---:|---:|---:|---:|
|Native_2K_BC1|0.1372 / 0.1382|0.1382 / 0.1382|0.1382 / 0.1382|0.1372 / 0.1382|0.1382 / 0.1393|0.1526 / 0.1556|
|Native_1K_BC1|0.1362 / 0.1372|0.1362 / 0.1372|0.1362 / 0.1372|0.1352 / 0.1372|0.1362 / 0.1362|0.1536 / 0.1536|
|01_baseline_pure_legacy|0.3922 / 0.3932|0.3922 / 0.3973|0.3973 / 0.4014|0.3973 / 0.4014|0.3912 / 0.3912|0.4403 / 0.4413|
|r2_06_lap512_low|0.6523 / 0.6554|0.6554 / 0.6564|0.6595 / 0.6595|0.1434 / 0.1434|0.3994 / 0.4014|0.4823 / 0.4874|
|r4_01_lap512_high|0.6605 / 0.6738|0.6676 / 0.6687|0.6717 / 0.6728|0.1434 / 0.1434|0.4045 / 0.4076|0.4895 / 0.4925|
|r5_01_lap1024_low|0.6707 / 0.6728|0.6636 / 0.6646|0.1413 / 0.1423|0.1413 / 0.1454|0.4065 / 0.4116|0.4884 / 0.4946|
|r5_02_lap1024_high|0.6656 / 0.6666|0.6646 / 0.6676|0.1423 / 0.1423|0.1434 / 0.1444|0.4055 / 0.4076|0.4874 / 0.4926|

### Albedo only at 2,097,152 pixels

|Shader|0|0.5|1.5|3|Halves|16 px tiles|
|---|---:|---:|---:|---:|---:|---:|
|Native_2K_BC1|0.0102 / 0.0113|0.0102 / 0.0113|0.0102 / 0.0113|0.0102 / 0.0113|0.0113 / 0.0113|0.0143 / 0.0143|
|Native_1K_BC1|0.0102 / 0.0102|0.0102 / 0.0102|0.0102 / 0.0102|0.0102 / 0.0102|0.0102 / 0.0113|0.0133 / 0.0143|
|01_baseline_pure_legacy|0.0696 / 0.0696|0.0696 / 0.0707|0.0676 / 0.0686|0.0666 / 0.0676|0.0666 / 0.0666|0.0778 / 0.0778|
|r2_06_lap512_low|0.1352 / 0.1352|0.1311 / 0.1362|0.1352 / 0.1352|0.0102 / 0.0102|0.0727 / 0.0737|0.0881 / 0.0891|
|r4_01_lap512_high|0.1311 / 0.1311|0.1300 / 0.1341|0.1341 / 0.1352|0.0102 / 0.0102|0.0727 / 0.0727|0.0881 / 0.0891|
|r5_01_lap1024_low|0.1321 / 0.1321|0.1311 / 0.1321|0.0102 / 0.0113|0.0102 / 0.0102|0.0727 / 0.0737|0.0891 / 0.0901|
|r5_02_lap1024_high|0.1321 / 0.1321|0.1321 / 0.1321|0.0102 / 0.0113|0.0102 / 0.0102|0.0707 / 0.0717|0.0870 / 0.0891|

### Albedo only at 8,388,608 pixels

|Shader|0|0.5|1.5|3|Halves|16 px tiles|
|---|---:|---:|---:|---:|---:|---:|
|Native_2K_BC1|0.0410 / 0.0420|0.0410 / 0.0420|0.0410 / 0.0420|0.0410 / 0.0420|0.0420 / 0.0420|0.0553 / 0.0553|
|Native_1K_BC1|0.0410 / 0.0410|0.0410 / 0.0410|0.0410 / 0.0410|0.0410 / 0.0410|0.0410 / 0.0410|0.0543 / 0.0553|
|01_baseline_pure_legacy|0.2724 / 0.2755|0.2724 / 0.2744|0.2775 / 0.2806|0.2806 / 0.2806|0.2724 / 0.2755|0.3041 / 0.3062|
|r2_06_lap512_low|0.5345 / 0.5345|0.5356 / 0.5366|0.5386 / 0.5396|0.0410 / 0.0410|0.2898 / 0.2908|0.3461 / 0.3492|
|r4_01_lap512_high|0.5345 / 0.5356|0.5407 / 0.5417|0.5468 / 0.5478|0.0410 / 0.0420|0.2877 / 0.2949|0.3512 / 0.3533|
|r5_01_lap1024_low|0.5356 / 0.5396|0.5427 / 0.5427|0.0440 / 0.0451|0.0410 / 0.0410|0.2867 / 0.2929|0.3543 / 0.3564|
|r5_02_lap1024_high|0.5304 / 0.5325|0.5458 / 0.5468|0.0440 / 0.0451|0.0410 / 0.0410|0.2888 / 0.2888|0.3553 / 0.3584|

## Pixel parity

Maximum / mean absolute differences in sRGB units on a 0–255 scale. All 4,194,304 pixel centers were checked for each case. The primary comparison includes texture decoding and filtering.

|Model|Variant|0|0.5|1|2|
|---|---|---:|---:|---:|---:|
|r4_01_lap512_high|v0_white_stars|10.4585 / 0.3864|9.3103 / 0.3574|8.6836 / 0.3637|5.6016 / 0.2074|
|r4_01_lap512_high|v1_black_stars|10.8827 / 0.0880|8.2147 / 0.0836|7.8962 / 0.0960|6.1423 / 0.0529|
|r5_02_lap1024_high|v0_white_stars|9.3996 / 0.3965|5.4633 / 0.3176|4.9707 / 0.2665|5.6016 / 0.2074|
|r5_02_lap1024_high|v1_black_stars|8.0820 / 0.0745|5.5520 / 0.0649|5.0156 / 0.0634|6.1423 / 0.0529|

The separate mip 0 control reused actual hardware texture samples as decoder inputs in Python. All four comparisons had maximum errors below 0.00032. Differences persisted on the coarse-only mip 2 path in the primary test. The software texture model therefore limits end-to-end parity.

## Scope

Offscreen D3D11 through DXVK. No Unity Editor, headset, avatar geometry or VRChat client benchmarking. Native Windows driver performance, headset presentation costs and application frame times remain untested.
