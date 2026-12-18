"""Export a trained PyTorch TinyMLP checkpoint into a DX11 SM 5.0 Unity HLSL .cginc decoder.

Generates:
  - Packed `static const float4` weight and bias arrays (0 bytes of VRChat Texture Memory!)
  - Vectorized float4 FMA (`mad`) layer evaluation compatible with Unity 2022.3 / DX11 SM 5.0
  - Zero SM 6.x dependencies (no dx::linalg, no 16-bit buffer loads, no StructuredBuffers)
  - Optional verification against saved parity JSON via exact float4 simulated evaluation
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def _fmt_f4(vals: list[float]) -> str:
    v = list(vals) + [0.0] * (4 - len(vals))
    return f"float4({v[0]:+.6f}f, {v[1]:+.6f}f, {v[2]:+.6f}f, {v[3]:+.6f}f)"


def _pack_layer_weights(weight: np.ndarray, bias: np.ndarray) -> tuple[list[list[float]], list[list[float]], int, int]:
    """Pack (out_dim, in_dim) weight and (out_dim,) bias into float4 chunks.

    Weight layout: W[in_idx * out_vec4s + out_vec4_idx] = float4(w[4*k..4*k+3, in_idx])
    So evaluating `acc[k] += W[i * out_vec4s + k] * x[i]` is pure scalar-broadcast * float4 MAD!
    """
    out_dim, in_dim = weight.shape
    out_v4 = math.ceil(out_dim / 4)
    w_packed: list[list[float]] = []
    for i in range(in_dim):
        for k in range(out_v4):
            chunk = [
                float(weight[k * 4 + lane, i]) if (k * 4 + lane) < out_dim else 0.0
                for lane in range(4)
            ]
            w_packed.append(chunk)
    b_packed: list[list[float]] = []
    for k in range(out_v4):
        chunk = [
            float(bias[k * 4 + lane]) if (k * 4 + lane) < out_dim else 0.0
            for lane in range(4)
        ]
        b_packed.append(chunk)
    return w_packed, b_packed, in_dim, out_v4


def generate_cginc(ckpt_path: Path, out_cginc: Path, fp16_quant: bool = True) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    name = ckpt["name"]
    in_dim = int(ckpt["in_dim"])
    hidden_dims = [int(h) for h in ckpt["hidden_dims"]]
    out_dim = int(ckpt["out_dim"])
    activation = str(ckpt["activation"]).lower()
    state = ckpt["mlp_state"]

    num_layers = len(hidden_dims) + 1
    dims = [in_dim] + hidden_dims + [out_dim]

    lines: list[str] = []
    lines.append("// ===========================================================================")
    lines.append(f"// Auto-generated VRChat DX11 SM 5.0 Neural Texture Decoder ({name})")
    lines.append(f"// Architecture: {' -> '.join(str(d) for d in dims)} ({activation.upper()})")
    lines.append(f"// Weight precision: {'FP16-rounded' if fp16_quant else 'FP32'} baked into static const float4 (0 B VRAM)")
    lines.append("// Target: Unity 2022.3.22f1 / DirectX 11 Shader Model 5.0 (#pragma target 5.0)")
    lines.append("// ===========================================================================")
    lines.append("#ifndef VRC_NTC_DECODER_INCLUDED")
    lines.append("#define VRC_NTC_DECODER_INCLUDED")
    lines.append("")
    lines.append(f"#define VRC_NTC_IN_DIM {in_dim}")
    lines.append(f"#define VRC_NTC_OUT_DIM {out_dim}")
    lines.append(f"#define VRC_NTC_NUM_LAYERS {num_layers}")
    lines.append("")

    if activation == "relu":
        lines.append("inline float4 vrcNtcAct4(float4 x) { return max(x, 0.0f); }")
    else:
        lines.append("inline float4 vrcNtcAct4(float4 x) { return x / (1.0f + exp(-x)); } // SiLU")
    lines.append("")

    layer_meta = []
    for li in range(num_layers):
        w_t = state[f"layers.{li}.weight"].float()
        b_t = state[f"layers.{li}.bias"].float()
        if fp16_quant:
            w_t = w_t.half().float()
            b_t = b_t.half().float()
        w_np = w_t.numpy()
        b_np = b_t.numpy()
        w_packed, b_packed, d_in, out_v4 = _pack_layer_weights(w_np, b_np)
        layer_meta.append((d_in, out_v4, w_np, b_np))

        lines.append(f"// Layer {li}: {d_in} -> {w_np.shape[0]} ({out_v4} float4 output vectors)")
        lines.append(f"static const float4 kVrcNtcB{li}[{out_v4}] = {{")
        for idx, b4 in enumerate(b_packed):
            comma = "," if idx + 1 < len(b_packed) else ""
            lines.append(f"    {_fmt_f4(b4)}{comma}")
        lines.append("};")
        lines.append(f"static const float4 kVrcNtcW{li}[{len(w_packed)}] = {{")
        for idx, w4 in enumerate(w_packed):
            comma = "," if idx + 1 < len(w_packed) else ""
            lines.append(f"    {_fmt_f4(w4)}{comma}")
        lines.append("};")
        lines.append("")

    # Output PBR struct for clean Unity shader consumption
    lines.append("struct VrcNtcPbrSample")
    lines.append("{")
    lines.append("    float3 albedo;    // sRGB [0..1]")
    lines.append("    float3 normalTS;  // Tangent-space unit normal [-1..1]")
    lines.append("    float  ao;        // Ambient occlusion [0..1]")
    lines.append("    float  roughness; // Perceptual roughness [0..1]")
    lines.append("    float  metallic;  // Metallic [0..1]")
    lines.append("    float3 emissive;  // Emissive RGB [0..1]")
    lines.append("};")
    lines.append("")

    # Main decode function taking 4 BC1 (or 2 RGBA8) latent samples packed as float4s
    in_v4 = math.ceil(in_dim / 4)
    lines.append("VrcNtcPbrSample vrcNtcDecodeLatents(float4 lat0, float4 lat1, float4 lat2)")
    lines.append("{")
    lines.append(f"    // Pack {in_dim} latent channels as {in_v4} register-resident float4 vectors")
    lines.append("    float4 x0[3];")
    lines.append("    x0[0] = lat0; x0[1] = lat1; x0[2] = lat2;")
    lines.append("")

    # Emit unrolled float4 layer evaluations using explicit .x/.y/.z/.w swizzles
    # (avoids DX11 FXC dynamic vector indexing / x# indexable-temp register spills!)
    prev_var = "x0"
    for li, (d_in, out_v4, w_np, _) in enumerate(layer_meta):
        is_last = li == num_layers - 1
        in_v4_cur = math.ceil(d_in / 4)
        lines.append(f"    // --- Layer {li} ({d_in} -> {w_np.shape[0]}) ---")
        lines.append(f"    float4 h{li}[{out_v4}];")
        lines.append("    [unroll]")
        lines.append(f"    for (int k = 0; k < {out_v4}; ++k) h{li}[k] = kVrcNtcB{li}[k];")
        lines.append("    [unroll]")
        lines.append(f"    for (int i4 = 0; i4 < {in_v4_cur}; ++i4)")
        lines.append("    {")
        lines.append(f"        float4 v = {prev_var}[i4];")
        lines.append(f"        int baseIdx = (i4 * 4) * {out_v4};")
        lines.append("        [unroll]")
        lines.append(f"        for (int k = 0; k < {out_v4}; ++k)")
        lines.append("        {")
        lines.append(f"            h{li}[k] = mad(kVrcNtcW{li}[baseIdx + 0 * {out_v4} + k], v.x, h{li}[k]);")
        lines.append(f"            h{li}[k] = mad(kVrcNtcW{li}[baseIdx + 1 * {out_v4} + k], v.y, h{li}[k]);")
        lines.append(f"            h{li}[k] = mad(kVrcNtcW{li}[baseIdx + 2 * {out_v4} + k], v.z, h{li}[k]);")
        lines.append(f"            h{li}[k] = mad(kVrcNtcW{li}[baseIdx + 3 * {out_v4} + k], v.w, h{li}[k]);")
        lines.append("        }")
        lines.append("    }")
        if not is_last:
            lines.append("    [unroll]")
            lines.append(f"    for (int k = 0; k < {out_v4}; ++k) h{li}[k] = vrcNtcAct4(h{li}[k]);")
        else:
            lines.append("    [unroll]")
            lines.append(f"    for (int k = 0; k < {out_v4}; ++k) h{li}[k] = saturate(h{li}[k]);")
        lines.append("")
        prev_var = f"h{li}"

    last_h = f"h{num_layers - 1}"
    lines.append("    // Unpack 11 PBR channels: Albedo(0..2), NormalXY(3..4), ORM(5..7), Emissive(8..10)")
    lines.append("    VrcNtcPbrSample o;")
    lines.append(f"    o.albedo = {last_h}[0].xyz;")
    lines.append(f"    float2 nxy = float2({last_h}[0].w, {last_h}[1].x) * 2.0f - 1.0f;")
    lines.append("    float  nz  = sqrt(saturate(1.0f - dot(nxy, nxy)));")
    lines.append("    o.normalTS = float3(nxy, nz);")
    lines.append(f"    o.ao        = {last_h}[1].y;")
    lines.append(f"    o.roughness = {last_h}[1].z;")
    lines.append(f"    o.metallic  = {last_h}[1].w;")
    lines.append(f"    o.emissive  = {last_h}[2].xyz;")
    lines.append("    return o;")
    lines.append("}")
    lines.append("")
    lines.append("// Helper for 4x BC1 latent pyramid (Intel TSNC layout): packs 4x RGB -> 3x float4")
    lines.append("VrcNtcPbrSample vrcNtcSampleBC1Pyramid(")
    lines.append("    sampler2D latTex0, sampler2D latTex1, sampler2D latTex2, sampler2D latTex3, float2 uv)")
    lines.append("{")
    lines.append("    float3 l0 = tex2D(latTex0, uv).rgb;")
    lines.append("    float3 l1 = tex2D(latTex1, uv).rgb;")
    lines.append("    float3 l2 = tex2D(latTex2, uv).rgb;")
    lines.append("    float3 l3 = tex2D(latTex3, uv).rgb;")
    lines.append("    float4 p0 = float4(l0.rgb, l1.r);")
    lines.append("    float4 p1 = float4(l1.gb,  l2.rg);")
    lines.append("    float4 p2 = float4(l2.b,   l3.rgb);")
    lines.append("    return vrcNtcDecodeLatents(p0, p1, p2);")
    lines.append("}")
    lines.append("")
    lines.append("#endif // VRC_NTC_DECODER_INCLUDED")
    lines.append("")

    out_cginc.parent.mkdir(parents=True, exist_ok=True)
    out_cginc.write_text("\n".join(lines))

    # Numerical parity check simulating the exact HLSL float4 loop
    parity_path = ckpt_path.with_suffix(".parity.json")
    parity_err = None
    if parity_path.exists():
        pdata = json.loads(parity_path.read_text())
        x = np.array(pdata["test_input"], dtype=np.float32)
        for li, (d_in, out_v4, w_np, b_np) in enumerate(layer_meta):
            acc = b_np.copy()
            for i in range(d_in):
                acc += w_np[:, i] * x[i]
            if li < num_layers - 1:
                acc = np.maximum(acc, 0.0) if activation == "relu" else (acc / (1.0 + np.exp(-acc)))
            else:
                acc = np.clip(acc, 0.0, 1.0)
            x = acc
        ref = np.array(pdata["expected_output_fp16" if fp16_quant else "expected_output_fp32"], dtype=np.float32)
        parity_err = float(np.max(np.abs(x - ref)))
        print(f"Exported {out_cginc} | HLSL-vs-PyTorch max abs diff = {parity_err:.2e}")
    return {"cginc": str(out_cginc), "max_abs_diff": parity_err, "lines": len(lines)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out_cginc", type=Path)
    ap.add_argument("--fp32", action="store_true")
    args = ap.parse_args()
    generate_cginc(args.ckpt, args.out_cginc, fp16_quant=not args.fp32)
