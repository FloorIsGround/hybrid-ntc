// =============================================================================
// VRChat PC Avatar Multi-Variant Wardrobe NTC Shader (Case B1 Prototype)
// Target: Unity 2022.3.22f1 / DX11 Shader Model 5.0
//
// Demonstrates the Hutter-style cross-variant correlation architecture:
//   - ONE shared 4x BC1 latent pyramid (_Latent0..3) holds the high-resolution
//     garment geometry, weave, stitches, leather grain, seams, and normal detail.
//   - An Avatar 3.0 radial/toggle float `_VariantIndex` (0..7) selects an 8-dim
//     conditioning vector passed directly into the baked MLP (0 bytes of VRAM!).
//   - Supports smooth continuous blending between any two colorways via
//     `_VariantIndex` fractional part (impossible with discrete Texture2D swaps!).
//   - Keeps a 256x256 BC1 `_MainTex` (~43 KiB) for VRChat shader-blocked fallback.
// =============================================================================

Shader "Research/VRChat/NTC_Wardrobe8Variants_SM5"
{
    Properties
    {
        [Header(VRChat Safety Fallback (256px BC1 ~43 KiB))]
        _MainTex ("Safety Fallback Albedo (256px BC1)", 2D) = "white" {}

        [Header(Shared Neural Latent Pyramid (Linear BC1, sRGB OFF))]
        [NoScaleOffset] _Latent0 ("Shared Latent 0 (Full-Res BC1)", 2D) = "gray" {}
        [NoScaleOffset] _Latent1 ("Shared Latent 1 (Half-Res BC1)", 2D) = "gray" {}
        [NoScaleOffset] _Latent2 ("Shared Latent 2 (1/4-Res BC1)", 2D) = "gray" {}
        [NoScaleOffset] _Latent3 ("Shared Latent 3 (1/8-Res BC1)", 2D) = "gray" {}

        [Header(VRChat Avatar 3.0 Wardrobe Toggle)]
        // Animate this float from an FX Animator / Radial Puppet (0..7)
        _VariantIndex ("Outfit Colorway Index (0..7)", Range(0, 7)) = 0.0
        _EmissionIntensity ("Emission Intensity", Range(0, 5)) = 1.5
    }

    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" }
        LOD 300

        Pass
        {
            Name "FORWARD"
            Tags { "LightMode"="ForwardBase" }

            CGPROGRAM
            #pragma target 5.0
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase
            #pragma multi_compile_instancing

            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "UnityPBSLighting.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;
            sampler2D _Latent0, _Latent1, _Latent2, _Latent3;
            float _VariantIndex;
            float _EmissionIntensity;

            // Helper: convert continuous _VariantIndex [0..7] into two float4 one-hot / lerp weights
            // Passed as inputs x[12..19] to the Conditioned 20 -> 32 -> 32 -> 11 MLP.
            inline void vrcBuildVariantCond8(float idx, out float4 c0, out float4 c1)
            {
                float clamped = clamp(idx, 0.0f, 7.0f);
                int i0 = (int)floor(clamped);
                int i1 = min(i0 + 1, 7);
                float frac = clamped - (float)i0;

                float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                v[i0] = 1.0f - frac;
                v[i1] += frac;

                c0 = float4(v[0], v[1], v[2], v[3]);
                c1 = float4(v[4], v[5], v[6], v[7]);
            }

            // NOTE: Include exported conditioned weights header here:
            //   #include "VRC_NTC_Wardrobe8_Decoder.cginc"
            // For standalone syntax compilation without the large weight table,
            // we provide a clean stub signature matching export_hlsl.py output.
            #ifdef VRC_NTC_WARDROBE8_WEIGHTS
                #include "VRC_NTC_Wardrobe8_Decoder.cginc"
            #else
                struct VrcNtcPbrSample { float3 albedo; float3 normalTS; float ao; float roughness; float metallic; float3 emissive; };
                VrcNtcPbrSample vrcNtcDecodeWardrobe8(float4 p0, float4 p1, float4 p2, float4 c0, float4 c1)
                {
                    VrcNtcPbrSample o;
                    o.albedo = saturate(p0.rgb * (0.5f + 0.5f * c0.rgb + 0.5f * c1.rgb));
                    o.normalTS = float3(0, 0, 1);
                    o.ao = 1.0f;
                    o.roughness = 0.5f;
                    o.metallic = 0.0f;
                    o.emissive = 0.0f;
                    return o;
                }
            #endif

            struct appdata
            {
                float4 vertex  : POSITION;
                float3 normal  : NORMAL;
                float4 tangent : TANGENT;
                float2 uv      : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float4 pos      : SV_POSITION;
                float2 uv       : TEXCOORD0;
                float3 worldPos : TEXCOORD1;
                float3 tspace0  : TEXCOORD2;
                float3 tspace1  : TEXCOORD3;
                float3 tspace2  : TEXCOORD4;
                SHADOW_COORDS(5)
                UNITY_VERTEX_INPUT_INSTANCE_ID
                UNITY_VERTEX_OUTPUT_STEREO
            };

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;

                float3 wNormal  = UnityObjectToWorldNormal(v.normal);
                float3 wTangent = UnityObjectToWorldDir(v.tangent.xyz);
                float3 wBitangent = cross(wNormal, wTangent) * (v.tangent.w * unity_WorldTransformParams.w);
                o.tspace0 = float3(wTangent.x, wBitangent.x, wNormal.x);
                o.tspace1 = float3(wTangent.y, wBitangent.y, wNormal.y);
                o.tspace2 = float3(wTangent.z, wBitangent.z, wNormal.z);
                TRANSFER_SHADOW(o);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);

                float3 l0 = tex2D(_Latent0, i.uv).rgb;
                float3 l1 = tex2D(_Latent1, i.uv).rgb;
                float3 l2 = tex2D(_Latent2, i.uv).rgb;
                float3 l3 = tex2D(_Latent3, i.uv).rgb;
                float4 p0 = float4(l0.rgb, l1.r);
                float4 p1 = float4(l1.gb,  l2.rg);
                float4 p2 = float4(l2.b,   l3.rgb);

                float4 c0, c1;
                vrcBuildVariantCond8(_VariantIndex, c0, c1);

                VrcNtcPbrSample pbr = vrcNtcDecodeWardrobe8(p0, p1, p2, c0, c1);

                float3 albedoLinear = GammaToLinearSpace(pbr.albedo);
                float3 worldNormal = normalize(float3(
                    dot(i.tspace0, pbr.normalTS),
                    dot(i.tspace1, pbr.normalTS),
                    dot(i.tspace2, pbr.normalTS)));

                float3 viewDir  = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);

                float oneMinusReflectivity;
                float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(
                    albedoLinear, pbr.metallic, specColor, oneMinusReflectivity);
                float smoothness = saturate(1.0f - pbr.roughness);

                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight mainLight;
                mainLight.color = _LightColor0.rgb * atten;
                mainLight.dir   = lightDir;

                UnityIndirect gi;
                gi.diffuse  = max(0.0f, ShadeSH9(float4(worldNormal, 1.0f))) * pbr.ao;
                float4 envSample = UNITY_SAMPLE_TEXCUBE_LOD(
                    unity_SpecCube0, reflect(-viewDir, worldNormal),
                    (1.0f - smoothness) * UNITY_SPECCUBE_LOD_STEPS);
                gi.specular = DecodeHDR(envSample, unity_SpecCube0_HDR) * pbr.ao;

                float4 col = UNITY_BRDF_PBS(
                    diffColor, specColor, oneMinusReflectivity, smoothness,
                    worldNormal, viewDir, mainLight, gi);
                col.rgb += GammaToLinearSpace(pbr.emissive) * _EmissionIntensity;
                col.a = 1.0f;
                return col;
            }
            ENDCG
        }
    }
    Fallback "Standard"
}
