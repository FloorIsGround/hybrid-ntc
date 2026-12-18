// =============================================================================
// VRChat PC Avatar Neural Texture Compression Prototype Shader (DX11 SM 5.0)
// Target: Unity 2022.3.22f1 Built-in Render Pipeline (VRChat PC)
//
// Key VRChat Safety & Integration Features:
//   1. _MainTex holds a tiny 256x256 BC1 safety fallback (~43 KiB w/ mips) so
//      viewers who block custom shaders see the real outfit albedo, NOT latent
//      rainbow static!
//   2. _Latent0.._Latent3 hold standard BC1 linear (sRGB=OFF) latent textures
//      with full Unity hardware mipmapping & anisotropic filtering.
//   3. Tiny MLP weights live in baked `static const float4` arrays inside
//      VRC_NTC_Decoder.cginc -> 0 bytes of VRChat Texture Memory!
//   4. Pure DX11 SM 5.0 HLSL (#pragma target 5.0) -- no DX12 Cooperative Vectors,
//      no SM 6.x instructions, no StructuredBuffers.
// =============================================================================

Shader "Research/VRChat/NTC_StandardPBR_SM5"
{
    Properties
    {
        // Safety fallback ONLY: assign a 256x256 BC1 copy of Albedo here!
        // When another user's VRChat Safety blocks custom shaders, VRChat
        // falls back to Standard and displays _MainTex.
        [Header(VRChat Safety Fallback (256px BC1 ~43 KiB))]
        _MainTex ("Safety Fallback Albedo (256px BC1)", 2D) = "white" {}

        // Neural latent pyramid: import all 4 as Linear (sRGB OFF), BC1 (DXT1), MipMaps ON
        [Header(Neural Latent Pyramid (Linear BC1, sRGB OFF))]
        [NoScaleOffset] _Latent0 ("Latent 0 (Full-Res BC1)", 2D) = "gray" {}
        [NoScaleOffset] _Latent1 ("Latent 1 (1/2-Res BC1)", 2D) = "gray" {}
        [NoScaleOffset] _Latent2 ("Latent 2 (1/4-Res BC1)", 2D) = "gray" {}
        [NoScaleOffset] _Latent3 ("Latent 3 (1/8-Res BC1)", 2D) = "gray" {}

        [Header(Material Controls)]
        _NormalScale ("Normal Strength", Range(0, 2)) = 1.0
        _EmissionIntensity ("Emission Intensity", Range(0, 5)) = 1.5
        _SmoothnessScale ("Smoothness Multiplier", Range(0, 2)) = 1.0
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
            #include "VRC_NTC_Decoder.cginc"

            sampler2D _MainTex;
            float4 _MainTex_ST;

            sampler2D _Latent0;
            sampler2D _Latent1;
            sampler2D _Latent2;
            sampler2D _Latent3;

            float _NormalScale;
            float _EmissionIntensity;
            float _SmoothnessScale;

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
                float  tangentSign = v.tangent.w * unity_WorldTransformParams.w;
                float3 wBitangent = cross(wNormal, wTangent) * tangentSign;

                o.tspace0 = float3(wTangent.x, wBitangent.x, wNormal.x);
                o.tspace1 = float3(wTangent.y, wBitangent.y, wNormal.y);
                o.tspace2 = float3(wTangent.z, wBitangent.z, wNormal.z);

                TRANSFER_SHADOW(o);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);

                // 1) Decode all 11 PBR channels on the fly from 4 BC1 latent taps + baked MLP
                VrcNtcPbrSample pbr = vrcNtcSampleBC1Pyramid(
                    _Latent0, _Latent1, _Latent2, _Latent3, i.uv);

                // Convert decoded sRGB albedo/emissive to linear lighting space
                float3 albedoLinear   = GammaToLinearSpace(pbr.albedo);
                float3 emissiveLinear = GammaToLinearSpace(pbr.emissive) * _EmissionIntensity;

                // Apply normal strength & transform tangent-space normal to world space
                float3 nTS = normalize(float3(pbr.normalTS.xy * _NormalScale, pbr.normalTS.z));
                float3 worldNormal = normalize(float3(
                    dot(i.tspace0, nTS),
                    dot(i.tspace1, nTS),
                    dot(i.tspace2, nTS)));

                float3 viewDir  = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float3 lightDir = normalize(_WorldSpaceLightPos0.xyz);

                // Standard Unity PBS Metallic workflow
                float oneMinusReflectivity;
                float3 specColor;
                float3 diffColor = DiffuseAndSpecularFromMetallic(
                    albedoLinear, pbr.metallic, /*out*/ specColor, /*out*/ oneMinusReflectivity);

                float smoothness = saturate((1.0f - pbr.roughness) * _SmoothnessScale);

                UNITY_LIGHT_ATTENUATION(atten, i, i.worldPos);
                UnityLight mainLight;
                mainLight.color = _LightColor0.rgb * atten;
                mainLight.dir   = lightDir;

                UnityIndirect gi;
                gi.diffuse  = max(0.0f, ShadeSH9(float4(worldNormal, 1.0f))) * pbr.ao;
                float3 reflDir = reflect(-viewDir, worldNormal);
                float4 envSample = UNITY_SAMPLE_TEXCUBE_LOD(
                    unity_SpecCube0, reflDir, (1.0f - smoothness) * UNITY_SPECCUBE_LOD_STEPS);
                gi.specular = DecodeHDR(envSample, unity_SpecCube0_HDR) * pbr.ao;

                float4 col = UNITY_BRDF_PBS(
                    diffColor, specColor, oneMinusReflectivity, smoothness,
                    worldNormal, viewDir, mainLight, gi);
                col.rgb += emissiveLinear;
                col.a = 1.0f;
                return col;
            }
            ENDCG
        }
    }

    // Standard fallback ensures shadow casting and safety fallback compatibility
    Fallback "Standard"
}
