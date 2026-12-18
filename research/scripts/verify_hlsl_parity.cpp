// Direct C++ compilation & execution parity harness for generated DX11 SM 5.0 .cginc files.
// Includes the actual generated HLSL .cginc source directly via lightweight float2/3/4 shims,
// verifying syntax, array bounds, swizzles, and <1e-5 numerical match vs. PyTorch!

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

struct float2 {
    float x, y;
    float2(float a = 0, float b = 0) : x(a), y(b) {}
    float2 operator*(float s) const { return {x * s, y * s}; }
    float2 operator-(float s) const { return {x - s, y - s}; }
};

struct float3 {
    float x, y, z;
    float3(float a = 0, float b = 0, float c = 0) : x(a), y(b), z(c) {}
    float3(float2 v, float c) : x(v.x), y(v.y), z(c) {}
};

struct float4 {
    float x, y, z, w;
    float4(float a = 0, float b = 0, float c = 0, float d = 0) : x(a), y(b), z(c), w(d) {}
    float4(float3 v, float d) : x(v.x), y(v.y), z(v.z), w(d) {}
    float4(float2 a, float2 b) : x(a.x), y(a.y), z(b.x), w(b.y) {}
    float4(float a, float3 v) : x(a), y(v.x), z(v.y), w(v.z) {}
    float3 xyz() const { return {x, y, z}; }
    float4 operator-() const { return {-x, -y, -z, -w}; }
    float4 operator+(float s) const { return {x + s, y + s, z + s, w + s}; }
    float4 operator/(const float4& o) const { return {x / o.x, y / o.y, z / o.z, w / o.w}; }
};
inline float4 operator+(float s, const float4& v) { return {s + v.x, s + v.y, s + v.z, s + v.w}; }
inline float4 exp(const float4& v) { return {std::exp(v.x), std::exp(v.y), std::exp(v.z), std::exp(v.w)}; }
inline float4 max(const float4& v, float s) { return {std::max(v.x, s), std::max(v.y, s), std::max(v.z, s), std::max(v.w, s)}; }
inline float4 mad(const float4& a, float b, const float4& c) {
    return {a.x * b + c.x, a.y * b + c.y, a.z * b + c.z, a.w * b + c.w};
}
inline float saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }
inline float4 saturate(const float4& v) { return {saturate(v.x), saturate(v.y), saturate(v.z), saturate(v.w)}; }
inline float dot(const float2& a, const float2& b) { return a.x * b.x + a.y * b.y; }

// Minimal stubs so we can parse the generated .cginc directly
struct sampler2D {};
inline float4 tex2D(sampler2D, float2) { return float4(0, 0, 0, 1); }

// Generated .cginc uses `.xyz` field syntax; we evaluate the preprocessed copy with `.xyz()` in test script.
#include TEST_CGINC_PATH

int main() {
    float inp[12];
    for (int i = 0; i < 12; ++i) inp[i] = 0.05f + (0.90f / 11.0f) * i;
    float4 p0(inp[0], inp[1], inp[2], inp[3]);
    float4 p1(inp[4], inp[5], inp[6], inp[7]);
    float4 p2(inp[8], inp[9], inp[10], inp[11]);

    VrcNtcPbrSample o = vrcNtcDecodeLatents(p0, p1, p2);
    float nx01 = (o.normalTS.x + 1.0f) * 0.5f;
    float ny01 = (o.normalTS.y + 1.0f) * 0.5f;
    std::printf("%.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f %.7f\n",
        o.albedo.x, o.albedo.y, o.albedo.z,
        nx01, ny01,
        o.ao, o.roughness, o.metallic,
        o.emissive.x, o.emissive.y, o.emissive.z);
    return 0;
}
