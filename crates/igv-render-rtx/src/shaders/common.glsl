// Shared declarations for the ray tracing stages. Descriptor set 0 is identical for every stage.
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : require

const float PI = 3.14159265358979323846;
const float INF = 1e30;

// 64-byte vertex shared by BLAS builds and shading.
struct Vertex {
    vec4 pos_u;   // xyz position (relative to mesh origin), w = u
    vec4 nrm_v;   // xyz normal (0 if absent), w = v
    vec4 tang;    // xyz tangent, w = handedness (0 if absent)
    vec4 col;     // linear RGBA vertex colour (1 if absent)
};

const uint MF_HAS_NORMALS = 1u;
const uint MF_HAS_UV = 2u;
const uint MF_HAS_COLORS = 4u;
const uint MF_HAS_TANGENTS = 8u;

struct InstInfo {
    uint vertexBase;
    uint indexBase;
    uint material;
    uint flags;
    uint lightBase;   // first emissive triangle index, or 0xFFFFFFFF if the instance is not light-sampled
    uint pointBase;   // first AABB / colour index for point sets
    uint shownFirst;  // points drawn, counted from pointBase
    uint shownEnd;
};

struct Material {
    vec4 baseColor;
    vec4 emissive;
    vec4 mrIorTr;     // metallic, roughness, ior, transmission
    vec4 ccAlphaNs;   // clearcoat, clearcoat roughness, alpha cutoff, normal scale
    ivec4 tex;        // base colour, metallic-roughness, normal, emissive (-1 = none, else index into textures[])
    uvec4 misc;       // x = alpha mode (0 opaque, 1 mask, 2 blend), y = bit0 unlit
    vec4 volAtten;    // xyz = Beer-Lambert absorption coefficient sigma_a (-ln(color)/distance), w = thickness
    vec4 uvXf[10];    // KHR_texture_transform rows per slot: base, mr, normal, occlusion, emissive
};

// uv' = T * R * S * uv, prebuilt on the CPU as a 2x3 matrix (two vec4 rows per slot).
vec2 xfUV(Material m, uint slot, vec2 uv) {
    vec4 r0 = m.uvXf[2u * slot], r1 = m.uvXf[2u * slot + 1u];
    return vec2(r0.x * uv.x + r0.y * uv.y + r0.z, r1.x * uv.x + r1.y * uv.y + r1.z);
}

// Emissive triangle in camera-relative world space.
struct EmTri {
    vec4 p0;   // xyz, w = selection probability
    vec4 p1;   // xyz, w = cumulative probability (inclusive)
    vec4 p2;   // xyz, w = area
    vec4 em;   // rgb emitted radiance
};

struct PLight {
    vec4 posType;    // xyz camera-relative position (point/spot) or direction towards the light (directional), w = type (0 dir, 1 point, 2 spot)
    vec4 colorInt;   // rgb = colour * intensity, w = cos(outer cone)
    vec4 dirCone;    // xyz = direction the light shines, w = cos(inner cone)
};

// 64-byte Gaussian splat for secondary-ray and shadow-ray ellipsoid BLAS tracing.
struct GpuSplat {
    vec4 posOp;      // xyz local centre, w = opacity in [0, 1]
    vec4 scaleK;     // xyz sigma scales, w = bounding radius k = sqrt(2 * ln(opacity / 0.004))
    vec4 quat;       // (w, x, y, z) normalised rotation quaternion
    vec4 colorPad;   // rgb DC linear radiance, w = unused
};

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, rgba32f) uniform image2D imgAccum;
layout(set = 0, binding = 2, rgba32f) uniform image2D imgAlbedo;
layout(set = 0, binding = 3, rgba32f) uniform image2D imgNormal;
layout(set = 0, binding = 4, std430) readonly buffer VertsBuf { Vertex verts[]; };
layout(set = 0, binding = 5, std430) readonly buffer IdxBuf { uint idx[]; };
layout(set = 0, binding = 6, std430) readonly buffer InstBuf { InstInfo insts[]; };
layout(set = 0, binding = 7, std430) readonly buffer MatBuf { Material mats[]; };
layout(set = 0, binding = 8, std430) readonly buffer EmBuf { EmTri emtris[]; };
layout(set = 0, binding = 9, std430) readonly buffer PColBuf { vec4 pcolors[]; };
layout(set = 0, binding = 10, std430) readonly buffer AabbBuf { float aabbs[]; };
layout(set = 0, binding = 11) uniform sampler2D envTex;
layout(set = 0, binding = 12, std430) readonly buffer EnvBuf { float envData[]; };
layout(set = 0, binding = 14) uniform sampler2D dfgLut;   // GGX directional albedo table (A, B)
layout(set = 0, binding = 15, std430) readonly buffer SplatsBuf { GpuSplat splats[]; };
layout(set = 0, binding = 16) uniform sampler2D textures[];
layout(set = 0, binding = 13, std140) uniform ParamsBlock {
    vec4 camFwd;       // xyz forward; w = tan(fov/2) (perspective) or half height (orthographic)
    vec4 camRight;     // xyz right; w = aspect
    vec4 camUp;        // xyz up; w = 1 if orthographic
    vec4 background;   // linear RGBA
    uvec4 cfg;         // width, height, max bounces, flags (bit0 skybox, bit1 env light on, bit2 env is HDRI)
    uvec4 cfg2;        // seed lo, seed hi, emissive triangle count, punctual light count
    vec4 sel;          // pEnvSel, pEmisSel, scene diagonal, indirect clamp
    vec4 envDims;      // width, height, light intensity scale (--light-intensity), unused
    vec4 envRotX;      // rows of the world -> environment rotation
    vec4 envRotY;
    vec4 envRotZ;
    vec4 skyZenith;
    vec4 skyHorizon;
    vec4 skyGround;
    vec4 skyUp;        // xyz up direction of the analytic sky
    vec4 keyDir;       // xyz towards the default key light, w = cos(angular radius)
    vec4 keyColor;     // rgb irradiance, w = 1 if enabled
    PLight lights[8];
} P;

// Payloads. Both carry a seed for stochastic alpha.
struct HitPayload {
    vec3 pos;  float t;          // camera-relative world position; t < 0 means miss
    vec3 gn;   uint flags;       // outward geometric normal
    vec3 sn;   int lightIdx;     // outward shading normal; emissive triangle index or -1
    vec3 albedo; float metallic;
    vec3 emission; float roughness;
    vec4 matB;                   // transmission, ior, clearcoat, clearcoat roughness
    vec4 volAtten;               // xyz = Beer-Lambert sigma_a, w = thickness
    uint seed;
};

struct ShadowPayload {
    uint occluded;
    uint seed;
};

uint pcgHash(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float hashToFloat(uint h) { return float(pcgHash(h) >> 8) * (1.0 / 16777216.0); }

uint rngState;

void rngInit(uvec2 px, uint sampleIndex, uvec2 seed) {
    rngState = pcgHash(px.x ^ pcgHash(px.y ^ pcgHash(sampleIndex ^ pcgHash(seed.x ^ pcgHash(seed.y + 0x9E3779B9u)))));
}

uint rngU() {
    rngState = rngState * 747796405u + 2891336453u;
    uint w = ((rngState >> ((rngState >> 28u) + 4u)) ^ rngState) * 277803737u;
    return (w >> 22u) ^ w;
}

float rnd() { return float(rngU() >> 8) * (1.0 / 16777216.0); }

float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float maxc(vec3 c) { return max(c.x, max(c.y, c.z)); }
float sq(float x) { return x * x; }
