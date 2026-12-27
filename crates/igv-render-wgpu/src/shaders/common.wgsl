// Shared declarations: frame uniform, per-draw uniform, colour helpers, tone mapping.

const PI: f32 = 3.14159265358979;

struct Light {
    pos_kind: vec4<f32>,
    color: vec4<f32>,
    spot: vec4<f32>,
    extra: vec4<f32>,
};

struct Frame {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    shadow_from_view: mat4x4<f32>,
    env_from_view: mat4x4<f32>,
    view_rot: mat4x4<f32>,
    sh: array<vec4<f32>, 9>,
    lights: array<Light, 8>,
    viewport: vec4<f32>,
    bg: vec4<f32>,
    misc0: vec4<f32>,          // near, far, exposure, pixel_scale
    misc1: vec4<f32>,          // ambient, env_max_lod, scalar_lo, scalar_hi
    misc2: vec4<u32>,          // num_lights, flags, tone_mapping, seed
    override_color: vec4<f32>, // rgb, opacity
    override_mr: vec4<f32>,    // metallic, roughness, point_size, line_width
    edge_color: vec4<f32>,
    misc3: vec4<f32>,          // shadow texel (world), shadow bias, ao radius, ao strength
    misc4: vec4<f32>,
    ov0: vec4<f32>,            // emissive factor rgb, normal scale
    ov1: vec4<f32>,            // base ior, unused
    flow: vec4<f32>,           // flow dash phase, lit fraction, unused, unused
    axis_colors: array<vec4<f32>, 3>, // X, Y, Z axes triad colours (sRGB-encoded RGB)
    tex_xf0: vec4<f32>,        // global --textures-transform row 0: a, b, tx, 0
    tex_xf1: vec4<f32>,        // global --textures-transform row 1: c, d, ty, 0
    burns: array<vec4<f32>, 4>, // two of: origin in view space, age in seconds (< 0: none); up in view space, reach
};

struct Draw {
    mv: mat4x4<f32>,
    color: vec4<f32>,
    params: vec4<f32>,         // width_px, bias_mul, bias_add, flow dash spacing (lines)
    misc: vec4<u32>,           // x: flags (bit1 = scalar, bit2 = flow dashes on lines)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> draw: Draw;

const FLAG_ORTHO: u32 = 1u;
const FLAG_SHADOWS: u32 = 2u;
const FLAG_AO: u32 = 4u;
const FLAG_SCALAR: u32 = 8u;
const FLAG_OVERRIDE_COLOR: u32 = 16u;
const FLAG_OVERRIDE_METALLIC: u32 = 32u;
const FLAG_OVERRIDE_ROUGHNESS: u32 = 64u;
const FLAG_OPACITY: u32 = 128u;
const FLAG_SCALAR_DIRECT: u32 = 256u;
const FLAG_MIRROR: u32 = 512u;
const FLAG_OV_BASE_TEX: u32 = 1024u;
const FLAG_OV_MR_TEX: u32 = 2048u;
const FLAG_OV_EMIS_TEX: u32 = 4096u;
const FLAG_OV_NORMAL_TEX: u32 = 8192u;
const FLAG_CHECKER: u32 = 16384u;
const FLAG_MATCAP: u32 = 32768u;
const FLAG_OV_EMIS_FACTOR: u32 = 65536u;
const FLAG_OV_NORMAL_SCALE: u32 = 131072u;
const FLAG_OV_IOR: u32 = 262144u;
const FLAG_FORCE_UNLIT: u32 = 524288u;
const FLAG_FORCE_LIT: u32 = 1048576u;
const FLAG_SCALAR_UNCERTIFIED: u32 = 2097152u;
const FLAG_TARGET_SRGB: u32 = 4194304u;
const FLAG_OPAQUE_ALPHA: u32 = 8388608u;

fn has_flag(f: u32) -> bool { return (frame.misc2.y & f) != 0u; }

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn aces_fitted(c_in: vec3<f32>) -> vec3<f32> {
    let m_in = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777));
    let m_out = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602));
    let v = m_in * (c_in / 0.6);
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(m_out * (a / b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn khronos_neutral(c_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    var c = c_in;
    let x = min(c.r, min(c.g, c.b));
    var offset = 0.04;
    if (x < 0.08) { offset = x - 6.25 * x * x; }
    c = c - offset;
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start_compression) { return c; }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    c = c * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(c, vec3<f32>(new_peak), g);
}

// mode: 0 = none (clamp), 1 = ACES fitted, 2 = Khronos PBR neutral
fn tonemap(c: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 1u) { return aces_fitted(c); }
    if (mode == 2u) { return clamp(khronos_neutral(c), vec3<f32>(0.0), vec3<f32>(1.0)); }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Scalar colouring: colormap lookup (texture is sRGB-encoded, so sampling returns linear).
fn scalar_t(v: f32) -> f32 {
    let lo = frame.misc1.z;
    let hi = frame.misc1.w;
    return clamp((v - lo) / max(hi - lo, 1e-30), 0.0, 1.0);
}

// Direct scalars (F3D `--coloring-component=-2`): the CPU packs the colour as 0x3F000000 | b << 16 | g << 8 | r
// into the f32 slot (a normal float in [0.5, 2), so it survives a load untouched). The colour is display-referred
// (sRGB); the result is linear.
fn direct_rgb(s: f32) -> vec3<f32> {
    let u = bitcast<u32>(s);
    let c = vec3<f32>(f32(u & 255u), f32((u >> 8u) & 255u), f32((u >> 16u) & 255u)) / 255.0;
    return srgb_decode(c);
}

fn lut_uv(t: f32) -> vec2<f32> {
    return vec2<f32>((t * 255.0 + 0.5) / 256.0, 0.5);
}
