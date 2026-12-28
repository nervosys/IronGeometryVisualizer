//! Plain-old-data structs shared with the WGSL shaders, plus small numeric helpers.

use bytemuck::{Pod, Zeroable};

pub const MAX_LIGHTS: usize = 8;

/// Interleaved mesh vertex (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Snorm16x4: xyz tangent, w handedness (0 = absent, derive TBN in the fragment shader).
    pub tangent: [i16; 4],
    /// Float16x4 linear RGBA vertex colour.
    pub color: [u16; 4],
}

pub const VERTEX_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x2,
    3 => Snorm16x4,
    4 => Float16x4,
];

pub fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRS,
    }
}

/// Compact point (16 bytes): position + sRGB-encoded colour.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PointVertex {
    pub pos: [f32; 3],
    pub color: [u8; 4],
}

/// Per-instance data (128 bytes) in the instance vertex buffer.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct InstanceData {
    pub mv: [[f32; 4]; 4],
    pub nrm: [[f32; 4]; 3],
    pub misc: [u32; 4],
}

pub const INSTANCE_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
    9 => Float32x4,
    10 => Float32x4,
    11 => Float32x4,
    12 => Uint32x4,
];

pub fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceData>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRS,
    }
}

/// Per-draw uniform (dynamic offset) used by points, lines and edges.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct DrawUniform {
    pub mv: [[f32; 4]; 4],
    pub color: [f32; 4],
    /// width_px, depth_bias_mul, depth_bias_add, flags
    pub params: [f32; 4],
    pub misc: [u32; 4],
}

pub const INST_FLAG_HAS_NORMALS: u32 = 1;
pub const INST_FLAG_SCALAR: u32 = 2;
/// Line draws: the mesh has a flow parameter buffer and draws animated dashes (`DrawUniform::params[3]` is the
/// dash spacing in parameter units).
pub const INST_FLAG_FLOW: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuLight {
    /// xyz: direction to the light (directional) or view-space position; w: kind (0 dir, 1 point, 2 spot)
    pub pos_kind: [f32; 4],
    /// rgb premultiplied by intensity
    pub color: [f32; 4],
    /// xyz: spot axis (view space), w: cos outer
    pub spot: [f32; 4],
    /// x: casts shadow, y: cos inner
    pub extra: [f32; 4],
}

pub const FLAG_ORTHO: u32 = 1;
pub const FLAG_SHADOWS: u32 = 2;
pub const FLAG_AO: u32 = 4;
pub const FLAG_SCALAR: u32 = 8;
pub const FLAG_OVERRIDE_COLOR: u32 = 16;
pub const FLAG_OVERRIDE_METALLIC: u32 = 32;
pub const FLAG_OVERRIDE_ROUGHNESS: u32 = 64;
pub const FLAG_OPACITY: u32 = 128;
pub const FLAG_SCALAR_DIRECT: u32 = 256;
/// Mirrored (grid reflection) pass: triangle winding is inverted.
pub const FLAG_MIRROR: u32 = 512;
/// Override textures (`--texture-*`), `--emissive-factor`, `--normal-scale`, `--base-ior`, `--checkerboard`.
pub const FLAG_OV_BASE_TEX: u32 = 1024;
pub const FLAG_OV_MR_TEX: u32 = 2048;
pub const FLAG_OV_EMIS_TEX: u32 = 4096;
pub const FLAG_OV_NORMAL_TEX: u32 = 8192;
pub const FLAG_CHECKER: u32 = 16384;
pub const FLAG_MATCAP: u32 = 32768;
pub const FLAG_OV_EMIS_FACTOR: u32 = 65536;
pub const FLAG_OV_NORMAL_SCALE: u32 = 131072;
pub const FLAG_OV_IOR: u32 = 262144;
/// `--unlit=true` / `--unlit=false` lighting override.
pub const FLAG_FORCE_UNLIT: u32 = 524288;
pub const FLAG_FORCE_LIT: u32 = 1048576;
/// Active Physicality scalar field is not certified: hatch and dim it visually.
pub const FLAG_SCALAR_UNCERTIFIED: u32 = 2097152;
/// Direct tonemap pass targets an sRGB texture format (hardware encodes linear -> sRGB).
pub const FLAG_TARGET_SRGB: u32 = 4194304;
/// Direct tonemap pass forces output alpha to 1.0 (window swapchain target).
pub const FLAG_OPAQUE_ALPHA: u32 = 8388608;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub shadow_from_view: [[f32; 4]; 4],
    pub env_from_view: [[f32; 4]; 4],
    pub view_rot: [[f32; 4]; 4],
    pub sh: [[f32; 4]; 9],
    pub lights: [GpuLight; MAX_LIGHTS],
    pub viewport: [f32; 4],
    pub bg: [f32; 4],
    /// near, far, exposure (linear multiplier), pixel_scale
    pub misc0: [f32; 4],
    /// ambient intensity, env max lod, scalar lo, scalar hi
    pub misc1: [f32; 4],
    /// num_lights, flags, tone_mapping, seed
    pub misc2: [u32; 4],
    /// rgb override, opacity
    pub override_color: [f32; 4],
    /// metallic, roughness, point_size, line_width
    pub override_mr: [f32; 4],
    pub edge_color: [f32; 4],
    /// shadow texel (world), shadow bias, ao radius, ao strength
    pub misc3: [f32; 4],
    /// scalar bar rect (px): x, y, w, h ; unused otherwise
    pub misc4: [f32; 4],
    /// emissive factor rgb override, normal scale override
    pub ov0: [f32; 4],
    /// base ior override, unused
    pub ov1: [f32; 4],
    /// Animated flow dashes: phase in [0, 1), lit fraction of a period, unused, unused.
    pub flow: [f32; 4],
    /// Axes triad colours (X, Y, Z) in sRGB-encoded RGB (for the LDR overlay target), w unused.
    pub axis_colors: [[f32; 4]; 3],
    /// Global `--textures-transform` 2x3 affine matrix rows: `[a, b, tx, 0]`, `[c, d, ty, 0]`.
    pub tex_xf0: [f32; 4],
    pub tex_xf1: [f32; 4],
    /// Burning splats, two of: origin in view space and age in seconds (below 0: none); up in view space and reach.
    pub burns: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct MaterialUniform {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],
    /// metallic, roughness, alpha cutoff, normal scale
    pub params: [f32; 4],
    /// clearcoat, clearcoat roughness, occlusion strength, ior
    pub extra: [f32; 4],
    /// alpha_mode (0 opaque, 1 mask, 2 blend), has_base, has_mr, has_normal
    pub flags: [u32; 4],
    /// has_occ, has_emissive, double_sided, 0
    pub flags2: [u32; 4],
    /// `KHR_texture_transform` per slot (base, metallic-roughness, normal, occlusion, emissive), two rows each:
    /// `[a, b, tx, 0]` then `[c, d, ty, 0]`, so `uv' = (row0 . (u, v, 1), row1 . (u, v, 1))`.
    pub uv_xf: [[f32; 4]; 10],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct PostParams {
    pub target_srgb: u32,
    pub mode: u32,
    pub a: u32,
    pub b: u32,
    pub texel: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GridUniform {
    pub center_view: [f32; 4],
    pub u_view: [f32; 4],
    pub v_view: [f32; 4],
    /// half_size, spacing, fade_radius, subdivisions per major square
    pub dims: [f32; 4],
    /// phase of minor lines (xy) and major lines (zw)
    pub phase: [f32; 4],
    pub color: [f32; 4],
    /// Linear RGB colour of the world origin axis along `u` (w = 1 when coloured, 0 = plain grid colour).
    pub axis_u_color: [f32; 4],
    /// Linear RGB colour of the world origin axis along `v` (w = 1 when coloured, 0 = plain grid colour).
    pub axis_v_color: [f32; 4],
    /// World coordinates `(cu, cv)` of `center_view` along `u` and `v`, so `local + origin_uv.xy` is world `(u, v)`.
    pub origin_uv: [f32; 4],
}

/// Maximum segments in the `--axes-grid` box.
pub const AXES_GRID_MAX_SEGS: usize = 96;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct AxesGridUniform {
    pub color: [f32; 4],
    /// Pairs of view-space endpoints (xyz, w unused).
    pub segs: [[f32; 4]; AXES_GRID_MAX_SEGS * 2],
}

impl Default for AxesGridUniform {
    fn default() -> Self {
        Self { color: [0.0; 4], segs: [[0.0; 4]; AXES_GRID_MAX_SEGS * 2] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct IblParams {
    pub size: u32,
    pub mip: u32,
    pub samples: u32,
    pub pad: u32,
    pub roughness: f32,
    pub src_w: f32,
    pub src_h: f32,
    pub max_src_lod: f32,
}

pub fn mat4_to_f32(m: &glam::DMat4) -> [[f32; 4]; 4] {
    let c = m.to_cols_array();
    let mut out = [[0.0f32; 4]; 4];
    for (i, col) in out.iter_mut().enumerate() {
        for (j, v) in col.iter_mut().enumerate() {
            *v = c[i * 4 + j] as f32;
        }
    }
    out
}

/// IEEE binary32 -> binary16, round to nearest even, saturating to the finite range.
pub fn f32_to_f16(v: f32) -> u16 {
    let v = if v.is_nan() { 0.0 } else { v.clamp(-65504.0, 65504.0) };
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 0 {
        return sign; // zero / f32 denormal
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x0080_0000) >> (1 - e);
        let round = (m >> 13) & 1;
        let m = (m + 0x0fff + round) >> 13;
        return sign | m as u16;
    }
    let round = (man >> 13) & 1;
    let r = ((e as u32) << 10) + ((man + 0x0fff + round) >> 13);
    if r >= 0x7c00 {
        return sign | 0x7bff;
    }
    sign | r as u16
}

pub fn snorm16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

pub fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversion() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(1e9), 0x7bff);
    }

    #[test]
    fn struct_sizes_are_16_aligned() {
        assert_eq!(std::mem::size_of::<FrameUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<InstanceData>(), 128);
        assert_eq!(std::mem::size_of::<Vertex>(), 48);
        assert_eq!(std::mem::size_of::<DrawUniform>(), 112);
        assert_eq!(std::mem::size_of::<MaterialUniform>(), 256);
        assert_eq!(std::mem::size_of::<GridUniform>(), 144);
    }
}
