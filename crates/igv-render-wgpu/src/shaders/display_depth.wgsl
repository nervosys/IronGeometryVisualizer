// `--display-depth`: visualise the opaque reverse-Z depth buffer (1 = near, 0 = far/background) as grayscale
// (0 = near, 1 = far/background, matching OpenGL / F3D), or through the active colormap when `--scalar-coloring` is on.

@group(1) @binding(0) var depth_tex: texture_depth_2d;
@group(2) @binding(0) var cmap_lut: texture_2d<f32>;
@group(2) @binding(1) var cmap_samp: sampler;

struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) i: u32) -> FsOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: FsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

@fragment
fn fs_display_depth(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let z_rev = textureLoad(depth_tex, p, 0);
    let depth = clamp(1.0 - z_rev, 0.0, 1.0);
    if (has_flag(FLAG_SCALAR)) {
        let c = textureSampleLevel(cmap_lut, cmap_samp, lut_uv(depth), 0.0).rgb;
        return vec4<f32>(srgb_encode(c), 1.0);
    }
    return vec4<f32>(vec3<f32>(depth), 1.0);
}
