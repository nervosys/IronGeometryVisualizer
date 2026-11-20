// Environment background from the equirectangular HDRI.

@group(1) @binding(0) var env_equi: texture_2d<f32>;
@group(1) @binding(1) var env_samp: sampler;

struct SOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) i: u32) -> SOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: SOut;
    o.ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    o.clip = vec4<f32>(o.ndc, 0.0, 1.0);
    return o;
}

@fragment
fn fs_sky(in: SOut) -> @location(0) vec4<f32> {
    let p = frame.inv_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    var dir = normalize(p.xyz / p.w);
    if (has_flag(FLAG_ORTHO)) { dir = vec3<f32>(0.0, 0.0, -1.0); }
    let e = normalize((frame.env_from_view * vec4<f32>(dir, 0.0)).xyz);
    let d = max(length(dpdx(e)), length(dpdy(e)));
    let dims = vec2<f32>(textureDimensions(env_equi));
    let lod = max(log2(max(d * dims.x / (2.0 * PI), 1e-6)), 0.0);
    let uv = vec2<f32>(atan2(e.z, e.x) / (2.0 * PI) + 0.5, acos(clamp(e.y, -1.0, 1.0)) / PI);
    let c = textureSampleLevel(env_equi, env_samp, uv, lod).rgb;
    return vec4<f32>(c * frame.misc1.x, 1.0);
}
