// Depth-only pass (shadow map and SSAO prepass). Alpha-masked materials are honoured.

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    extra: vec4<f32>,
    flags: vec4<u32>,
    flags2: vec4<u32>,
};

@group(1) @binding(0) var<uniform> mat: Material;
@group(1) @binding(1) var t_base: texture_2d<f32>;
@group(1) @binding(6) var samp: sampler;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) m0: vec4<f32>,
    @location(6) m1: vec4<f32>,
    @location(7) m2: vec4<f32>,
    @location(8) m3: vec4<f32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha: f32,
};

@vertex
fn vs_depth(in: VIn) -> VOut {
    let mv = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var o: VOut;
    o.clip = frame.proj * (mv * vec4<f32>(in.pos, 1.0));
    o.uv = in.uv;
    o.alpha = in.color.a;
    return o;
}

@fragment
fn fs_depth(in: VOut) {
    let s = textureSample(t_base, samp, in.uv);
    if (mat.flags.x == 1u) {
        var a = mat.base_color.a * in.alpha;
        if (mat.flags.y != 0u) { a = a * s.a; }
        if (a < mat.params.z) { discard; }
    }
}
