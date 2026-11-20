// Image-based lighting precomputation: GGX prefiltered specular cubemap from an equirectangular map, and the
// split-sum BRDF lookup table. Fully deterministic (Hammersley sequence, no random numbers).

struct Params {
    size: u32,
    mip: u32,
    samples: u32,
    pad: u32,
    roughness: f32,
    src_w: f32,
    src_h: f32,
    max_src_lod: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var dst: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.14159265358979;

fn face_dir(face: u32, u: f32, v: f32) -> vec3<f32> {
    switch (face) {
        case 0u: { return normalize(vec3<f32>(1.0, -v, -u)); }
        case 1u: { return normalize(vec3<f32>(-1.0, -v, u)); }
        case 2u: { return normalize(vec3<f32>(u, 1.0, v)); }
        case 3u: { return normalize(vec3<f32>(u, -1.0, -v)); }
        case 4u: { return normalize(vec3<f32>(u, -v, 1.0)); }
        default: { return normalize(vec3<f32>(-u, -v, -1.0)); }
    }
}

fn equirect_uv(d: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
}

fn radical_inverse(i_in: u32) -> f32 {
    var bits = i_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, a: f32) -> vec3<f32> {
    let phi = 2.0 * PI * xi.x;
    let cos_t = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let h = vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
    var up = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n.z) > 0.999) { up = vec3<f32>(1.0, 0.0, 0.0); }
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    return normalize(tx * h.x + ty * h.y + n * h.z);
}

fn d_ggx(no_h: f32, a: f32) -> f32 {
    let a2 = a * a;
    let f = no_h * no_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * f * f);
}

@compute @workgroup_size(8, 8, 1)
fn prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.size || gid.y >= p.size) { return; }
    let u = (f32(gid.x) + 0.5) / f32(p.size) * 2.0 - 1.0;
    let v = (f32(gid.y) + 0.5) / f32(p.size) * 2.0 - 1.0;
    let n = face_dir(gid.z, u, v);
    let omega_pixel = 4.0 * PI / (p.src_w * p.src_h);
    var color = vec3<f32>(0.0);
    if (p.roughness < 0.001) {
        // Mirror: sample the source with a footprint matching the cube texel.
        let omega_cube = 4.0 * PI / (6.0 * f32(p.size) * f32(p.size));
        let lod = clamp(0.5 * log2(omega_cube / omega_pixel) + 0.5, 0.0, p.max_src_lod);
        color = textureSampleLevel(src, samp, equirect_uv(n), lod).rgb;
    } else {
        let a = p.roughness * p.roughness;
        var total = 0.0;
        for (var i = 0u; i < p.samples; i = i + 1u) {
            let xi = hammersley(i, p.samples);
            let h = importance_sample_ggx(xi, n, a);
            let l = normalize(2.0 * dot(n, h) * h - n);
            let no_l = dot(n, l);
            if (no_l > 0.0) {
                let no_h = clamp(dot(n, h), 0.0, 1.0);
                // With N = V = R: pdf = D * NoH / (4 * VoH) = D / 4.
                let pdf = d_ggx(no_h, a) * 0.25;
                let omega_s = 1.0 / (f32(p.samples) * pdf + 1e-6);
                let lod = clamp(0.5 * log2(omega_s / omega_pixel) + 1.0, 0.0, p.max_src_lod);
                color = color + textureSampleLevel(src, samp, equirect_uv(l), lod).rgb * no_l;
                total = total + no_l;
            }
        }
        color = color / max(total, 1e-6);
    }
    textureStore(dst, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(color, 1.0));
}

// Split-sum BRDF integration: x = NoV, y = roughness; output (scale, bias).
@compute @workgroup_size(8, 8, 1)
fn brdf_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.size || gid.y >= p.size) { return; }
    let no_v = max((f32(gid.x) + 0.5) / f32(p.size), 1e-3);
    let rough = max((f32(gid.y) + 0.5) / f32(p.size), 0.02);
    let a = rough * rough;
    let v = vec3<f32>(sqrt(1.0 - no_v * no_v), 0.0, no_v);
    let n = vec3<f32>(0.0, 0.0, 1.0);
    var sa = 0.0;
    var sb = 0.0;
    for (var i = 0u; i < p.samples; i = i + 1u) {
        let xi = hammersley(i, p.samples);
        let h = importance_sample_ggx(xi, n, a);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let no_l = clamp(l.z, 0.0, 1.0);
        let no_h = clamp(h.z, 0.0, 1.0);
        let vo_h = clamp(dot(v, h), 0.0, 1.0);
        if (no_l > 0.0) {
            let k = a / 2.0;
            let gv = no_v / (no_v * (1.0 - k) + k);
            let gl = no_l / (no_l * (1.0 - k) + k);
            let g_vis = (gv * gl) * vo_h / (no_h * no_v);
            let fc = pow(1.0 - vo_h, 5.0);
            sa = sa + (1.0 - fc) * g_vis;
            sb = sb + fc * g_vis;
        }
    }
    let r = vec2<f32>(sa, sb) / f32(p.samples);
    textureStore(dst, vec2<i32>(i32(gid.x), i32(gid.y)), 0, vec4<f32>(r, 0.0, 1.0));
}
