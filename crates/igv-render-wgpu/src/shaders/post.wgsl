// Post passes without the frame uniform: OIT composite, AO blur, FXAA, SSAA downsample, plain copy.

struct Post {
    target_srgb: u32,
    mode: u32,
    opaque_alpha: u32,
    pad: u32,
    texel: vec4<f32>,   // 1/w, 1/h of the source texture
};

@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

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

fn srgb_decode3(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn srgb_encode3(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

// Convert an sRGB-encoded colour to what the render target expects.
fn finish(c: vec4<f32>) -> vec4<f32> {
    var rgb = c.rgb;
    if (post.target_srgb != 0u) { rgb = srgb_decode3(rgb); }
    var a = c.a;
    if (post.opaque_alpha != 0u) { a = 1.0; }
    return vec4<f32>(rgb, a);
}

// Weighted blended OIT composite. tex_a = accumulation, tex_b = revealage. Output is premultiplied.
@fragment
fn fs_oit(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let accum = textureLoad(tex_a, p, 0);
    let reveal = textureLoad(tex_b, p, 0).r;
    if (accum.a < 1e-6 && reveal > 0.9999) { discard; }
    let avg = accum.rgb / max(accum.a, 1e-6);
    let a = clamp(1.0 - reveal, 0.0, 1.0);
    return vec4<f32>(avg * a, a);
}

// 4x4 box blur of the raw SSAO texture (removes the 4x4 noise tile).
@fragment
fn fs_blur(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let dims = vec2<i32>(textureDimensions(tex_a));
    var sum = 0.0;
    for (var j = -2; j < 2; j = j + 1) {
        for (var i = -2; i < 2; i = i + 1) {
            let q = clamp(p + vec2<i32>(i, j), vec2<i32>(0), dims - vec2<i32>(1));
            sum = sum + textureLoad(tex_a, q, 0).r;
        }
    }
    return vec4<f32>(sum / 16.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_copy(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    return finish(textureLoad(tex_a, p, 0));
}

// 2x2 box downsample in linear light (SSAA).
@fragment
fn fs_downsample(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y)) * 2;
    var rgb = vec3<f32>(0.0);
    var a = 0.0;
    for (var j = 0; j < 2; j = j + 1) {
        for (var i = 0; i < 2; i = i + 1) {
            let t = textureLoad(tex_a, p + vec2<i32>(i, j), 0);
            rgb = rgb + srgb_decode3(t.rgb);
            a = a + t.a;
        }
    }
    return finish(vec4<f32>(srgb_encode3(rgb * 0.25), a * 0.25));
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

// FXAA (Lottes' compact variant) on the sRGB-encoded LDR image.
@fragment
fn fs_fxaa(in: FsOut) -> @location(0) vec4<f32> {
    let t = post.texel.xy;
    let uv = in.pos.xy * t;
    let m = textureSampleLevel(tex_a, samp, uv, 0.0);
    let nw = textureSampleLevel(tex_a, samp, uv + vec2<f32>(-1.0, -1.0) * t, 0.0).rgb;
    let ne = textureSampleLevel(tex_a, samp, uv + vec2<f32>(1.0, -1.0) * t, 0.0).rgb;
    let sw = textureSampleLevel(tex_a, samp, uv + vec2<f32>(-1.0, 1.0) * t, 0.0).rgb;
    let se = textureSampleLevel(tex_a, samp, uv + vec2<f32>(1.0, 1.0) * t, 0.0).rgb;
    let l_nw = luma(nw);
    let l_ne = luma(ne);
    let l_sw = luma(sw);
    let l_se = luma(se);
    let l_m = luma(m.rgb);
    let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    if (l_max - l_min < max(0.0312, l_max * 0.125) && abs(m.a - 1.0) < 0.001) {
        return finish(m);
    }
    var dir = vec2<f32>(-((l_nw + l_ne) - (l_sw + l_se)), (l_nw + l_sw) - (l_ne + l_se));
    let reduce = max((l_nw + l_ne + l_sw + l_se) * 0.25 * 0.125, 1.0 / 128.0);
    let rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rcp, vec2<f32>(-8.0), vec2<f32>(8.0)) * t;
    let a1 = textureSampleLevel(tex_a, samp, uv + dir * (1.0 / 3.0 - 0.5), 0.0);
    let a2 = textureSampleLevel(tex_a, samp, uv + dir * (2.0 / 3.0 - 0.5), 0.0);
    let b1 = textureSampleLevel(tex_a, samp, uv + dir * -0.5, 0.0);
    let b2 = textureSampleLevel(tex_a, samp, uv + dir * 0.5, 0.0);
    let rgb_a = 0.5 * (a1 + a2);
    let rgb_b = rgb_a * 0.5 + 0.25 * (b1 + b2);
    let l_b = luma(rgb_b.rgb);
    if (l_b < l_min || l_b > l_max) { return finish(rgb_a); }
    return finish(rgb_b);
}

// Hexagonal bokeh blur (F3D `--blur-background`, matching vtkF3DHexagonalBokehBlurPass).
// post.texel = (1/w, 1/h, coc, step) with step = 2 / max(coc, 8).
fn bokeh_line(tex: texture_2d<f32>, uv_in: vec2<f32>, dir: vec2<f32>) -> vec3<f32> {
    let inv_dims = post.texel.xy;
    let coc = post.texel.z;
    let step = max(post.texel.w, 0.005);
    let uv = uv_in + 0.5 * inv_dims * dir;
    var color = vec3<f32>(0.0);
    var acc = 0.0;
    var i = 0.0;
    loop {
        if (i >= 1.0) { break; }
        let offset = i * coc * dir * inv_dims;
        color = color + textureSampleLevel(tex, samp, uv + offset, 0.0).rgb;
        acc = acc + 1.0;
        i = i + step;
    }
    return color / max(acc, 1.0);
}

struct BokehDirOut {
    @location(0) vert: vec4<f32>,
    @location(1) diag: vec4<f32>,
};

@fragment
fn fs_bokeh_dir(in: FsOut) -> BokehDirOut {
    let c1 = bokeh_line(tex_a, in.uv, vec2<f32>(0.0, 1.0));
    let c2 = bokeh_line(tex_a, in.uv, vec2<f32>(0.8660254, -0.5));
    var o: BokehDirOut;
    o.vert = vec4<f32>(c1, 1.0);
    o.diag = vec4<f32>(c1 + c2, 1.0);
    return o;
}

@fragment
fn fs_bokeh_rhomboid(in: FsOut) -> @location(0) vec4<f32> {
    let c1 = bokeh_line(tex_a, in.uv, vec2<f32>(0.8660254, -0.5));
    let c2 = bokeh_line(tex_b, in.uv, vec2<f32>(-0.8660254, -0.5));
    return vec4<f32>((c1 + c2) / 3.0, 1.0);
}

// Temporal anti-aliasing resolve: blends current sRGB frame (tex_a) with accumulated history (tex_b) in linear light.
// post.texel.x = weight of the current frame (1.0 on frame 0 / camera move, 1/(n+1) while converging, 0.0 once settled).
@fragment
fn fs_taa(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let curr = textureLoad(tex_a, p, 0);
    let w = clamp(post.texel.x, 0.0, 1.0);
    if (w >= 0.9999) {
        return curr;
    }
    let prev = textureLoad(tex_b, p, 0);
    if (w <= 0.0001) {
        return prev;
    }
    let rgb = mix(srgb_decode3(prev.rgb), srgb_decode3(curr.rgb), w);
    let a = mix(prev.a, curr.a, w);
    return vec4<f32>(srgb_encode3(rgb), a);
}
