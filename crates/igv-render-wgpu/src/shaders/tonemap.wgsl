// HDR resolve: tone mapping, exposure, background composite and sRGB encoding into the LDR target.

@group(1) @binding(0) var hdr: texture_2d<f32>;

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
fn fs_tonemap(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let h = textureLoad(hdr, p, 0);
    let cov = clamp(h.a, 0.0, 1.0);
    var rgb = vec3<f32>(0.0);
    if (cov > 1e-4) {
        rgb = tonemap(h.rgb / cov * frame.misc0.z, frame.misc2.z);
    }
    let col = rgb * cov + frame.bg.rgb * (1.0 - cov);
    let a = cov + frame.bg.a * (1.0 - cov);
    // Straight alpha: with a transparent background the colour above is premultiplied by coverage.
    return vec4<f32>(srgb_encode(col / max(a, 1e-4)), a);
}

// Fused HDR resolve directly into the final display target when no AA / overlay / final-shader pass follows.
@fragment
fn fs_tonemap_direct(in: FsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let h = textureLoad(hdr, p, 0);
    let cov = clamp(h.a, 0.0, 1.0);
    var rgb = vec3<f32>(0.0);
    if (cov > 1e-4) {
        rgb = tonemap(h.rgb / cov * frame.misc0.z, frame.misc2.z);
    }
    let col = rgb * cov + frame.bg.rgb * (1.0 - cov);
    let a = cov + frame.bg.a * (1.0 - cov);
    let lin = clamp(col / max(a, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = select(srgb_encode(lin), lin, has_flag(FLAG_TARGET_SRGB));
    let out_a = select(a, 1.0, has_flag(FLAG_OPAQUE_ALPHA));
    return vec4<f32>(out_rgb, out_a);
}
