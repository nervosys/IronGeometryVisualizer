// Lays the splat layer (premultiplied, sRGB values) over the linear HDR frame. The mix happens in sRGB, like the
// blending between splats, so a splat covers a mesh the way it covers another splat.

@group(1) @binding(0) var layer: texture_2d<f32>;
@group(1) @binding(1) var scene: texture_2d<f32>;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(pos.xy);
    var s = textureLoad(layer, at, 0);
    if (s.a <= 0.0) { discard; }
    if (s.a >= OPAQUE) { s = vec4<f32>(s.rgb / s.a, 1.0); }
    var b = textureLoad(scene, at, 0);
    if (frame.bg.a >= 1.0 && frame.misc2.z == 0u) {
        // The resolve pass mixes a plain background in linear light, so take it in here. Not under a tone curve, which
        // the background escapes: it would change tint around the splats.
        b = vec4<f32>(b.rgb + frame.bg.rgb / frame.misc0.z * (1.0 - b.a), 1.0);
    }
    let under = srgb_encode(b.rgb / max(b.a, 1e-6)) * b.a;
    let a = s.a + (1.0 - s.a) * b.a;
    return vec4<f32>(srgb_decode((s.rgb + (1.0 - s.a) * under) / a) * a, a);
}
