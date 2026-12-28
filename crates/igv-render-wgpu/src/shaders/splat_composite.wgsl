// Lays the layer of the splats or a radiance field (premultiplied, sRGB values) over the linear HDR frame. The mix happens in sRGB, like the
// blending between splats, so a splat covers a mesh the way it covers another splat.

@group(1) @binding(0) var layer: texture_2d<f32>;
@group(1) @binding(1) var scene: texture_2d<f32>;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// The layer at a pixel of the frame. A layer that is smaller than the frame is blended up.
fn layer_at(at: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(layer));
    let ratio = round(f32(textureDimensions(scene).x) / f32(size.x));
    if (ratio <= 1.0) { return textureLoad(layer, at, 0); }
    let p = (vec2<f32>(at) + 0.5) / ratio - 0.5;
    let f = fract(p);
    let a = vec2<i32>(floor(p));
    let lo = clamp(a, vec2<i32>(0), size - 1);
    let hi = clamp(a + 1, vec2<i32>(0), size - 1);
    let top = mix(textureLoad(layer, lo, 0), textureLoad(layer, vec2<i32>(hi.x, lo.y), 0), f.x);
    let low = mix(textureLoad(layer, vec2<i32>(lo.x, hi.y), 0), textureLoad(layer, hi, 0), f.x);
    return mix(top, low, f.y);
}

@fragment
fn fs_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(pos.xy);
    var s = layer_at(at);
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
