// Run between two slices of splats, which are drawn nearest first, to skip what the next slice would draw behind pixels
// that are already opaque: `fs_mask` puts the nearest depth there, so the depth test drops them before shading, and
// `fs_tiles` marks the 8 x 8 tiles that are opaque throughout, for the vertex shader to drop whole splats by.

@group(0) @binding(0) var layer: texture_2d<f32>;


@vertex
fn vs_mask(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 1.0, 1.0);
}

@fragment
fn fs_mask(@builtin(position) pos: vec4<f32>) {
    if (textureLoad(layer, vec2<i32>(pos.xy), 0).a < OPAQUE) { discard; }
}

@fragment
fn fs_tiles(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let last = vec2<i32>(textureDimensions(layer)) - 1;
    let base = vec2<i32>(pos.xy) * 8;
    for (var i = 0; i < 64; i++) {
        let at = min(base + vec2<i32>(i & 7, i >> 3u), last);
        if (textureLoad(layer, at, 0).a < OPAQUE) { return vec4<f32>(0.0); }
    }
    return vec4<f32>(1.0);
}

// Lays a finished slice under the nearer ones.
@fragment
fn fs_gather(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let s = textureLoad(layer, vec2<i32>(pos.xy), 0);
    if (s.a <= 0.0) { discard; }
    return s;
}
