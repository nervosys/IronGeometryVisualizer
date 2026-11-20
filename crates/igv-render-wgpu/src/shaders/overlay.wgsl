// Overlays drawn after tone mapping, straight into the sRGB-encoded LDR target: axes triad and scalar bar.

@group(1) @binding(0) var cmap_lut: texture_2d<f32>;
@group(1) @binding(1) var cmap_samp: sampler;

struct OOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) kind: u32,
};

fn quad_corner(k: u32) -> vec2<f32> {
    var cs = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    return cs[k];
}

fn axis_color(axis: u32) -> vec3<f32> {
    if (axis == 0u) { return vec3<f32>(0.9, 0.25, 0.25); }
    if (axis == 1u) { return vec3<f32>(0.3, 0.8, 0.3); }
    return vec3<f32>(0.3, 0.45, 0.95);
}

fn axis_dir_screen(axis: u32) -> vec2<f32> {
    var a = vec3<f32>(0.0, 0.0, 1.0);
    if (axis == 0u) { a = vec3<f32>(1.0, 0.0, 0.0); }
    if (axis == 1u) { a = vec3<f32>(0.0, 1.0, 0.0); }
    return (frame.view_rot * vec4<f32>(a, 0.0)).xy;
}

// Axes triad inside a square viewport: draw(0..84).
// Vertices 0..36: per axis a shaft and a tip square (12 each). Vertices 36..84: 8 letter strokes (6 each).
@vertex
fn vs_axes(@builtin(vertex_index) vid: u32) -> OOut {
    var o: OOut;
    o.uv = vec2<f32>(0.0);
    o.kind = 0u;
    if (vid < 36u) {
        let axis = vid / 12u;
        let part = (vid % 12u) / 6u;
        let c = quad_corner(vid % 6u);
        let dv = axis_dir_screen(axis);
        let p1 = dv * 0.6;
        var dn = vec2<f32>(1.0, 0.0);
        if (length(dv) > 1e-4) { dn = normalize(dv); }
        let perp = vec2<f32>(-dn.y, dn.x);
        var pos = vec2<f32>(0.0);
        if (part == 0u) {
            pos = p1 * (c.x * 0.5 + 0.5) + perp * c.y * 0.04;
        } else {
            pos = p1 + c * 0.085;
        }
        o.clip = vec4<f32>(pos, 0.0, 1.0);
        o.color = vec4<f32>(axis_color(axis), 1.0);
        return o;
    }
    // Letter strokes: X (2), Y (3), Z (3), in letter space [-1, 1]^2.
    var strokes = array<vec4<f32>, 8>(
        vec4<f32>(-1.0, -1.0, 1.0, 1.0), vec4<f32>(-1.0, 1.0, 1.0, -1.0),
        vec4<f32>(-1.0, 1.0, 0.0, 0.0), vec4<f32>(1.0, 1.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, -1.0),
        vec4<f32>(-1.0, 1.0, 1.0, 1.0), vec4<f32>(1.0, 1.0, -1.0, -1.0), vec4<f32>(-1.0, -1.0, 1.0, -1.0));
    let k = vid - 36u;
    let si = k / 6u;
    var axis = 2u;
    if (si < 2u) { axis = 0u; } else if (si < 5u) { axis = 1u; }
    let dv = axis_dir_screen(axis);
    var dn = vec2<f32>(1.0, 0.0);
    if (length(dv) > 1e-4) { dn = normalize(dv); }
    let centre = dv * 0.6 + dn * 0.24;
    let st = strokes[si];
    let size = 0.075;
    let a = centre + st.xy * size;
    let b = centre + st.zw * size;
    var d = b - a;
    d = d / max(length(d), 1e-6);
    let perp = vec2<f32>(-d.y, d.x) * 0.014;
    let c = quad_corner(k % 6u);
    let along = mix(a, b, c.x * 0.5 + 0.5);
    o.clip = vec4<f32>(along + perp * c.y, 0.0, 1.0);
    o.color = vec4<f32>(axis_color(axis), 1.0);
    return o;
}

@fragment
fn fs_flat(in: OOut) -> @location(0) vec4<f32> {
    return in.color;
}

// Scalar bar: pixel rectangle frame.misc4 = (x, y, w, h). Parts: border, gradient, 5 ticks.
@vertex
fn vs_bar(@builtin(vertex_index) vid: u32) -> OOut {
    let part = vid / 6u;
    let c = quad_corner(vid % 6u);
    let r = frame.misc4;
    let s = frame.misc0.w;
    var centre = vec2<f32>(r.x + r.z * 0.5, r.y + r.w * 0.5);
    var half = vec2<f32>(r.z * 0.5, r.w * 0.5);
    var col = vec4<f32>(0.0);
    var kind = 1u;
    if (part == 0u) {
        half = half + vec2<f32>(2.0 * s);
        col = vec4<f32>(0.05, 0.05, 0.05, 1.0);
    } else if (part == 1u) {
        kind = 2u;
    } else {
        let i = f32(part - 2u);
        let tick_len = 6.0 * s;
        centre = vec2<f32>(r.x + r.z + 2.0 * s + tick_len * 0.5, r.y + r.w * (i / 4.0));
        half = vec2<f32>(tick_len * 0.5, 1.0 * s);
        col = vec4<f32>(0.92, 0.92, 0.92, 1.0);
    }
    let px = centre + c * half;
    var o: OOut;
    o.clip = vec4<f32>(px.x * frame.viewport.z * 2.0 - 1.0, 1.0 - px.y * frame.viewport.w * 2.0, 0.0, 1.0);
    o.color = col;
    o.uv = vec2<f32>(c.x * 0.5 + 0.5, c.y * 0.5 + 0.5);
    o.kind = kind;
    return o;
}

@fragment
fn fs_bar(in: OOut) -> @location(0) vec4<f32> {
    if (in.kind == 2u) {
        let t = clamp(1.0 - in.uv.y, 0.0, 1.0);
        let c = textureSampleLevel(cmap_lut, cmap_samp, lut_uv(t), 0.0).rgb;
        return vec4<f32>(srgb_encode(c), 1.0);
    }
    return in.color;
}
