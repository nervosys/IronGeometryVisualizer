// Bounding-box grid (`--axes-grid`): thin lines drawn as screen-space quads, one instance per segment.

struct AxesGrid {
    color: vec4<f32>,
    segs: array<vec4<f32>, 192>, // pairs of view-space endpoints
};

@group(1) @binding(0) var<uniform> axg: AxesGrid;

struct AOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_axgrid(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> AOut {
    var a = axg.segs[iid * 2u].xyz;
    var b = axg.segs[iid * 2u + 1u].xyz;
    // Clip against the near plane (view space looks down -z).
    let zn = -frame.misc0.x * 1.01;
    var o: AOut;
    o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    if (a.z > zn && b.z > zn) { return o; }
    if (a.z > zn) { a = mix(a, b, (zn - a.z) / (b.z - a.z)); }
    if (b.z > zn) { b = mix(b, a, (zn - b.z) / (a.z - b.z)); }
    let ca = frame.proj * vec4<f32>(a, 1.0);
    let cb = frame.proj * vec4<f32>(b, 1.0);
    let vp = frame.viewport.xy;
    let sa = ca.xy / ca.w * 0.5 * vp;
    let sb = cb.xy / cb.w * 0.5 * vp;
    var d = sb - sa;
    if (length(d) < 1e-4) { return o; }
    d = normalize(d);
    let n = vec2<f32>(-d.y, d.x);
    let half_w = 0.75 * frame.misc0.w;
    let corner = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    let c = corner[vid];
    let cc = select(ca, cb, c.x > 0.5);
    let off = n * c.y * half_w * 2.0 / vp;
    o.clip = vec4<f32>(cc.xy + off * cc.w, cc.z, cc.w);
    return o;
}

@fragment
fn fs_axgrid(in: AOut) -> @location(0) vec4<f32> {
    let a = axg.color.a;
    return vec4<f32>(axg.color.rgb * a, a);
}
