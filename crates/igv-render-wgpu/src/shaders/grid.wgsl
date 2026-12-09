// Ground grid: a large fading quad on the plane perpendicular to the up axis.

struct Grid {
    center_view: vec4<f32>,
    u_view: vec4<f32>,
    v_view: vec4<f32>,
    dims: vec4<f32>,    // half_size, minor spacing, fade_radius, subdivisions per major square
    phase: vec4<f32>,
    color: vec4<f32>,
    axis_u_color: vec4<f32>,
    axis_v_color: vec4<f32>,
    origin_uv: vec4<f32>,
};

@group(1) @binding(0) var<uniform> grid: Grid;

struct GOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local: vec2<f32>,
};

@vertex
fn vs_grid(@builtin(vertex_index) vid: u32) -> GOut {
    var cs = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    let c = cs[vid] * grid.dims.x;
    let p = grid.center_view.xyz + grid.u_view.xyz * c.x + grid.v_view.xyz * c.y;
    var o: GOut;
    o.clip = frame.proj * vec4<f32>(p, 1.0);
    o.local = c;
    return o;
}

fn grid_line(g: vec2<f32>) -> f32 {
    let w = max(fwidth(g), vec2<f32>(1e-6));
    let a = abs(fract(g - 0.5) - 0.5) / w;
    return 1.0 - min(min(a.x, a.y), 1.0);
}

@fragment
fn fs_grid(in: GOut) -> @location(0) vec4<f32> {
    let g1 = in.local / grid.dims.y + grid.phase.xy;
    let g10 = in.local / (grid.dims.y * grid.dims.w) + grid.phase.zw;
    let w1 = fwidth(g1);
    let dense = smoothstep(0.25, 0.5, max(w1.x, w1.y));
    let minor = grid_line(g1) * (1.0 - dense);
    let major = grid_line(g10);
    let r = length(in.local);
    let fade = 1.0 - smoothstep(0.3 * grid.dims.z, grid.dims.z, r);
    var rgb = grid.color.rgb;
    var alpha = max(minor * 0.30, major * 0.65) * fade * grid.color.a;
    // Highlight world origin axes with --x-color / --y-color / --z-color when explicitly configured.
    if (grid.axis_u_color.w > 0.0 || grid.axis_v_color.w > 0.0) {
        let w_uv = in.local + grid.origin_uv.xy;
        let fw = max(fwidth(w_uv), vec2<f32>(1e-6));
        let on_u = clamp(1.0 - abs(w_uv.y) / (fw.y * 1.25), 0.0, 1.0) * grid.axis_u_color.w;
        let on_v = clamp(1.0 - abs(w_uv.x) / (fw.x * 1.25), 0.0, 1.0) * grid.axis_v_color.w;
        let axis_w = max(on_u, on_v);
        if (axis_w > 0.0) {
            let ax_col = select(grid.axis_u_color.rgb, grid.axis_v_color.rgb, on_v > on_u);
            rgb = mix(rgb, ax_col, axis_w);
            alpha = max(alpha, axis_w * 0.85 * fade);
        }
    }
    return vec4<f32>(rgb * alpha, alpha);
}
