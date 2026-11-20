// Screen-space thick lines. One quad per segment; endpoints are fetched from a position storage buffer.

@group(1) @binding(0) var<storage, read> scalars: array<f32>;
@group(1) @binding(1) var<storage, read> positions: array<f32>;

struct LOut {
    @builtin(position) clip: vec4<f32>,
};

fn fetch(i: u32) -> vec3<f32> {
    return vec3<f32>(positions[3u * i], positions[3u * i + 1u], positions[3u * i + 2u]);
}

@vertex
fn vs_line(@builtin(vertex_index) vid: u32, @location(0) seg: vec2<u32>) -> LOut {
    var ends = array<u32, 6>(0u, 0u, 1u, 1u, 0u, 1u);
    var sides = array<f32, 6>(-1.0, 1.0, -1.0, -1.0, 1.0, 1.0);
    let k = vid % 6u;
    var a = frame.proj * (draw.mv * vec4<f32>(fetch(seg.x), 1.0));
    var b = frame.proj * (draw.mv * vec4<f32>(fetch(seg.y), 1.0));
    var o: LOut;
    let eps = 1e-4;
    if (a.w < eps && b.w < eps) {
        o.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return o;
    }
    if (a.w < eps) { a = mix(a, b, (eps - a.w) / (b.w - a.w)); }
    if (b.w < eps) { b = mix(b, a, (eps - b.w) / (a.w - b.w)); }
    let na = a.xy / a.w;
    let nb = b.xy / b.w;
    var d = (nb - na) * frame.viewport.xy * 0.5;
    let len = length(d);
    if (len < 1e-6) { d = vec2<f32>(1.0, 0.0); } else { d = d / len; }
    let nrm = vec2<f32>(-d.y, d.x);
    let width = draw.params.x;
    let e = ends[k];
    let side = sides[k];
    var c = a;
    var cap = -1.0;
    if (e == 1u) { c = b; cap = 1.0; }
    let ndc = c.xy / c.w + (nrm * side * width + d * cap * width * 0.5) * frame.viewport.zw;
    let z = (c.z / c.w) * (1.0 + draw.params.y) + draw.params.z;
    o.clip = vec4<f32>(ndc * c.w, z * c.w, c.w);
    return o;
}

@fragment
fn fs_line() -> @location(0) vec4<f32> {
    return vec4<f32>(draw.color.rgb, 1.0);
}
