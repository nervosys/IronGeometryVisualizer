// Screen-space thick lines. One quad per segment; endpoints are fetched from a position storage buffer.
// Animated flow (draw.misc.x bit 2): a per-vertex flow parameter cuts the line into dashes that move towards
// increasing parameter values with the frame's flow phase; each dash fades from its head to its tail.

@group(1) @binding(0) var<storage, read> scalars: array<f32>;
@group(1) @binding(1) var<storage, read> positions: array<f32>;
@group(2) @binding(0) var cmap_lut: texture_2d<f32>;
@group(2) @binding(1) var cmap_samp: sampler;
@group(3) @binding(0) var<storage, read> flow_param: array<f32>;

const DRAW_FLOW: u32 = 4u;

struct LOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) value: vec3<f32>,
    @location(1) @interpolate(flat) has_value: u32,
    @location(2) flow: f32,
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
    var va = vec3<f32>(0.0);
    var vb = vec3<f32>(0.0);
    if ((draw.misc.x & 2u) != 0u && has_flag(FLAG_SCALAR)) {
        let sa = scalars[seg.x];
        let sb = scalars[seg.y];
        if (sa >= -3.0e38 && sb >= -3.0e38) {
            o.has_value = 1u;
            if (has_flag(FLAG_SCALAR_DIRECT)) {
                va = direct_rgb(sa);
                vb = direct_rgb(sb);
            } else {
                va.x = sa;
                vb.x = sb;
            }
        }
    }
    var fa = 0.0;
    var fb = 0.0;
    if ((draw.misc.x & DRAW_FLOW) != 0u) {
        fa = flow_param[seg.x];
        fb = flow_param[seg.y];
    }
    // Clip endpoint values along with positions. Packed direct colours have already been decoded.
    if (a.w < eps) {
        let t = (eps - a.w) / (b.w - a.w);
        a = mix(a, b, t);
        va = mix(va, vb, t);
        fa = mix(fa, fb, t);
    }
    if (b.w < eps) {
        let t = (eps - b.w) / (a.w - b.w);
        b = mix(b, a, t);
        vb = mix(vb, va, t);
        fb = mix(fb, fa, t);
    }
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
    o.value = select(va, vb, e == 1u);
    o.flow = select(fa, fb, e == 1u);
    return o;
}

// Brightness of a flow dash at this fragment (head 1, tail 0.3), or discard in the gap between dashes.
fn flow_shade(f: f32) -> f32 {
    if ((draw.misc.x & DRAW_FLOW) == 0u) {
        return 1.0;
    }
    let lit = frame.flow.y;
    let ph = fract(f / max(draw.params.w, 1e-30) - frame.flow.x);
    if (ph >= lit) {
        discard;
    }
    return mix(0.3, 1.0, ph / lit);
}

@fragment
fn fs_line(in: LOut) -> @location(0) vec4<f32> {
    let k = flow_shade(in.flow);
    if (in.has_value == 0u) {
        return vec4<f32>(draw.color.rgb * k, 1.0);
    }
    if (has_flag(FLAG_SCALAR_DIRECT)) {
        return vec4<f32>(in.value * k, 1.0);
    }
    let rgb = textureSampleLevel(cmap_lut, cmap_samp, lut_uv(scalar_t(in.value.x)), 0.0).rgb;
    return vec4<f32>(rgb * k, 1.0);
}
