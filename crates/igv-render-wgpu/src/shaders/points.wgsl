// Point sprites. One quad (triangle strip) per point, expanded in the vertex shader.
// draw.params.x selects the sprite type: 0 = legacy flat disc `point_size` pixels wide; otherwise an F3D sprite
// (1 sphere, 2 gaussian, 3 circle, 4 stddev, 5 bound, 6 cross) of world radius draw.params.y, billboarded in view
// space. F3D sprite shapes follow vtkF3DRenderer::ConfigurePointSprites and vtkF3DPointSplatUtilsSDF.glsl.

@group(1) @binding(0) var<storage, read> scalars: array<f32>;
@group(1) @binding(1) var<storage, read> cloud: array<vec4<u32>>; // position (f32 bits), colour (unorm8x4)
@group(2) @binding(0) var cmap_lut: texture_2d<f32>;
@group(2) @binding(1) var cmap_samp: sampler;

struct POut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) view_pos: vec3<f32>,
    @location(3) @interpolate(flat) radius: f32,
};

// Quad half-size in units of the sprite radius (F3D SetBoundScale).
fn bound_scale(kind: u32) -> f32 {
    switch kind {
        case 2u: { return 3.0; }
        case 4u, 5u: { return 3.1; }
        default: { return 1.1; }
    }
}

fn quad_corner(vid: u32) -> vec2<f32> {
    return vec2<f32>(f32(vid & 1u) * 2.0 - 1.0, f32(vid >> 1u) * 2.0 - 1.0);
}

fn point_vertex(pos: vec3<f32>, color: vec4<f32>, corner: vec2<f32>, iid: u32) -> POut {
    let vp = draw.mv * vec4<f32>(pos, 1.0);
    var clip = frame.proj * vp;
    let kind = u32(draw.params.x);
    var quad = corner;
    var radius = 0.0;
    if (kind == 0u) {
        let size = frame.override_mr.z * frame.misc0.w;
        clip.x = clip.x + corner.x * size * frame.viewport.z * clip.w;
        clip.y = clip.y + corner.y * size * frame.viewport.w * clip.w;
    } else {
        radius = draw.params.y;
        quad = corner * bound_scale(kind);
        clip = frame.proj * vec4<f32>(vp.xy + quad * radius, vp.z, 1.0);
    }
    var c = draw.color * color;
    if ((draw.misc.x & 2u) != 0u && has_flag(FLAG_SCALAR)) {
        let s = scalars[iid];
        if (s < -3.0e38) {
            c = vec4<f32>(0.5, 0.5, 0.5, 1.0);
        } else if (has_flag(FLAG_SCALAR_DIRECT)) {
            c = vec4<f32>(direct_rgb(s), 1.0);
        } else {
            c = vec4<f32>(textureSampleLevel(cmap_lut, cmap_samp, lut_uv(scalar_t(s)), 0.0).rgb, 1.0);
        }
    }
    var o: POut;
    o.clip = clip;
    o.corner = quad;
    o.color = c;
    o.view_pos = vp.xyz;
    o.radius = radius;
    return o;
}

@vertex
fn vs_compact(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32,
              @location(0) pos: vec3<f32>, @location(1) color: vec4<f32>) -> POut {
    return point_vertex(pos, vec4<f32>(srgb_decode(color.rgb), color.a), quad_corner(vid), iid);
}

@vertex
fn vs_mesh(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32,
           @location(0) pos: vec3<f32>, @location(4) color: vec4<f32>) -> POut {
    return point_vertex(pos, color, quad_corner(vid), iid);
}

// Plain discs of a point set: one triangle around each disc, in a single draw without instances. Graphics cards run
// millions of four-vertex instances several times slower than the same points as one triangle list.
@vertex
fn vs_cloud(@builtin(vertex_index) vid: u32) -> POut {
    let i = vid / 3u;
    var corners = array<vec2<f32>, 3>(vec2<f32>(0.0, 2.0), vec2<f32>(-1.7320509, -1.0), vec2<f32>(1.7320509, -1.0));
    let p = cloud[i];
    let color = unpack4x8unorm(p.w);
    return point_vertex(bitcast<vec3<f32>>(p.xyz), vec4<f32>(srgb_decode(color.rgb), color.a), corners[vid % 3u], i);
}

// Depth of every CLOUD_SAMPLE-th disc, drawn before the discs themselves so that the graphics card can skip the hidden
// ones. The triangle lies one pixel inside the disc, so it never covers a pixel that the disc leaves open.
const CLOUD_SAMPLE: u32 = 8u; // CLOUD_SAMPLE in render.rs

@vertex
fn vs_cloud_depth(@builtin(vertex_index) vid: u32) -> @builtin(position) @invariant vec4<f32> {
    var corners = array<vec2<f32>, 3>(vec2<f32>(0.0, 1.0), vec2<f32>(-0.8660254, -0.5), vec2<f32>(0.8660254, -0.5));
    let p = cloud[vid / 3u * CLOUD_SAMPLE];
    let inside = max(1.0 - 2.0 / (frame.override_mr.z * frame.misc0.w), 0.0);
    return point_vertex(bitcast<vec3<f32>>(p.xyz), vec4<f32>(1.0), corners[vid % 3u] * inside, 0u).clip;
}

@fragment
fn fs_cloud_depth() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }

fn smooth_edge(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn sd_round_box(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - half_size + vec2<f32>(radius);
    return length(max(q, vec2<f32>(0.0))) - radius + min(max(q.x, q.y), 0.0);
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

// SDF helpers; `w` is fwidth of the signed distance (object units), `*_px` take pixel distances.
fn fill_sd(sd: f32, w: f32) -> f32 { return 1.0 - smooth_edge(0.0, max(w, 1e-6), sd); }
fn stroke_sd(sd: f32, thickness: f32, w: f32) -> f32 {
    let hs = 0.5 * thickness * w;
    return 1.0 - smooth_edge(hs - w, hs + w, abs(sd));
}
fn stroke_px(sd: f32, thickness: f32) -> f32 {
    let hs = 0.5 * thickness;
    return 1.0 - smooth_edge(hs - 1.0, hs + 1.0, abs(sd));
}
fn fill_px(sd: f32) -> f32 { return 1.0 - smooth_edge(0.0, 1.0, sd); }
fn round_merge(s1: f32, s2: f32, radius: f32) -> f32 {
    let i = min(vec2<f32>(s1 - radius, s2 - radius), vec2<f32>(0.0));
    return -length(i) + max(min(s1, s2), radius);
}

// Coverage of the sprite shape at quad offset `off` (units of the sprite radius), and the colour scale.
// Must run in uniform control flow (uses fwidth).
fn sprite_shape(kind: u32, off: vec2<f32>) -> vec2<f32> {
    let r = length(off);
    let w = max(fwidth(r), 1e-6);
    let g = max(fwidth(off), vec2<f32>(1e-6));
    let p = off / g;
    switch kind {
        case 1u: { // sphere: F3D scales diffuse by -dist = 1 - r
            return vec2<f32>(fill_sd(r - 1.0, w), clamp(1.0 - r, 0.0, 1.0));
        }
        case 2u: { // gaussian, sigma = radius
            return vec2<f32>(select(exp(-0.5 * r * r), 0.0, r > 3.0), 1.0);
        }
        case 3u: { // circle outline, 2 px
            return vec2<f32>(stroke_sd(r - 1.0, 2.0, w), 1.0);
        }
        case 4u: { // stddev: disc plus 2 and 3 sigma rings
            var o = fill_sd(r - 1.0, w);
            o = o + stroke_sd(r - 2.0, 2.0, w);
            o = o + stroke_sd(r - 3.0, 1.0, w);
            return vec2<f32>(clamp(o, 0.0, 1.0), 1.0);
        }
        case 5u: { // bound: rounded box at 3 sigma, 2 px outline
            return vec2<f32>(stroke_px(sd_round_box(p, vec2<f32>(3.0) / g, 4.0), 2.0), 1.0);
        }
        case 6u: { // cross: two bars one radius long (half arm), 2 px thick
            let d1 = sd_segment(p, vec2<f32>(0.0, -1.0) / g, vec2<f32>(0.0, 1.0) / g) - 2.0;
            let d2 = sd_segment(p, vec2<f32>(-1.0, 0.0) / g, vec2<f32>(1.0, 0.0) / g) - 2.0;
            return vec2<f32>(fill_px(round_merge(d1, d2, 2.0)), 1.0);
        }
        default: { return vec2<f32>(1.0, 1.0); }
    }
}

@fragment
fn fs_point(in: POut) -> @location(0) vec4<f32> {
    let kind = u32(draw.params.x);
    if (kind == 0u) { // the disc in its quad or triangle
        if (dot(in.corner, in.corner) > 1.0) { discard; }
        return vec4<f32>(in.color.rgb, 1.0);
    }
    let s = sprite_shape(kind, in.corner);
    if (s.x < 0.5) { discard; }
    return vec4<f32>(in.color.rgb * s.y, 1.0);
}

struct SphereOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_point_sphere(in: POut) -> SphereOut {
    let s = sprite_shape(1u, in.corner);
    if (s.x < 0.5) { discard; }
    // Spherical impostor: push the fragment towards the camera by the sphere height at this offset.
    let d2 = min(dot(in.corner, in.corner), 1.0);
    let p = in.view_pos + vec3<f32>(0.0, 0.0, sqrt(1.0 - d2) * in.radius);
    let c = frame.proj * vec4<f32>(p, 1.0);
    var o: SphereOut;
    o.color = vec4<f32>(in.color.rgb * s.y, 1.0);
    o.depth = c.z / c.w;
    return o;
}

@fragment
fn fs_point_gauss(in: POut) -> @location(0) vec4<f32> {
    let s = sprite_shape(2u, in.corner);
    if (s.x <= 0.002) { discard; }
    return vec4<f32>(in.color.rgb * s.x, s.x);
}
