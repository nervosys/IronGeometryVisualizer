// Direct volume rendering: emission-absorption ray marching through a resampled scalar grid (F3D `--volume`).
//
// The grid is a 3D Rg16Float texture: r = normalised value * coverage, g = coverage (1 inside the volume, 0 at empty
// nodes), so trilinear filtering fades the opacity out at the volume's edge instead of blending in empty values.
// Each pixel marches front to back from the near plane (or the box entry) to the box exit or the opaque depth,
// whichever is nearer, and stops once nearly opaque. Colour comes from the colormap LUT over the colouring range,
// opacity from the transfer function table over the same range, corrected for the step length.

struct Volume {
    tex_from_view: mat4x4<f32>,
    dims: vec4<f32>,      // nodes x, y, z; step length (view units)
    range: vec4<f32>,     // data lo, data hi (texture normalisation), colour lo, colour hi
    params: vec4<f32>,    // opacity unit distance, max steps, unused, unused
    opacity: array<vec4<f32>, 64>,
};

@group(1) @binding(0) var<uniform> vol: Volume;
@group(1) @binding(1) var vol_tex: texture_3d<f32>;
@group(1) @binding(2) var vol_samp: sampler;
@group(1) @binding(3) var depth_tex: texture_depth_2d;
@group(1) @binding(4) var lut_tex: texture_2d<f32>;

struct FsIn {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_volume(@builtin(vertex_index) i: u32) -> FsIn {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: FsIn;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return o;
}

fn opacity_at(t: f32) -> f32 {
    let x = clamp(t, 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(x)), 255u);
    let i1 = min(i0 + 1u, 255u);
    let a = vol.opacity[i0 >> 2u][i0 & 3u];
    let b = vol.opacity[i1 >> 2u][i1 & 3u];
    return mix(a, b, x - f32(i0));
}

fn view_point(ndc: vec2<f32>, z: f32) -> vec3<f32> {
    let p = frame.inv_proj * vec4<f32>(ndc, z, 1.0);
    return p.xyz / p.w;
}

fn safe_inv(v: f32) -> f32 {
    if (abs(v) < 1e-20) { return select(-1e30, 1e30, v >= 0.0); }
    return 1.0 / v;
}

struct March {
    color: vec4<f32>,   // premultiplied
    view_z: f32,        // view-space z of the opacity-weighted mean sample (for OIT weights)
};

fn march(pos: vec4<f32>) -> March {
    var out: March;
    out.color = vec4<f32>(0.0);
    out.view_z = 0.0;
    let ndc = vec2<f32>(pos.x * frame.viewport.z * 2.0 - 1.0, 1.0 - pos.y * frame.viewport.w * 2.0);
    // Reverse-Z: ndc z = 1 is the near plane.
    let p0 = view_point(ndc, 1.0);
    let dir = normalize(view_point(ndc, 0.5) - p0);
    let o = (vol.tex_from_view * vec4<f32>(p0, 1.0)).xyz;
    let d = (vol.tex_from_view * vec4<f32>(dir, 0.0)).xyz;
    let inv = vec3<f32>(safe_inv(d.x), safe_inv(d.y), safe_inv(d.z));
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (vec3<f32>(1.0) - o) * inv;
    let tmin = min(ta, tb);
    let tmax = max(ta, tb);
    let t0 = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    var t1 = min(min(tmax.x, tmax.y), tmax.z);
    // Stop at the opaque surfaces drawn before (depth cleared to 0 = nothing).
    let dz = textureLoad(depth_tex, vec2<i32>(pos.xy), 0);
    if (dz > 0.0) {
        let ps = view_point(ndc, dz);
        t1 = min(t1, dot(ps - p0, dir));
    }
    if (t1 <= t0) { return out; }

    let step = vol.dims.w;
    // Per-pixel start offset (interleaved gradient noise): trades wood-grain banding for fine, fixed noise.
    let jitter = fract(52.9829189 * fract(0.06711056 * pos.x + 0.00583715 * pos.y));
    let n = vol.dims.xyz;
    let scale = (n - vec3<f32>(1.0)) / n;
    let offset = vec3<f32>(0.5) / n;
    let expo = step / max(vol.params.x, 1e-30);
    let lo = vol.range.x;
    let span = vol.range.y - vol.range.x;
    let clo = vol.range.z;
    let cspan = max(vol.range.w - vol.range.z, 1e-30);
    let max_steps = u32(vol.params.y);
    var t = t0 + step * jitter;
    var acc = vec4<f32>(0.0);
    var tw = 0.0;
    var i = 0u;
    loop {
        if (t > t1 || i >= max_steps || acc.a > 0.996) { break; }
        let s = textureSampleLevel(vol_tex, vol_samp, (o + d * t) * scale + offset, 0.0);
        if (s.g > 0.004) {
            let v = lo + s.r / s.g * span;
            let ct = clamp((v - clo) / cspan, 0.0, 1.0);
            let col = textureSampleLevel(lut_tex, vol_samp, lut_uv(ct), 0.0).rgb;
            // Opacity per unit distance, capped just below 1: a fully opaque transfer function value then reaches
            // 0.9999 over one unit instead of at a single sample, so thin layers at the top of the range (a value
            // that only touches the maximum on a wall) do not turn into single-sample speckles.
            let a_tf = clamp(opacity_at(ct) * min(s.g, 1.0), 0.0, 0.9999);
            let a = 1.0 - pow(1.0 - a_tf, expo);
            let w = a * (1.0 - acc.a);
            acc = acc + vec4<f32>(col * w, w);
            tw = tw + w * t;
        }
        t = t + step;
        i = i + 1u;
    }
    out.color = acc;
    let tm = select(t0, tw / max(acc.a, 1e-6), acc.a > 0.0);
    out.view_z = p0.z + dir.z * tm;
    return out;
}

@fragment
fn fs_volume(in: FsIn) -> @location(0) vec4<f32> {
    let m = march(in.pos);
    if (m.color.a < 1e-4) { discard; }
    return m.color;
}

struct OitOut {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
};

// With translucent meshes in the frame, the volume joins the weighted blended OIT as one fragment per pixel at the
// opacity-weighted mean depth of its samples (same weight function as the meshes).
@fragment
fn fs_volume_oit(in: FsIn) -> OitOut {
    let m = march(in.pos);
    if (m.color.a < 1e-4) { discard; }
    let near = frame.misc0.x;
    let far = frame.misc0.y;
    let dn = clamp((-m.view_z - near) / max(far - near, 1e-6), 0.0, 1.0);
    let w = m.color.a * clamp(3000.0 * pow(1.0 - dn, 3.0), 0.01, 3000.0);
    var o: OitOut;
    o.accum = m.color * w;
    o.reveal = m.color.a;
    return o;
}
