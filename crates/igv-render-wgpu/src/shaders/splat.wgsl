// 3D Gaussian splats: screen-space EWA projection, SH colour, instanced quads sized to 3 sigma.
//
// Back to front within a slice of the order buffer, two indexed triangles per splat, BATCH splats per instance.
// Per-splat data lives in a storage buffer of `stride` vec4s:
//   [0] position.xyz, opacity     [1] scale.xyz, -     [2] rotation (w, x, y, z)     [3] colour.rgb (SH0), -
//   [4..] higher-order SH coefficients as a flat array of half floats, RGB triple per coefficient.
// It is declared as integers because a pair of halves need not survive being loaded as a float.
// The per-draw uniform carries: mv (view * model * translate(origin), composed in f64), color.xyz = camera position in
// splat-local space, color.w = SH degree, params.x = stride (vec4s per splat), params.yzw = camera forward in splat-local
// space (orthographic SH direction).

@group(1) @binding(0) var<storage, read> sp: array<vec4<u32>>;
/// 1 where all 8 x 8 pixels are opaque already (splat_mask.wgsl).
@group(2) @binding(0) var tiles: texture_2d<f32>;
/// The splats of this draw, nearest first; they are drawn from the end.
@group(2) @binding(1) var<storage, read> order: array<u32>;
/// The draw's arguments, then how many entries of `order` are visible splats.
@group(2) @binding(2) var<storage, read> slice_args: array<u32, 6>;
/// Splats per instance: hardware fills its vertex batches better than with one each.
const BATCH: u32 = 128u;

// Whether every tile within `r` pixels of `at` is opaque. Only asked of splats that touch few tiles.
fn hidden(at: vec2<f32>, r: f32) -> bool {
    if (r > 12.0) { return false; }
    let size = frame.viewport.xy;
    let lo = vec2<i32>(clamp(at - r, vec2<f32>(0.0), size - 1.0)) >> vec2<u32>(3u);
    let hi = vec2<i32>(clamp(at + r, vec2<f32>(0.0), size - 1.0)) >> vec2<u32>(3u);
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            if (textureLoad(tiles, vec2<i32>(x, y), 0).r < 0.5) { return false; }
        }
    }
    return true;
}

struct SOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
//#far    /// 1 / distance from the camera's plane.
//#far    @location(3) @interpolate(flat) nearness: f32,
//#burn    /// How much only the edge is drawn, and how much the splat adds light instead of covering.
//#burn    @location(2) @interpolate(flat) burnt: vec2<f32>,
};

const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = -1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = -1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
const SH_C3_0: f32 = -0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = -0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = -0.4570457994644658;
const SH_C3_5: f32 = 1.445305721320277;
const SH_C3_6: f32 = -0.5900435899266435;

const LOWPASS: f32 = 0.3;
const MAX_RADIUS_PX: f32 = 2048.0;
const MIN_ALPHA: f32 = 1.0 / 255.0;

fn sp_f(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(sp[i]);
}

fn sh_float(base: u32, f: u32) -> f32 {
    return unpack2x16float(sp[base + (f >> 3u)][(f >> 1u) & 3u])[f & 1u];
}

fn sh_coeff(base: u32, i: u32) -> vec3<f32> {
    return vec3<f32>(sh_float(base, i * 3u), sh_float(base, i * 3u + 1u), sh_float(base, i * 3u + 2u));
}

fn eval_sh(base: u32, degree: u32, dc: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    var c = dc;
    if (degree >= 1u) {
        let x = d.x; let y = d.y; let z = d.z;
        c = c - SH_C1 * y * sh_coeff(base, 0u) + SH_C1 * z * sh_coeff(base, 1u) - SH_C1 * x * sh_coeff(base, 2u);
        if (degree >= 2u) {
            let xx = x * x; let yy = y * y; let zz = z * z;
            let xy = x * y; let yz = y * z; let xz = x * z;
            c = c + SH_C2_0 * xy * sh_coeff(base, 3u)
                  + SH_C2_1 * yz * sh_coeff(base, 4u)
                  + SH_C2_2 * (2.0 * zz - xx - yy) * sh_coeff(base, 5u)
                  + SH_C2_3 * xz * sh_coeff(base, 6u)
                  + SH_C2_4 * (xx - yy) * sh_coeff(base, 7u);
            if (degree >= 3u) {
                c = c + SH_C3_0 * y * (3.0 * xx - yy) * sh_coeff(base, 8u)
                      + SH_C3_1 * xy * z * sh_coeff(base, 9u)
                      + SH_C3_2 * y * (4.0 * zz - xx - yy) * sh_coeff(base, 10u)
                      + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_coeff(base, 11u)
                      + SH_C3_4 * x * (4.0 * zz - xx - yy) * sh_coeff(base, 12u)
                      + SH_C3_5 * z * (xx - yy) * sh_coeff(base, 13u)
                      + SH_C3_6 * x * (xx - 3.0 * yy) * sh_coeff(base, 14u);
            }
        }
    }
    return max(c, vec3<f32>(0.0));
}

fn quat_to_mat(q: vec4<f32>) -> mat3x3<f32> {
    let r = q.x; let x = q.y; let y = q.z; let z = q.w;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y)),
        vec3<f32>(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x)),
        vec3<f32>(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)));
}

fn degenerate() -> SOut {
    var o: SOut;
    o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.uv = vec2<f32>(0.0);
    o.color = vec4<f32>(0.0);
    return o;
}

@vertex
fn vs_splat(@builtin(vertex_index) vertex: u32, @builtin(instance_index) batch: u32) -> SOut {
    let nth = batch * BATCH + (vertex >> 2u);
    let count = min(slice_args[5], arrayLength(&order));
    if (nth >= count) { return degenerate(); }
    let index = order[count - 1u - nth];
    if (index == 0xFFFFFFFFu) { return degenerate(); }
    let vid = vertex & 3u;
    let stride = u32(draw.params.x);
    let b = index * stride;
    let p0 = sp_f(b);
    let pos = p0.xyz;
    var opacity = p0.w * frame.override_color.w;
    if (opacity < MIN_ALPHA) { return degenerate(); }

    var t = (draw.mv * vec4<f32>(pos, 1.0)).xyz;
//#burn    let burnt = burn_splat(index, t);
//#burn    t += burnt.offset;
//#burn    opacity = mix(opacity, 0.9 * burnt.keep, burnt.ember);
//#burn    if (opacity < MIN_ALPHA) { return degenerate(); }
    let ortho = has_flag(FLAG_ORTHO);
    let d = -t.z;
    if (!ortho && d < 1e-4) { return degenerate(); }

    let clip0 = frame.proj * vec4<f32>(t, 1.0);
    if (clip0.w <= 1e-6 || clip0.z < 0.0 || clip0.z > clip0.w) { return degenerate(); }

    let size = sp_f(b + 1u);
    let scale = size.xyz;
    if (!ortho) {
        // At most this far from the centre in pixels: 3 sqrt(trace) of the projected covariance, for the splat's
        // largest axis under the model's largest stretch (bounded by the row sums of its Gram matrix).
        let k = vec2<f32>(frame.proj[0][0], frame.proj[1][1]);
        let s = clamp(t.xy / d, -1.3 / k, 1.3 / k);
        let f = k * 0.5 * frame.viewport.xy / d;
        let jacobian2 = f.x * f.x * (1.0 + s.x * s.x) + f.y * f.y * (1.0 + s.y * s.y);
        let w = mat3x3<f32>(draw.mv[0].xyz, draw.mv[1].xyz, draw.mv[2].xyz);
        let gram = transpose(w) * w;
        let one = vec3<f32>(1.0);
        let stretch2 = max(dot(abs(gram[0]), one), max(dot(abs(gram[1]), one), dot(abs(gram[2]), one)));
        let at = (clip0.xy / clip0.w * vec2<f32>(0.5, -0.5) + 0.5) * frame.viewport.xy;
        if (hidden(at, 3.0 * sqrt(jacobian2 * size.w * size.w * stretch2 + 2.0 * LOWPASS) + 0.5)) { return degenerate(); }
    }

    // 3D covariance in splat-local space, then in view space.
    let rot = quat_to_mat(normalize(sp_f(b + 2u)));
    let m = mat3x3<f32>(rot[0] * scale.x, rot[1] * scale.y, rot[2] * scale.z);
    let sigma = m * transpose(m);
    let w3 = mat3x3<f32>(draw.mv[0].xyz, draw.mv[1].xyz, draw.mv[2].xyz);
    var sigma_v = w3 * sigma * transpose(w3);
//#burn    let left = 1.0 - burnt.ember;
//#burn    let dot2 = burnt.ember * burnt.dot_radius * burnt.dot_radius;
//#burn    sigma_v = sigma_v * (left * left) + mat3x3<f32>(vec3<f32>(dot2, 0.0, 0.0), vec3<f32>(0.0, dot2, 0.0), vec3<f32>(0.0, 0.0, dot2));

    // Jacobian of the projection to pixels (rows j0, j1; y up like NDC).
    let fx = frame.proj[0][0] * 0.5 * frame.viewport.x;
    let fy = frame.proj[1][1] * 0.5 * frame.viewport.y;
    var j0 = vec3<f32>(fx, 0.0, 0.0);
    var j1 = vec3<f32>(0.0, fy, 0.0);
    if (!ortho) {
        // Clamp to 1.3x the frustum so splats far outside it do not explode (same guard as the reference 3DGS).
        let limx = 1.3 / frame.proj[0][0];
        let limy = 1.3 / frame.proj[1][1];
        let tx = clamp(t.x / d, -limx, limx) * d;
        let ty = clamp(t.y / d, -limy, limy) * d;
        j0 = vec3<f32>(fx / d, 0.0, fx * tx / (d * d));
        j1 = vec3<f32>(0.0, fy / d, fy * ty / (d * d));
    }
    let s0 = sigma_v * j0;
    let s1 = sigma_v * j1;
    let a = dot(j0, s0) + LOWPASS;
    let bb = dot(j0, s1);
    let c = dot(j1, s1) + LOWPASS;

    // Eigen decomposition of the 2D covariance.
    let mid = 0.5 * (a + c);
    let disc = sqrt(max(mid * mid - (a * c - bb * bb), 0.0));
    let l1 = mid + disc;
    let l2 = max(mid - disc, LOWPASS * 0.5);
    var v1 = vec2<f32>(1.0, 0.0);
    if (abs(bb) > 1e-7) {
        v1 = normalize(vec2<f32>(bb, l1 - a));
    } else if (c > a) {
        v1 = vec2<f32>(0.0, 1.0);
    }
    let v2 = vec2<f32>(-v1.y, v1.x);
    let r1 = min(3.0 * sqrt(l1), MAX_RADIUS_PX);
    let r2 = min(3.0 * sqrt(l2), MAX_RADIUS_PX);

    let corner = vec2<f32>(f32(vid & 1u) * 2.0 - 1.0, f32(vid >> 1u) * 2.0 - 1.0);
    let off_px = corner.x * r1 * v1 + corner.y * r2 * v2;
    let px_to_ndc = 2.0 * vec2<f32>(frame.viewport.z, frame.viewport.w);

    // Cull quads that cannot touch the screen.
    let ndc = clip0.xy / clip0.w;
    let ext_ndc = (abs(v1 * r1) + abs(v2 * r2)) * px_to_ndc;
    if (abs(ndc.x) - ext_ndc.x > 1.0 || abs(ndc.y) - ext_ndc.y > 1.0) { return degenerate(); }

    // Colour: SH evaluated at the splat centre for the direction from the camera.
    var dir: vec3<f32>;
    if (ortho) {
        dir = draw.params.yzw;
    } else {
        dir = pos - draw.color.xyz;
    }
    dir = normalize(dir);
    let dc = sp_f(b + 3u).xyz;
    let degree = u32(draw.color.w + 0.5);
    // Left in sRGB: splats are trained with their display values blended directly, so the layer they draw into holds
    // those (splat_composite.wgsl takes it to the linear frame).
    var rgb = clamp(eval_sh(b + 4u, degree, dc, dir), vec3<f32>(0.0), vec3<f32>(1.0));
//#burn    // Small splats flare; only larger ones have an edge to show.
//#burn    let edge = burnt.outline * smoothstep(0.7, 2.0, sqrt(l2));
//#burn    rgb = mix(rgb * (1.0 - 0.75 * burnt.ember), burnt.glow.rgb, burnt.glow.a);

    var o: SOut;
    o.clip = vec4<f32>(clip0.xy + off_px * px_to_ndc * clip0.w, clip0.z, clip0.w);
    o.uv = corner * 3.0;
    o.color = vec4<f32>(rgb, opacity);
//#far    o.nearness = 1.0 / max(d, 1e-4);
//#burn    o.color.a *= mix(1.0, 0.12, burnt.outline * (1.0 - burnt.ember) * (1.0 - edge));
//#burn    o.burnt = vec2<f32>(edge, 0.35 * burnt.glow.a);
    return o;
}

fn shade(in: SOut) -> vec4<f32> {
    let d2 = dot(in.uv, in.uv);
//#burn    let r = sqrt(d2);
//#burn    let ring = 1.0 - smoothstep(0.5, 1.5, abs(r - 1.7) / max(fwidth(r), 1e-6));
    if (d2 > 9.0) { discard; }
    var alpha = min(in.color.a * exp(-0.5 * d2), 0.99);
//#burn    alpha = mix(alpha, 0.55 * ring * in.color.a, in.burnt.x);
    if (alpha < MIN_ALPHA) { discard; }
//#burn    if (true) { return vec4<f32>(in.color.rgb * alpha, alpha * (1.0 - in.burnt.y)); }
    return vec4<f32>(in.color.rgb * alpha, alpha);
}

@fragment
fn fs_splat(in: SOut) -> @location(0) vec4<f32> {
    return shade(in);
}

//#farstruct Seen { @location(0) color: vec4<f32>, @location(1) far: vec4<f32> };
//#far
//#far// The same, and how far away the splat is, blended like the colour (lens.wgsl).
//#far@fragment
//#farfn fs_splat_far(in: SOut) -> Seen {
//#far    let c = shade(in);
//#far    return Seen(c, vec4<f32>(in.nearness * c.a, 0.0, 0.0, c.a));
//#far}
