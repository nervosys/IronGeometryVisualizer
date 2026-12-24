//! Gaussian splats for the path tracer: a hybrid composite.
//!
//! Splats are not ray traced. After the trace and tone mapping, every visible splat is projected with the same EWA math
//! as the wgpu backend (`igv-render-wgpu/src/shaders/splat.wgsl`: 3D covariance -> view space -> 2D covariance via the
//! projection Jacobian, +0.3 px low-pass, 3 sigma extent, SH colour up to degree 3 evaluated at the splat centre),
//! sorted back to front by view depth (ties to the lower index, so the output is deterministic) and alpha blended onto
//! the RGBA8 frame on the CPU, in parallel over bands of rows. Each splat is depth-tested at its centre against the
//! mean primary-hit depth the tone-map pass writes next to the pixels, so meshes occlude splats exactly like in the
//! wgpu rasteriser. Splat colour gets the frame's exposure and tone curve and is blended in sRGB values, which is
//! how the scans are trained.
//! Splats do not take part in secondary rays (no lighting, shadows, reflections or occlusion of other geometry).

use glam::{DMat3, DMat4, DVec3};
use igv_scene::{Geometry, RenderOptions, Scene, SplatData, ToneMapping};
use rayon::prelude::*;

/// Splats below this opacity never contribute a visible pixel (8-bit output).
const MIN_ALPHA: f32 = 1.0 / 255.0;
const LOWPASS: f64 = 0.3;
const BAND_ROWS: usize = 32;

/// Camera description shared with the path tracer (world space, f64).
pub(crate) struct Cam {
    pub eye: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub fwd: DVec3,
    /// Tangent of half the vertical field of view (perspective) or half the view height (orthographic).
    pub tan_or_h: f64,
    pub ortho: bool,
    pub w: u32,
    pub h: u32,
}

pub(crate) struct Report {
    /// Splats that reached the blend stage.
    pub drawn: u64,
    /// Some set stored fewer SH coefficients than its declared degree, so degree 0 was used.
    pub sh_reduced: bool,
}

struct Proj {
    depth: f32,
    cx: f32,
    cy: f32,
    /// Inverse 2D covariance (xx, xy, yy), i.e. (c, -b, a) / det.
    conic: [f32; 3],
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
    /// sRGB colour (exposure and tone curve applied).
    rgb: [f32; 3],
    opacity: f32,
}

fn srgb_decode(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn srgb_encode(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// ACES fitted (Hill); mirrors `aces_fitted` in igv-render-wgpu `common.wgsl` and `acesFitted` in `tonemap.comp`.
pub(crate) fn aces_fitted(c: [f32; 3]) -> [f32; 3] {
    const M_IN: [[f32; 3]; 3] = [[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]];
    const M_OUT: [[f32; 3]; 3] =
        [[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]];
    let mul = |m: &[[f32; 3]; 3], v: [f32; 3]| m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    let v = mul(&M_IN, c.map(|x| x / 0.6));
    let r = v.map(|v| (v * (v + 0.024_578_6) - 0.000_090_537) / (v * (0.983_729 * v + 0.432_951) + 0.238_081));
    mul(&M_OUT, r).map(|x| x.clamp(0.0, 1.0))
}

pub(crate) fn khronos_neutral(mut c: [f32; 3]) -> [f32; 3] {
    const START: f32 = 0.8 - 0.04;
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    c = c.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < START {
        return c;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    c = c.map(|v| v * new_peak / peak);
    let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
    c.map(|v| v + (new_peak - v) * g)
}

const SH_C1: f32 = 0.488_602_5;
const SH_C2: [f32; 5] = [1.092_548_5, -1.092_548_5, 0.315_391_57, -1.092_548_5, 0.546_274_2];
const SH_C3: [f32; 7] =
    [-0.590_043_6, 2.890_611_4, -0.457_045_8, 0.373_176_33, -0.457_045_8, 1.445_305_7, -0.590_043_6];

/// SH colour for direction `d` (unit, camera to splat); `rest` holds `(degree+1)^2 - 1` RGB triples.
fn eval_sh(degree: u32, dc: [f32; 3], rest: &[f32], d: [f32; 3]) -> [f32; 3] {
    let k = |i: usize| [rest[i * 3], rest[i * 3 + 1], rest[i * 3 + 2]];
    let mut c = dc;
    let mut add = |w: f32, v: [f32; 3]| {
        for i in 0..3 {
            c[i] += w * v[i];
        }
    };
    let [x, y, z] = d;
    if degree >= 1 {
        add(-SH_C1 * y, k(0));
        add(SH_C1 * z, k(1));
        add(-SH_C1 * x, k(2));
        if degree >= 2 {
            let (xx, yy, zz, xy, yz, xz) = (x * x, y * y, z * z, x * y, y * z, x * z);
            add(SH_C2[0] * xy, k(3));
            add(SH_C2[1] * yz, k(4));
            add(SH_C2[2] * (2.0 * zz - xx - yy), k(5));
            add(SH_C2[3] * xz, k(6));
            add(SH_C2[4] * (xx - yy), k(7));
            if degree >= 3 {
                add(SH_C3[0] * y * (3.0 * xx - yy), k(8));
                add(SH_C3[1] * xy * z, k(9));
                add(SH_C3[2] * y * (4.0 * zz - xx - yy), k(10));
                add(SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy), k(11));
                add(SH_C3[4] * x * (4.0 * zz - xx - yy), k(12));
                add(SH_C3[5] * z * (xx - yy), k(13));
                add(SH_C3[6] * x * (xx - 3.0 * yy), k(14));
            }
        }
    }
    c.map(|v| v.max(0.0))
}

fn quat_to_mat(q: [f32; 4]) -> DMat3 {
    let n = q.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
    let n = if n > 0.0 { n } else { 1.0 };
    let (r, x, y, z) = (f64::from(q[0]) / n, f64::from(q[1]) / n, f64::from(q[2]) / n, f64::from(q[3]) / n);
    DMat3::from_cols(
        DVec3::new(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y)),
        DVec3::new(2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x)),
        DVec3::new(2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y)),
    )
}

/// Project one splat set (placed by `m`, which already includes the set origin) and append the survivors.
fn project_set(sd: &SplatData, m: &DMat4, cam: &Cam, opts: &RenderOptions, out: &mut Vec<Proj>, rep: &mut Report) {
    let n =
        sd.positions.len().min(sd.scales.len()).min(sd.rotations.len()).min(sd.opacities.len()).min(sd.colors.len());
    if n == 0 || !m.is_finite() || m.determinant().abs() < 1e-300 {
        return;
    }
    let mut degree = sd.sh_degree.min(3);
    let mut coeffs = ((degree + 1) * (degree + 1) - 1) as usize;
    if degree > 0 && sd.sh_rest.len() < n * coeffs * 3 {
        degree = 0;
        coeffs = 0;
        rep.sh_reduced = true;
    }
    let inv = m.inverse();
    let cam_local = inv.transform_point3(cam.eye);
    let fwd_local = inv.transform_vector3(cam.fwd).normalize_or_zero();
    let a3 = DMat3::from_mat4(*m);
    let view = DMat3::from_cols(cam.right, cam.up, cam.fwd).transpose();
    let w3 = view * a3;
    let (wf, hf) = (f64::from(cam.w), f64::from(cam.h));
    let aspect = wf / hf;
    // Pixels per unit at depth 1 (perspective) or per world unit (orthographic).
    let f = if cam.ortho { hf / (2.0 * cam.tan_or_h) } else { 0.5 * hf / cam.tan_or_h };
    let opacity_scale = opts.opacity.filter(|o| *o < 0.9999).unwrap_or(1.0).clamp(0.0, 1.0);
    let exposure = f32::exp2(opts.exposure);
    let tone = opts.tone_mapping;
    let (limx, limy) = (1.3 * cam.tan_or_h * aspect, 1.3 * cam.tan_or_h);

    let chunk: Vec<Option<Proj>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let opacity = sd.opacities[i] * opacity_scale;
            if opacity.is_nan() || opacity < MIN_ALPHA {
                return None;
            }
            let p = sd.positions[i];
            let pl = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
            let rel = m.transform_point3(pl) - cam.eye;
            let t = DVec3::new(rel.dot(cam.right), rel.dot(cam.up), rel.dot(cam.fwd));
            let d = t.z;
            if !cam.ortho && d < 1e-4 {
                return None;
            }
            let s = sd.scales[i];
            let rm = quat_to_mat(sd.rotations[i]);
            let mm =
                DMat3::from_cols(rm.x_axis * f64::from(s[0]), rm.y_axis * f64::from(s[1]), rm.z_axis * f64::from(s[2]));
            let sigma_v = w3 * (mm * mm.transpose()) * w3.transpose();
            let (j0, j1, cx, cy) = if cam.ortho {
                (DVec3::new(f, 0.0, 0.0), DVec3::new(0.0, -f, 0.0), 0.5 * wf + f * t.x, 0.5 * hf - f * t.y)
            } else {
                let tx = (t.x / d).clamp(-limx, limx) * d;
                let ty = (t.y / d).clamp(-limy, limy) * d;
                (
                    DVec3::new(f / d, 0.0, -f * tx / (d * d)),
                    DVec3::new(0.0, -f / d, f * ty / (d * d)),
                    0.5 * wf + f * t.x / d,
                    0.5 * hf - f * t.y / d,
                )
            };
            let (s0, s1) = (sigma_v * j0, sigma_v * j1);
            let a = j0.dot(s0) + LOWPASS;
            let b = j0.dot(s1);
            let c = j1.dot(s1) + LOWPASS;
            let det = a * c - b * b;
            if det.is_nan() || det <= 0.0 || !det.is_finite() {
                return None;
            }
            let (rx, ry) = (3.0 * a.sqrt(), 3.0 * c.sqrt());
            let (x0, x1) = ((cx - rx).floor().max(0.0), (cx + rx).ceil().min(wf));
            let (y0, y1) = ((cy - ry).floor().max(0.0), (cy + ry).ceil().min(hf));
            if x0 >= x1 || y0 >= y1 {
                return None;
            }
            let dir = if cam.ortho { fwd_local } else { (pl - cam_local).normalize_or_zero() };
            let rest: &[f32] = if coeffs > 0 { &sd.sh_rest[i * coeffs * 3..(i + 1) * coeffs * 3] } else { &[] };
            let rgb = eval_sh(degree, sd.colors[i], rest, [dir.x as f32, dir.y as f32, dir.z as f32]);
            let lin = rgb.map(|v| srgb_decode(v.clamp(0.0, 1.0)) * exposure);
            let rgb = match tone {
                ToneMapping::None => lin.map(|v| v.clamp(0.0, 1.0)),
                ToneMapping::Aces => aces_fitted(lin),
                ToneMapping::Khronos => khronos_neutral(lin).map(|v| v.clamp(0.0, 1.0)),
            };
            // Splats are trained with their display values blended directly, so blend in sRGB.
            let rgb = rgb.map(srgb_encode);
            Some(Proj {
                depth: d as f32,
                cx: cx as f32,
                cy: cy as f32,
                conic: [(c / det) as f32, (-b / det) as f32, (a / det) as f32],
                x0: x0 as i32,
                x1: x1 as i32,
                y0: y0 as i32,
                y1: y1 as i32,
                rgb,
                opacity,
            })
        })
        .collect();
    out.extend(chunk.into_iter().flatten());
}

/// Composite every visible splat instance of `scene` onto `rgba8` (`w * h` RGBA pixels, sRGB, straight alpha).
/// `depth` holds the mean primary-hit distance per pixel (0 where nothing was hit).
pub(crate) fn composite(scene: &Scene, cam: &Cam, opts: &RenderOptions, depth: &[f32], rgba8: &mut [u8]) -> Report {
    let mut rep = Report { drawn: 0, sh_reduced: false };
    let mut projs: Vec<Proj> = Vec::new();
    for inst in scene.instances.iter().filter(|i| i.visible) {
        let Geometry::Splats(si) = inst.geometry else { continue };
        let Some(sd) = scene.splats.get(si) else { continue };
        let m = inst.matrix() * DMat4::from_translation(DVec3::from(sd.origin));
        project_set(sd, &m, cam, opts, &mut projs, &mut rep);
    }
    rep.drawn = projs.len() as u64;
    if projs.is_empty() {
        return rep;
    }
    // Back to front; ties go to the lower projection index (deterministic).
    let mut order: Vec<u32> = (0..projs.len() as u32).collect();
    order.par_sort_unstable_by(|&a, &b| projs[b as usize].depth.total_cmp(&projs[a as usize].depth).then(a.cmp(&b)));

    let (w, h) = (cam.w as usize, cam.h as usize);
    // View-space z of the primary hit per pixel (infinite where nothing was hit).
    let (wf, hf) = (f64::from(cam.w), f64::from(cam.h));
    let aspect = wf / hf;
    let zbuf: Vec<f32> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let dist = depth[i];
            if dist.is_nan() || dist <= 0.0 {
                return f32::INFINITY;
            }
            if cam.ortho {
                return dist;
            }
            let nx = (2.0 * ((i % w) as f64 + 0.5) / wf - 1.0) * aspect * cam.tan_or_h;
            let ny = (1.0 - 2.0 * ((i / w) as f64 + 0.5) / hf) * cam.tan_or_h;
            (f64::from(dist) / (1.0 + nx * nx + ny * ny).sqrt()) as f32
        })
        .collect();

    // Premultiplied destination, in sRGB values.
    let mut dst: Vec<[f32; 4]> = rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            let a = f32::from(p[3]) / 255.0;
            [0, 1, 2, 3].map(|c| if c == 3 { a } else { f32::from(p[c]) / 255.0 * a })
        })
        .collect();

    dst.par_chunks_mut(w * BAND_ROWS).enumerate().for_each(|(band, rows)| {
        let by0 = (band * BAND_ROWS) as i32;
        let by1 = by0 + (rows.len() / w) as i32;
        for &oi in &order {
            let s = &projs[oi as usize];
            if s.y1 <= by0 || s.y0 >= by1 {
                continue;
            }
            for y in s.y0.max(by0)..s.y1.min(by1) {
                let dy = y as f32 + 0.5 - s.cy;
                let row = (y as usize) * w;
                for x in s.x0..s.x1 {
                    let px = row + x as usize;
                    if s.depth >= zbuf[px] {
                        continue;
                    }
                    let dx = x as f32 + 0.5 - s.cx;
                    let d2 = s.conic[0] * dx * dx + 2.0 * s.conic[1] * dx * dy + s.conic[2] * dy * dy;
                    if d2 > 9.0 {
                        continue;
                    }
                    let alpha = (s.opacity * (-0.5 * d2).exp()).min(0.99);
                    if alpha < MIN_ALPHA {
                        continue;
                    }
                    let o = &mut rows[px - (by0 as usize) * w];
                    let k = 1.0 - alpha;
                    o[0] = s.rgb[0] * alpha + o[0] * k;
                    o[1] = s.rgb[1] * alpha + o[1] * k;
                    o[2] = s.rgb[2] * alpha + o[2] * k;
                    o[3] = alpha + o[3] * k;
                }
            }
        }
    });

    rgba8.par_chunks_exact_mut(4).zip(dst.par_iter()).for_each(|(p, d)| {
        let inv = if d[3] > 0.0 { 1.0 / d[3] } else { 0.0 };
        for c in 0..3 {
            p[c] = ((d[c] * inv).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        p[3] = (d[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    });
    rep
}

#[cfg(test)]
mod tone_tests {
    use super::*;

    /// The curve constants must be the same in the RTX compute shader, the wgpu shader and the CPU splat path.
    #[test]
    fn tone_curve_constants_match_wgpu_and_shader() {
        let rtx = include_str!("shaders/tonemap.comp");
        let wgpu = include_str!("../../igv-render-wgpu/src/shaders/common.wgsl");
        for k in [
            "0.59719",
            "0.35458",
            "0.04823",
            "0.07600",
            "0.90834",
            "0.01566",
            "0.02840",
            "0.13383",
            "0.83777",
            "1.60475",
            "0.53108",
            "0.07367",
            "0.10208",
            "1.10813",
            "0.00327",
            "0.07276",
            "1.07602",
            "0.00605",
            "0.0245786",
            "0.000090537",
            "0.983729",
            "0.4329510",
            "0.238081",
            "/ 0.6",
            "0.8 - 0.04",
            "0.15",
            "6.25",
            "0.08",
        ] {
            assert!(rtx.contains(k), "tonemap.comp lacks {k}");
            assert!(wgpu.contains(k), "common.wgsl lacks {k}");
        }
        assert!(!rtx.contains("2.51"), "stale acesFilm curve");
    }

    #[test]
    fn cpu_curves_reference_values() {
        // Mid grey 0.18 through the fitted ACES (0.2131, checked against a NumPy reference) and the neutral curve.
        let a = aces_fitted([0.18; 3]);
        assert!((a[0] - 0.2131).abs() < 1e-3 && (a[0] - a[2]).abs() < 1e-3, "{a:?}");
        let k = khronos_neutral([0.18; 3]);
        assert!((k[0] - 0.14).abs() < 1e-6, "{k:?}");
        assert_eq!(aces_fitted([0.0; 3]), [0.0; 3]);
        assert!(aces_fitted([1e6; 3]).iter().all(|v| (*v - 1.0).abs() < 1e-3));
    }
}
