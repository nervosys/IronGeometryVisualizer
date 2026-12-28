//! 3D Gaussian splat detection and decoding.
//!
//! The converter's PLY reader has no notion of splats: a face-less PLY becomes a point cloud, and every property it
//! does not know (`f_dc_*`, `opacity`, `scale_*`, `rot_*`, `f_rest_*`) is carried through as a named scalar
//! attribute. A cloud whose attributes contain the 3DGS property set is decoded here into [`SplatData`]:
//!
//! * `scale = exp(scale_i)`, `opacity = sigmoid(opacity)`, `rotation = normalize(rot_0..3)` as (w, x, y, z);
//! * `colour = 0.5 + C0 * f_dc_i` (SH degree 0, C0 = 0.28209479);
//! * `f_rest_*` is stored channel-major (all R coefficients, then G, then B) and is reordered here into one RGB
//!   triple per coefficient, which is what the renderer evaluates.

use igc_geom::{AttributeData, Domain, PointCloud};
use igv_scene::SplatData;
use rayon::prelude::*;

const C0: f32 = 0.282_094_79;
const PAR_THRESHOLD: usize = 100_000;

fn scalar<'a>(c: &'a PointCloud<f64>, name: &str) -> Option<&'a [f64]> {
    let a = c.attributes.get(name)?;
    if !matches!(a.domain, Domain::Vertex | Domain::Corner) || a.len() != c.positions.len() {
        return None;
    }
    match &a.data {
        AttributeData::Scalar(v) => Some(v.as_slice()),
        _ => None,
    }
}

/// True when the cloud carries the 3DGS property set (positions are always present).
pub(crate) fn is_gaussian_splat_cloud(c: &PointCloud<f64>) -> bool {
    ["f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        .iter()
        .all(|n| scalar(c, n).is_some())
        && ["opacity", "opacity_linear"].iter().any(|n| scalar(c, n).is_some())
}

/// Merged splats can have an opacity `a` above 1: they are opaque up to where `a` times the Gaussian falls below 1. The
/// integral of that is `1 + ln a` times that of a Gaussian of opacity 1, so one with scales that much larger covers
/// the same.
pub(crate) fn flat_topped(a: f32, scale: [f32; 3]) -> (f32, [f32; 3]) {
    if a > 1.0 && a.is_finite() { (1.0, scale.map(|s| s * (1.0 + a.ln()).sqrt())) } else { (a.clamp(0.0, 1.0), scale) }
}

/// SH degree and per-channel coefficient count from the number of `f_rest_*` columns.
fn rest_layout(n_rest: usize) -> (u32, usize, usize) {
    // (degree, coefficients per channel used, coefficients per channel present)
    let per_channel = n_rest / 3;
    let degree = match per_channel {
        0..=2 => 0,
        3..=7 => 1,
        8..=14 => 2,
        _ => 3,
    };
    let used = ((degree + 1) * (degree + 1) - 1) as usize;
    (degree, used, per_channel)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Decode a 3DGS cloud. `notes` receives anything worth showing in the scene provenance.
pub(crate) fn convert_splats(c: &PointCloud<f64>, notes: &mut Vec<String>) -> Option<SplatData> {
    let n = c.positions.len();
    if n == 0 {
        return None;
    }
    let get = |name: &str| scalar(c, name).expect("checked by is_gaussian_splat_cloud");
    let (dc0, dc1, dc2) = (get("f_dc_0"), get("f_dc_1"), get("f_dc_2"));
    let linear = scalar(c, "opacity_linear");
    let opacity = linear.unwrap_or_else(|| get("opacity"));
    let (s0, s1, s2) = (get("scale_0"), get("scale_1"), get("scale_2"));
    let (r0, r1, r2, r3) = (get("rot_0"), get("rot_1"), get("rot_2"), get("rot_3"));

    // f_rest_0.. are contiguous in a real file; stop at the first gap.
    let mut rest: Vec<&[f64]> = Vec::new();
    while let Some(col) = scalar(c, &format!("f_rest_{}", rest.len())) {
        rest.push(col);
    }
    let (sh_degree, used, per_channel) = rest_layout(rest.len());
    if !rest.is_empty() && rest.len() != 3 * used {
        notes.push(format!(
            "splats '{}': {} f_rest columns do not form a complete SH degree; using degree {sh_degree}",
            c.name,
            rest.len()
        ));
    }

    // Origin: bounding-box centre of the finite centres.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &c.positions {
        for i in 0..3 {
            if p.c[i].is_finite() {
                lo[i] = lo[i].min(p.c[i]);
                hi[i] = hi[i].max(p.c[i]);
            }
        }
    }
    let mut origin = [0.0f64; 3];
    for i in 0..3 {
        if lo[i] <= hi[i] {
            origin[i] = 0.5 * (lo[i] + hi[i]);
        }
    }

    struct One {
        pos: [f32; 3],
        scale: [f32; 3],
        rot: [f32; 4],
        opacity: f32,
        color: [f32; 3],
    }
    let one = |i: usize| -> One {
        let p = &c.positions[i];
        let pos = [(p.c[0] - origin[0]) as f32, (p.c[1] - origin[1]) as f32, (p.c[2] - origin[2]) as f32];
        let mut scale = [s0[i].exp() as f32, s1[i].exp() as f32, s2[i].exp() as f32];
        let mut op = opacity[i] as f32;
        if linear.is_some() {
            (op, scale) = flat_topped(op, scale);
        } else {
            op = sigmoid(op);
        }
        let mut q = [r0[i] as f32, r1[i] as f32, r2[i] as f32, r3[i] as f32];
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if len.is_finite() && len > 1e-12 {
            q = q.map(|v| v / len);
        } else {
            q = [1.0, 0.0, 0.0, 0.0];
        }
        let color = [0.5 + C0 * dc0[i] as f32, 0.5 + C0 * dc1[i] as f32, 0.5 + C0 * dc2[i] as f32];
        // Non-finite input would poison sorting and bounds: make such a splat invisible and harmless.
        let bad = !(pos.iter().chain(&scale).chain(&color).all(|v| v.is_finite()) && op.is_finite());
        if bad {
            return One { pos: [0.0; 3], scale: [0.0; 3], rot: [1.0, 0.0, 0.0, 0.0], opacity: 0.0, color: [0.0; 3] };
        }
        for s in &mut scale {
            *s = s.min(1.0e12);
        }
        op = op.clamp(0.0, 1.0);
        One { pos, scale, rot: q, opacity: op, color }
    };
    let ones: Vec<One> =
        if n >= PAR_THRESHOLD { (0..n).into_par_iter().map(one).collect() } else { (0..n).map(one).collect() };

    let mut out = SplatData {
        name: c.name.clone(),
        origin,
        positions: Vec::with_capacity(n),
        scales: Vec::with_capacity(n),
        rotations: Vec::with_capacity(n),
        opacities: Vec::with_capacity(n),
        colors: Vec::with_capacity(n),
        sh_degree,
        sh_rest: Vec::new(),
    };
    for o in &ones {
        out.positions.push(o.pos);
        out.scales.push(o.scale);
        out.rotations.push(o.rot);
        out.opacities.push(o.opacity);
        out.colors.push(o.color);
    }
    drop(ones);
    if used > 0 && rest.len() >= 3 * per_channel {
        // Channel-major (R coefficients, then G, then B) to per-coefficient RGB triples.
        let fill = |i: usize, dst: &mut [f32]| {
            for j in 0..used {
                for ch in 0..3 {
                    let v = rest[ch * per_channel + j][i] as f32;
                    dst[j * 3 + ch] = if v.is_finite() { v } else { 0.0 };
                }
            }
        };
        let mut sh = vec![0.0f32; n * used * 3];
        if n >= PAR_THRESHOLD {
            sh.par_chunks_mut(used * 3).enumerate().for_each(|(i, d)| fill(i, d));
        } else {
            sh.chunks_mut(used * 3).enumerate().for_each(|(i, d)| fill(i, d));
        }
        out.sh_rest = sh;
    } else {
        out.sh_degree = 0;
    }
    notes.push(format!("{n} 3D gaussian splats decoded (SH degree {})", out.sh_degree));
    Some(out)
}
