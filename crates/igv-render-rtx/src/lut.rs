//! Directional albedo table of the GGX / height-correlated Smith specular lobe, used for multiple-scattering energy
//! compensation in the path tracer.
//!
//! `lut[j][i] = (A, B, 0, 0)` for `NoV = i / (N - 1)` and perceptual roughness `j / (N - 1)`, such that the
//! single-scattering albedo of the lobe with Schlick Fresnel is `F0 * A + B` (so `A + B` is the albedo for `F0 = 1`).
//! Computed once on the CPU by integrating the visible-normal-sampled estimator on a stratified grid.

pub const LUT_SIZE: u32 = 32;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn lambda(cos: f64, a2: f64) -> f64 {
    let c2 = (cos * cos).max(1e-12);
    0.5 * ((1.0 + a2 * (1.0 - c2) / c2).sqrt() - 1.0)
}

/// Visible-normal sample (Heitz 2018), isotropic.
fn sample_vndf(ve: V3, alpha: f64, u1: f64, u2: f64) -> V3 {
    let vh = normalize([alpha * ve[0], alpha * ve[1], ve[2]]);
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 0.0 { [-vh[1] / lensq.sqrt(), vh[0] / lensq.sqrt(), 0.0] } else { [1.0, 0.0, 0.0] };
    let t2 = cross(vh, t1);
    let r = u1.sqrt();
    let phi = 2.0 * std::f64::consts::PI * u2;
    let a = r * phi.cos();
    let mut b = r * phi.sin();
    let s = 0.5 * (1.0 + vh[2]);
    b = (1.0 - s) * (1.0 - a * a).max(0.0).sqrt() + s * b;
    let c = (1.0 - a * a - b * b).max(0.0).sqrt();
    let nh = [a * t1[0] + b * t2[0] + c * vh[0], a * t1[1] + b * t2[1] + c * vh[1], a * t1[2] + b * t2[2] + c * vh[2]];
    normalize([alpha * nh[0], alpha * nh[1], nh[2].max(0.0)])
}

/// Row-major RGBA32F table of `LUT_SIZE * LUT_SIZE` texels (x = NoV, y = roughness).
pub fn build_dfg_lut() -> Vec<f32> {
    let n = LUT_SIZE as usize;
    let strata = 32usize;
    let mut out = vec![0.0f32; n * n * 4];
    for j in 0..n {
        let rough = j as f64 / (n - 1) as f64;
        let alpha = (rough * rough).max(1e-3);
        let a2 = alpha * alpha;
        for i in 0..n {
            let mu = (i as f64 / (n - 1) as f64).max(1e-3);
            let v = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
            let g1v = 1.0 / (1.0 + lambda(mu, a2));
            let (mut e0, mut e1) = (0.0f64, 0.0f64);
            for a in 0..strata {
                for b in 0..strata {
                    let (u1, u2) = ((a as f64 + 0.5) / strata as f64, (b as f64 + 0.5) / strata as f64);
                    let h = sample_vndf(v, alpha, u1, u2);
                    let voh = dot(v, h);
                    let l = [-v[0] + 2.0 * voh * h[0], -v[1] + 2.0 * voh * h[1], -v[2] + 2.0 * voh * h[2]];
                    if l[2] <= 0.0 {
                        continue;
                    }
                    let g2 = 1.0 / (1.0 + lambda(mu, a2) + lambda(l[2], a2));
                    let w = g2 / g1v;
                    e0 += w;
                    e1 += w * (1.0 - voh.clamp(0.0, 1.0)).powi(5);
                }
            }
            let inv = 1.0 / (strata * strata) as f64;
            let o = (j * n + i) * 4;
            out[o] = ((e0 - e1) * inv) as f32;
            out[o + 1] = (e1 * inv) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn albedo_is_plausible() {
        let lut = build_dfg_lut();
        let n = LUT_SIZE as usize;
        let at = |i: usize, j: usize| lut[(j * n + i) * 4] + lut[(j * n + i) * 4 + 1];
        // Smooth surfaces reflect (almost) everything; rough ones lose energy (single scattering only).
        assert!(at(n - 1, 0) > 0.97 && at(n - 1, 0) <= 1.01);
        for i in [2, n / 2, n - 1] {
            for j in 0..n {
                let v = at(i, j);
                assert!(v > 0.0 && v <= 1.01, "albedo {v} at {i},{j}");
            }
            assert!(at(i, n - 1) < at(i, 0) + 1e-3);
        }
        assert!(at(n - 1, n - 1) > 0.3 && at(n - 1, n - 1) < 0.95);
    }
}
