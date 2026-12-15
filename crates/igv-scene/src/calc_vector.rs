//! Vector-calculus kernels for the field calculator: the per-tetrahedron gradient of a piecewise-linear point field,
//! averaging per-tetrahedron values to the points once per source cell, and the vortex measures built from a velocity
//! gradient (divergence, curl, Q criterion, lambda2).
//!
//! Gradient: inside a tetrahedron with corners `p0..p3` a linear field `f` satisfies `f_i - f_0 = (p_i - p0) . g`
//! for `i = 1..3`, so `g = E^-1 df` with `E` the matrix whose rows are the edges `p_i - p0`. The gradient is constant
//! per tetrahedron. A tetrahedron whose edge matrix is singular (volume zero to 1e-12 of its longest edge cubed, or a
//! corner index out of range) is degenerate and contributes nothing.

use glam::{DMat3, DVec3};
use std::collections::HashMap;

/// A 3x3 matrix as rows: `m[i][j]`. For a velocity gradient, `m[i][j] = d u_i / d x_j`.
pub(super) type Mat = [[f64; 3]; 3];

/// The inverse edge matrix of every tetrahedron (`None` when degenerate).
pub(super) fn inverse_edges(positions: &[[f32; 3]], conn: &[u32]) -> Vec<Option<DMat3>> {
    conn.as_chunks::<4>()
        .0
        .iter()
        .map(|t| {
            let p = |k: usize| positions.get(t[k] as usize).map(|q| DVec3::from(q.map(f64::from)));
            let (p0, p1, p2, p3) = (p(0)?, p(1)?, p(2)?, p(3)?);
            let (e1, e2, e3) = (p1 - p0, p2 - p0, p3 - p0);
            let e = DMat3::from_cols(e1, e2, e3).transpose();
            let det = e.determinant();
            let l = e1.length().max(e2.length()).max(e3.length());
            if !(det.is_finite() && det.abs() > 1e-12 * l * l * l) {
                return None;
            }
            let inv = e.inverse();
            inv.is_finite().then_some(inv)
        })
        .collect()
}

/// Gradient per tetrahedron of a `comps`-component point field (`vals` holds `comps` values per point). Returns
/// `3 * comps` values per tetrahedron (the gradient of component 0, then of component 1, ...) and whether each
/// tetrahedron is valid; a degenerate tetrahedron's values are NaN.
pub(super) fn tet_gradients(conn: &[u32], inv: &[Option<DMat3>], comps: usize, vals: &[f64]) -> (Vec<f64>, Vec<bool>) {
    let mut out = Vec::with_capacity(inv.len() * 3 * comps);
    let mut valid = Vec::with_capacity(inv.len());
    for (t, m) in conn.as_chunks::<4>().0.iter().zip(inv) {
        let Some(m) = m else {
            out.extend(std::iter::repeat_n(f64::NAN, 3 * comps));
            valid.push(false);
            continue;
        };
        let v = |k: usize, c: usize| vals[t[k] as usize * comps + c];
        for c in 0..comps {
            let df = DVec3::new(v(1, c) - v(0, c), v(2, c) - v(0, c), v(3, c) - v(0, c));
            out.extend_from_slice(&(*m * df).to_array());
        }
        valid.push(true);
    }
    (out, valid)
}

/// Average per-cell values (`comps` per cell) to the points. Cells that share a group (the tetrahedra split from one
/// source cell) count once per point: their values are averaged first, so the split pattern does not weight some
/// corners of a cell more than others. Cells with `valid[c] == false` are skipped. Returns the sums divided by the
/// counts and the counts; a point no valid cell touches has count 0 and value 0.
pub(super) fn cells_to_points_f64(
    conn: &[u32],
    stride: usize,
    groups: Option<&[u32]>,
    npts: usize,
    comps: usize,
    vals: &[f64],
    valid: Option<&[bool]>,
) -> (Vec<f64>, Vec<u32>) {
    let ncells = conn.len() / stride;
    let groups = groups.filter(|g| g.len() == ncells);
    let mut sum = vec![0.0f64; npts * comps];
    let mut cnt = vec![0u32; npts];
    let mut run_sum: HashMap<usize, (Vec<f64>, u32)> = HashMap::new();
    let mut start = 0;
    while start < ncells {
        let mut end = start + 1;
        if let Some(g) = groups {
            while end < ncells && g[end] == g[start] {
                end += 1;
            }
        }
        run_sum.clear();
        for ci in start..end {
            if valid.is_some_and(|v| !v[ci]) {
                continue;
            }
            for &p in &conn[ci * stride..(ci + 1) * stride] {
                let p = p as usize;
                if p >= npts {
                    continue;
                }
                let e = run_sum.entry(p).or_insert_with(|| (vec![0.0; comps], 0));
                e.1 += 1;
                for c in 0..comps {
                    e.0[c] += vals[ci * comps + c];
                }
            }
        }
        for (&p, (s, n)) in &run_sum {
            cnt[p] += 1;
            for c in 0..comps {
                sum[p * comps + c] += s[c] / f64::from(*n);
            }
        }
        start = end;
    }
    for (i, s) in sum.iter_mut().enumerate() {
        let n = cnt[i / comps];
        if n > 0 {
            *s /= f64::from(n);
        }
    }
    (sum, cnt)
}

pub(super) fn mat(v: &[f64]) -> Mat {
    [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]]
}

pub(super) fn div(j: &Mat) -> f64 {
    j[0][0] + j[1][1] + j[2][2]
}

pub(super) fn curl(j: &Mat) -> [f64; 3] {
    [j[2][1] - j[1][2], j[0][2] - j[2][0], j[1][0] - j[0][1]]
}

/// Strain rate `S = (J + J^T) / 2` and rotation `Omega = (J - J^T) / 2`.
fn split(j: &Mat) -> (Mat, Mat) {
    let mut s = [[0.0; 3]; 3];
    let mut w = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            s[a][b] = 0.5 * (j[a][b] + j[b][a]);
            w[a][b] = 0.5 * (j[a][b] - j[b][a]);
        }
    }
    (s, w)
}

fn frob2(m: &Mat) -> f64 {
    m.iter().flatten().map(|v| v * v).sum()
}

/// Q criterion: `0.5 * (|Omega|^2 - |S|^2)` (Frobenius norms). Positive where rotation dominates strain.
pub(super) fn q_criterion(j: &Mat) -> f64 {
    let (s, w) = split(j);
    0.5 * (frob2(&w) - frob2(&s))
}

/// lambda2 (Jeong and Hussain): the middle eigenvalue of `S^2 + Omega^2`. Negative inside a vortex core.
pub(super) fn lambda2(j: &Mat) -> f64 {
    let (s, w) = split(j);
    let mut m = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            m[a][b] = (0..3).map(|k| s[a][k] * s[k][b] + w[a][k] * w[k][b]).sum();
        }
    }
    sym_eigenvalues(&m)[1]
}

/// Eigenvalues of a symmetric 3x3 matrix, largest first, in closed form (the trigonometric solution of the
/// characteristic cubic). Robust to repeated roots: a multiple of the identity returns its diagonal three times, and
/// the cosine argument is clamped so a double root cannot produce NaN (a double root is accurate to about the square
/// root of machine epsilon, ~1e-8 relative, well below the f32 output). Only the upper triangle is read.
pub(super) fn sym_eigenvalues(a: &Mat) -> [f64; 3] {
    let p1 = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let p2 = (a[0][0] - q).powi(2) + (a[1][1] - q).powi(2) + (a[2][2] - q).powi(2) + 2.0 * p1;
    if !p2.is_finite() {
        return [f64::NAN; 3];
    }
    let p = (p2 / 6.0).sqrt();
    if p <= f64::MIN_POSITIVE || p <= 1e-15 * q.abs() {
        return [q; 3];
    }
    // B = (A - qI) / p; r = det(B) / 2 lies in [-1, 1] up to rounding.
    let b = |i: usize, j: usize| {
        let (i, j) = if i <= j { (i, j) } else { (j, i) };
        (a[i][j] - if i == j { q } else { 0.0 }) / p
    };
    let det = b(0, 0) * (b(1, 1) * b(2, 2) - b(1, 2) * b(1, 2)) - b(0, 1) * (b(0, 1) * b(2, 2) - b(1, 2) * b(0, 2))
        + b(0, 2) * (b(0, 1) * b(1, 2) - b(1, 1) * b(0, 2));
    let r = (det / 2.0).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;
    let e1 = q + 2.0 * p * phi.cos();
    let e3 = q + 2.0 * p * (phi + 2.0 * std::f64::consts::PI / 3.0).cos();
    let e2 = 3.0 * q - e1 - e3;
    [e1, e2, e3]
}
