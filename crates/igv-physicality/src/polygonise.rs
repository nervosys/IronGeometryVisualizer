//! Marching squares (2D contour) and marching tetrahedra (3D surface) over a sampled scalar function.

use std::collections::HashMap;

/// Zero contour of `f` on an `nx` x `ny` node grid with spacing `(hx, hy)`. Returns points and line index pairs.
pub fn contour_2d(f: &dyn Fn(f64, f64) -> f64, nx: usize, ny: usize, hx: f64, hy: f64) -> (Vec<[f64; 3]>, Vec<u32>) {
    let mut pts = Vec::new();
    let mut lines = Vec::new();
    if nx < 2 || ny < 2 {
        return (pts, lines);
    }
    let v: Vec<f64> = (0..nx * ny).map(|k| f((k % nx) as f64 * hx, (k / nx) as f64 * hy)).collect();
    let at = |i: usize, j: usize| v[i + j * nx];
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            // Corners: 0=(i,j) 1=(i+1,j) 2=(i+1,j+1) 3=(i,j+1); edge k joins corner k and k+1.
            let c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let mut cross: Vec<u32> = Vec::new();
            for k in 0..4 {
                let (a, b) = (c[k], c[(k + 1) % 4]);
                let (va, vb) = (at(a.0, a.1), at(b.0, b.1));
                if (va < 0.0) != (vb < 0.0) {
                    let t = va / (va - vb);
                    let x = (a.0 as f64 + t * (b.0 as f64 - a.0 as f64)) * hx;
                    let y = (a.1 as f64 + t * (b.1 as f64 - a.1 as f64)) * hy;
                    pts.push([x, y, 0.0]);
                    cross.push(pts.len() as u32 - 1);
                }
            }
            for pair in cross.chunks_exact(2) {
                lines.extend_from_slice(pair);
            }
        }
    }
    (pts, lines)
}

/// Zero isosurface of `f` over the box `[lo, hi]` with `n` cells per axis, by marching tetrahedra. Vertices are
/// shared across cells; triangles wind counter-clockwise seen from outside (f > 0 outside).
pub fn surface_3d(
    f: &dyn Fn(f64, f64, f64) -> f64,
    lo: [f64; 3],
    hi: [f64; 3],
    n: [usize; 3],
) -> (Vec<[f64; 3]>, Vec<u32>) {
    let (nx, ny, nz) = (n[0] + 1, n[1] + 1, n[2] + 1);
    let h = [(hi[0] - lo[0]) / n[0] as f64, (hi[1] - lo[1]) / n[1] as f64, (hi[2] - lo[2]) / n[2] as f64];
    let pos =
        |i: usize, j: usize, k: usize| [lo[0] + i as f64 * h[0], lo[1] + j as f64 * h[1], lo[2] + k as f64 * h[2]];
    let mut vals = vec![0.0; nx * ny * nz];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = pos(i, j, k);
                vals[i + nx * (j + ny * k)] = f(p[0], p[1], p[2]);
            }
        }
    }
    const TETS: [[usize; 4]; 6] = [[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]];
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<u32> = Vec::new();
    let mut cache: HashMap<(usize, usize), u32> = HashMap::new();
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                // Cube corner c: bit0 = x, bit1 = y, bit2 = z.
                let corner = |c: usize| {
                    let (ci, cj, ck) = (i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1));
                    let id = ci + nx * (cj + ny * ck);
                    (id, pos(ci, cj, ck), vals[id])
                };
                for tet in TETS {
                    let q: Vec<(usize, [f64; 3], f64)> = tet.iter().map(|&c| corner(c)).collect();
                    let inside: Vec<usize> = (0..4).filter(|&a| q[a].2 < 0.0).collect();
                    let outside: Vec<usize> = (0..4).filter(|&a| q[a].2 >= 0.0).collect();
                    if inside.is_empty() || outside.is_empty() {
                        continue;
                    }
                    let mut vertex = |a: usize, b: usize| -> u32 {
                        let key = (q[a].0.min(q[b].0), q[a].0.max(q[b].0));
                        *cache.entry(key).or_insert_with(|| {
                            let (va, vb) = (q[a].2, q[b].2);
                            let t = if va == vb { 0.5 } else { va / (va - vb) };
                            let (pa, pb) = (q[a].1, q[b].1);
                            pts.push([
                                pa[0] + t * (pb[0] - pa[0]),
                                pa[1] + t * (pb[1] - pa[1]),
                                pa[2] + t * (pb[2] - pa[2]),
                            ]);
                            pts.len() as u32 - 1
                        })
                    };
                    let mut local: Vec<[u32; 3]> = Vec::new();
                    match (inside.len(), outside.len()) {
                        (1, 3) => local.push([
                            vertex(inside[0], outside[0]),
                            vertex(inside[0], outside[1]),
                            vertex(inside[0], outside[2]),
                        ]),
                        (3, 1) => local.push([
                            vertex(outside[0], inside[0]),
                            vertex(outside[0], inside[1]),
                            vertex(outside[0], inside[2]),
                        ]),
                        _ => {
                            let (a, b) = (inside[0], inside[1]);
                            let (c, d) = (outside[0], outside[1]);
                            let (p0, p1, p2, p3) = (vertex(a, c), vertex(a, d), vertex(b, d), vertex(b, c));
                            local.push([p0, p1, p2]);
                            local.push([p0, p2, p3]);
                        }
                    }
                    let cen = |ids: &[usize]| {
                        let mut s = [0.0; 3];
                        for &a in ids {
                            for (acc, x) in s.iter_mut().zip(q[a].1) {
                                *acc += x / ids.len() as f64;
                            }
                        }
                        s
                    };
                    let (ci, co) = (cen(&inside), cen(&outside));
                    let dir = [co[0] - ci[0], co[1] - ci[1], co[2] - ci[2]];
                    for t in local {
                        let (a, b, c) = (pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]);
                        let (u, w) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
                        let nrm = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
                        let dot = nrm[0] * dir[0] + nrm[1] * dir[1] + nrm[2] * dir[2];
                        if dot >= 0.0 {
                            tris.extend_from_slice(&t);
                        } else {
                            tris.extend_from_slice(&[t[0], t[2], t[1]]);
                        }
                    }
                }
            }
        }
    }
    (pts, tris)
}
