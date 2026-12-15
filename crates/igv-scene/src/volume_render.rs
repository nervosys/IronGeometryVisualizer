//! CPU side of direct volume rendering (F3D `--volume`): the colouring field of the unstructured volumes resampled
//! onto a regular grid, and the opacity transfer function.
//!
//! [`resample_volumes`] rasterises every tetrahedron of every [`VolumeMesh`] that carries the array into a grid over
//! their joint bounds: each grid node inside a tetrahedron gets the barycentric interpolation of the four vertex
//! values (point data) or the tetrahedron's value (cell data); nodes inside no tetrahedron are empty (`NaN`). The
//! grid is cut into slabs along z, one per thread; a thread visits the tetrahedra whose z extent meets its slab and
//! tests only the nodes inside their bounding box, so the cost follows the covered volume, not cells times nodes.
//!
//! [`opacity_table`] evaluates F3D's opacity map (`--volume-opacity-map`, pairs of normalised value and opacity,
//! inverted by `--volume-inverse`) into a table over the colouring range, as `vtkF3DRenderer` fills its
//! `vtkPiecewiseFunction`.

use crate::scene::{Aabb, ScalarArray, ScalarLocation};
use crate::volume::VolumeMesh;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Entries of [`opacity_table`].
pub const OPACITY_TABLE_SIZE: usize = 256;

/// Default (and smallest useful) grid resolution bounds.
pub const MIN_RESOLUTION: u32 = 8;
pub const MAX_RESOLUTION: u32 = 512;

/// A regular 3D image volume (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`), uploaded directly to GPU volume
/// rendering without tetrahedralisation or resampling.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageVolume {
    pub name: String,
    /// Grid node counts along x, y and z (each at least 2 for a 3D volume).
    pub dims: [u32; 3],
    /// World-space coordinates of node `(0, 0, 0)`.
    pub origin: [f64; 3],
    /// Distance between adjacent nodes along x, y and z (positive).
    pub spacing: [f64; 3],
    /// Point (`nx * ny * nz`) or cell (`(nx - 1) * (ny - 1) * (nz - 1)`) scalar/vector arrays.
    pub scalars: Vec<ScalarArray>,
    /// Optional index into [`crate::Scene::meshes`] for the auto-generated outer boundary shell (hidden while
    /// direct volume rendering is active so the interior is visible).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shell_mesh: Option<usize>,
}

impl ImageVolume {
    pub fn is_empty(&self) -> bool {
        self.dims.iter().any(|&d| d < 2)
            || self.spacing.iter().any(|&s| !s.is_finite() || s <= 0.0)
            || self.origin.iter().any(|&o| !o.is_finite())
    }

    pub fn point_count(&self) -> usize {
        (self.dims[0] as usize).saturating_mul(self.dims[1] as usize).saturating_mul(self.dims[2] as usize)
    }

    pub fn cell_count(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        ((self.dims[0] - 1) as usize)
            .saturating_mul((self.dims[1] - 1) as usize)
            .saturating_mul((self.dims[2] - 1) as usize)
    }

    pub fn bounds(&self) -> Aabb {
        if self.is_empty() {
            return Aabb::EMPTY;
        }
        Aabb {
            min: self.origin,
            max: std::array::from_fn(|a| self.origin[a] + self.spacing[a] * f64::from(self.dims[a] - 1)),
        }
    }
}

/// The array `name` of an [`ImageVolume`]: the requested field first, then the other one.
fn image_volume_array<'a>(v: &'a ImageVolume, name: &str, by_cells: bool) -> Option<&'a ScalarArray> {
    if v.is_empty() {
        return None;
    }
    let want = if by_cells { ScalarLocation::Cell } else { ScalarLocation::Point };
    let ok = |a: &&ScalarArray| {
        let tuples = match a.location {
            ScalarLocation::Point => v.point_count(),
            ScalarLocation::Cell => v.cell_count(),
        };
        a.name == name && a.values.len() == tuples.saturating_mul(a.components.max(1) as usize)
    };
    v.scalars
        .iter()
        .filter(ok)
        .find(|a| a.location == want)
        .or_else(|| v.scalars.iter().filter(ok).find(|a| a.location != want))
}

/// Union of the ranges of `name` over the regular image volumes that carry it.
pub fn image_volume_range(
    volumes: &[Arc<ImageVolume>],
    name: &str,
    by_cells: bool,
    component: Option<u32>,
) -> Option<(f32, f32)> {
    volumes
        .iter()
        .filter_map(|v| image_volume_array(v, name, by_cells)?.range(component))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Combined colouring range across both tetrahedral [`VolumeMesh`]es and regular [`ImageVolume`]s.
pub fn volume_range_all(
    volumes: &[Arc<VolumeMesh>],
    image_volumes: &[Arc<ImageVolume>],
    name: &str,
    by_cells: bool,
    component: Option<u32>,
) -> Option<(f32, f32)> {
    match (
        volume_range(volumes, name, by_cells, component),
        image_volume_range(image_volumes, name, by_cells, component),
    ) {
        (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// Convert regular [`ImageVolume`] data directly into a [`VolumeGrid`] for GPU ray marching without tetrahedralisation.
///
/// When a single matching [`ImageVolume`] fits within `max_dim` on every axis, its samples are transferred directly
/// without resampling; larger volumes are trilinearly downsampled to fit `max_dim`.
pub fn image_volume_grid(
    volumes: &[Arc<ImageVolume>],
    name: &str,
    by_cells: bool,
    component: Option<u32>,
    max_dim: u32,
) -> Option<VolumeGrid> {
    let max_dim = max_dim.clamp(2, MAX_RESOLUTION);
    let (vol, arr) = volumes.iter().find_map(|v| image_volume_array(v, name, by_cells).map(|a| (v, a)))?;
    let bounds = vol.bounds();
    if bounds.is_empty() {
        return None;
    }
    let src_dims = match arr.location {
        ScalarLocation::Point => vol.dims,
        ScalarLocation::Cell => [vol.dims[0] - 1, vol.dims[1] - 1, vol.dims[2] - 1],
    };
    if src_dims.contains(&0) {
        return None;
    }
    let src = tuple_values(arr, component);

    // Ensure at least 2 nodes along each axis (a 1-cell-thick slab duplicates to 2 nodes).
    let needs_resample = src_dims.iter().any(|&d| d > max_dim || d < 2);
    let (dims, values) = if !needs_resample {
        (src_dims, src)
    } else {
        let longest = src_dims.iter().copied().max().unwrap_or(2);
        let scale = if longest > max_dim { f64::from(max_dim) / f64::from(longest) } else { 1.0 };
        let dst_dims: [u32; 3] =
            std::array::from_fn(|a| ((f64::from(src_dims[a]) * scale).round() as u32).clamp(2, max_dim));
        let (sx, sy, sz) = (src_dims[0] as usize, src_dims[1] as usize, src_dims[2] as usize);
        let (dx, dy, dz) = (dst_dims[0] as usize, dst_dims[1] as usize, dst_dims[2] as usize);
        let mut out = vec![f32::NAN; dx * dy * dz];
        let at = |x: usize, y: usize, z: usize| src[x + sx * (y + sy * z)];
        for k in 0..dz {
            let fz = if sz > 1 { k as f64 * (sz - 1) as f64 / (dz - 1) as f64 } else { 0.0 };
            let z0 = (fz.floor() as usize).min(sz - 1);
            let z1 = (z0 + 1).min(sz - 1);
            let wz = (fz - z0 as f64) as f32;
            for j in 0..dy {
                let fy = if sy > 1 { j as f64 * (sy - 1) as f64 / (dy - 1) as f64 } else { 0.0 };
                let y0 = (fy.floor() as usize).min(sy - 1);
                let y1 = (y0 + 1).min(sy - 1);
                let wy = (fy - y0 as f64) as f32;
                let row = (k * dy + j) * dx;
                for i in 0..dx {
                    let fx = if sx > 1 { i as f64 * (sx - 1) as f64 / (dx - 1) as f64 } else { 0.0 };
                    let x0 = (fx.floor() as usize).min(sx - 1);
                    let x1 = (x0 + 1).min(sx - 1);
                    let wx = (fx - x0 as f64) as f32;
                    let c00 = at(x0, y0, z0) * (1.0 - wx) + at(x1, y0, z0) * wx;
                    let c10 = at(x0, y1, z0) * (1.0 - wx) + at(x1, y1, z0) * wx;
                    let c01 = at(x0, y0, z1) * (1.0 - wx) + at(x1, y0, z1) * wx;
                    let c11 = at(x0, y1, z1) * (1.0 - wx) + at(x1, y1, z1) * wx;
                    let c0 = c00 * (1.0 - wy) + c10 * wy;
                    let c1 = c01 * (1.0 - wy) + c11 * wy;
                    out[row + i] = c0 * (1.0 - wz) + c1 * wz;
                }
            }
        }
        (dst_dims, out)
    };

    let range = values
        .iter()
        .filter(|v| v.is_finite())
        .fold(None, |r: Option<(f32, f32)>, &v| Some(r.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v)))));
    Some(VolumeGrid { dims, min: bounds.min, max: bounds.max, values, range })
}

/// A scalar field sampled at the nodes of a regular grid.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeGrid {
    /// Nodes along x, y and z (each at least 2).
    pub dims: [u32; 3],
    /// World position of the first node.
    pub min: [f64; 3],
    /// World position of the last node.
    pub max: [f64; 3],
    /// One value per node, x fastest, then y, then z. `NaN` marks a node outside every tetrahedron.
    pub values: Vec<f32>,
    /// Smallest and largest finite value, `None` when every node is empty.
    pub range: Option<(f32, f32)>,
}

impl VolumeGrid {
    /// Distance between neighbouring nodes along each axis.
    pub fn spacing(&self) -> [f64; 3] {
        std::array::from_fn(|a| (self.max[a] - self.min[a]) / f64::from(self.dims[a] - 1))
    }

    /// Index into `values` of node `(i, j, k)`.
    pub fn index(&self, i: u32, j: u32, k: u32) -> usize {
        (i as usize) + self.dims[0] as usize * (j as usize + self.dims[1] as usize * k as usize)
    }

    /// World position of node `(i, j, k)`.
    pub fn position(&self, i: u32, j: u32, k: u32) -> [f64; 3] {
        let h = self.spacing();
        [self.min[0] + h[0] * f64::from(i), self.min[1] + h[1] * f64::from(j), self.min[2] + h[2] * f64::from(k)]
    }

    /// Nodes that lie inside the volume.
    pub fn filled(&self) -> usize {
        self.values.iter().filter(|v| !v.is_nan()).count()
    }

    pub fn bounds(&self) -> Aabb {
        Aabb { min: self.min, max: self.max }
    }
}

/// Node counts for `bounds` with `max_dim` nodes along the longest side and about the same spacing on the others.
/// `None` when the box is empty or flat along some axis (no volume to sample).
pub fn grid_dims(bounds: &Aabb, max_dim: u32) -> Option<[u32; 3]> {
    if bounds.is_empty() {
        return None;
    }
    let ext: [f64; 3] = std::array::from_fn(|a| bounds.max[a] - bounds.min[a]);
    let longest = ext.iter().copied().fold(0.0f64, f64::max);
    if !(longest.is_finite() && longest > 0.0) || ext.iter().any(|&e| e <= longest * 1e-9) {
        return None;
    }
    let max_dim = max_dim.clamp(2, MAX_RESOLUTION);
    let h = longest / f64::from(max_dim - 1);
    Some(std::array::from_fn(|a| ((ext[a] / h).round() as u32 + 1).clamp(2, max_dim)))
}

/// The array `name` of a volume, as the renderer picks it for meshes: the requested field first, then the other one.
/// Arrays whose length does not match their field are ignored.
fn volume_array<'a>(v: &'a VolumeMesh, name: &str, by_cells: bool) -> Option<&'a ScalarArray> {
    let want = if by_cells { ScalarLocation::Cell } else { ScalarLocation::Point };
    let ok = |a: &&ScalarArray| {
        let tuples = match a.location {
            ScalarLocation::Point => v.positions.len(),
            ScalarLocation::Cell => v.tets.len(),
        };
        a.name == name && a.values.len() == tuples * a.components.max(1) as usize
    };
    v.scalars
        .iter()
        .filter(ok)
        .find(|a| a.location == want)
        .or_else(|| v.scalars.iter().filter(ok).find(|a| a.location != want))
}

/// One value per tuple: the component, or the magnitude (the value itself for one component), as
/// [`ScalarArray::range`] reads it.
fn tuple_values(a: &ScalarArray, component: Option<u32>) -> Vec<f32> {
    let n = a.components.max(1) as usize;
    a.values
        .chunks_exact(n)
        .map(|t| match component {
            Some(c) => t[(c as usize).min(n - 1)],
            None if n == 1 => t[0],
            None => t.iter().map(|x| x * x).sum::<f32>().sqrt(),
        })
        .collect()
}

/// Union of the ranges of the array over the volumes that carry it.
pub fn volume_range(
    volumes: &[Arc<VolumeMesh>],
    name: &str,
    by_cells: bool,
    component: Option<u32>,
) -> Option<(f32, f32)> {
    volumes
        .iter()
        .filter_map(|v| volume_array(v, name, by_cells)?.range(component))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Joint bounds of the volumes that carry the array.
pub fn volumes_bounds(volumes: &[Arc<VolumeMesh>], name: &str, by_cells: bool) -> Aabb {
    let mut b = Aabb::EMPTY;
    for v in volumes.iter().filter(|v| !v.is_empty() && volume_array(v, name, by_cells).is_some()) {
        b.union(&v.bounds());
    }
    b
}

/// A tetrahedron ready for rasterising: corner 0 and the inverse of the edge matrix (rows map `x - p0` to the
/// barycentric weights of corners 1 to 3).
struct Tet {
    p0: [f64; 3],
    inv: [[f64; 3]; 3],
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Tet {
    fn new(p: [[f64; 3]; 4]) -> Option<Tet> {
        let e: [[f64; 3]; 3] = std::array::from_fn(|c| std::array::from_fn(|r| p[c + 1][r] - p[0][r]));
        // Columns e[0], e[1], e[2]; the inverse's rows are the cross products over the determinant.
        let cross = |a: [f64; 3], b: [f64; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let c12 = cross(e[1], e[2]);
        let det = dot(e[0], c12);
        let scale = e.iter().map(|v| dot(*v, *v).sqrt()).fold(0.0f64, f64::max);
        if !det.is_finite() || det.abs() <= 1e-12 * scale * scale * scale {
            return None;
        }
        let c20 = cross(e[2], e[0]);
        let c01 = cross(e[0], e[1]);
        let inv = [c12.map(|v| v / det), c20.map(|v| v / det), c01.map(|v| v / det)];
        let mut lo = p[0];
        let mut hi = p[0];
        for q in &p[1..] {
            for a in 0..3 {
                lo[a] = lo[a].min(q[a]);
                hi[a] = hi[a].max(q[a]);
            }
        }
        Some(Tet { p0: p[0], inv, lo, hi })
    }

    /// Barycentric weights of the four corners, or `None` outside (with a small tolerance, so nodes on shared faces
    /// and on the boundary count as inside).
    fn weights(&self, x: [f64; 3]) -> Option<[f64; 4]> {
        const EPS: f64 = 1e-7;
        let d = [x[0] - self.p0[0], x[1] - self.p0[1], x[2] - self.p0[2]];
        let l: [f64; 3] =
            std::array::from_fn(|r| self.inv[r][0] * d[0] + self.inv[r][1] * d[1] + self.inv[r][2] * d[2]);
        let l0 = 1.0 - l[0] - l[1] - l[2];
        (l0 >= -EPS && l.iter().all(|&v| v >= -EPS)).then_some([l0, l[0], l[1], l[2]])
    }
}

/// The field of one volume, ready to sample.
struct Source<'a> {
    volume: &'a VolumeMesh,
    /// One value per point (point data) or per tetrahedron (cell data).
    values: Vec<f32>,
    cells: bool,
}

impl Source<'_> {
    fn corner(&self, i: u32) -> [f64; 3] {
        let p = self.volume.positions[i as usize];
        let o = self.volume.origin;
        [o[0] + f64::from(p[0]), o[1] + f64::from(p[1]), o[2] + f64::from(p[2])]
    }
}

/// Resample the array `name` (`component`: `None` = magnitude) of every volume that carries it onto a regular grid
/// with at most `max_dim` nodes along its longest side. `None` when no volume carries the array or the volumes
/// enclose no space.
pub fn resample_volumes(
    volumes: &[Arc<VolumeMesh>],
    name: &str,
    by_cells: bool,
    component: Option<u32>,
    max_dim: u32,
) -> Option<VolumeGrid> {
    let sources: Vec<Source> = volumes
        .iter()
        .filter(|v| !v.is_empty())
        .filter_map(|v| {
            let a = volume_array(v, name, by_cells)?;
            let cells = a.location == ScalarLocation::Cell;
            Some(Source { volume: v.as_ref(), values: tuple_values(a, component), cells })
        })
        .collect();
    if sources.is_empty() {
        return None;
    }
    let mut bounds = Aabb::EMPTY;
    for s in &sources {
        bounds.union(&s.volume.bounds());
    }
    let dims = grid_dims(&bounds, max_dim)?;
    let mut grid = VolumeGrid {
        dims,
        min: bounds.min,
        max: bounds.max,
        values: vec![f32::NAN; dims.iter().map(|&d| d as usize).product()],
        range: None,
    };
    let h = grid.spacing();
    let slab = dims[0] as usize * dims[1] as usize;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 16).min(dims[2] as usize);
    let per = (dims[2] as usize).div_ceil(threads);
    // Scoped threads share the sources and own disjoint z slabs of the values.
    let (min, values) = (grid.min, &mut grid.values);
    std::thread::scope(|scope| {
        for (t, chunk) in values.chunks_mut(slab * per).enumerate() {
            let k0 = (t * per) as u32;
            let k1 = k0 + (chunk.len() / slab) as u32 - 1;
            let sources = &sources;
            scope.spawn(move || rasterise(sources, chunk, dims, min, h, k0, k1));
        }
    });
    grid.range = grid
        .values
        .iter()
        .filter(|v| v.is_finite())
        .fold(None, |r: Option<(f32, f32)>, &v| Some(r.map_or((v, v), |(lo, hi)| (lo.min(v), hi.max(v)))));
    Some(grid)
}

/// Fill the z slices `k0..=k1` (stored in `out`, slice `k0` first) from every tetrahedron that reaches them.
fn rasterise(sources: &[Source], out: &mut [f32], dims: [u32; 3], min: [f64; 3], h: [f64; 3], k0: u32, k1: u32) {
    let (nx, ny) = (dims[0] as usize, dims[1] as usize);
    let z_lo = min[2] + h[2] * f64::from(k0);
    let z_hi = min[2] + h[2] * f64::from(k1);
    // Index range of the nodes within [lo, hi] along axis `a`, clipped to `[first, last]`.
    let span = |lo: f64, hi: f64, a: usize, first: u32, last: u32| -> Option<(u32, u32)> {
        let i0 = ((lo - min[a]) / h[a] - 1e-6).ceil().max(f64::from(first));
        let i1 = ((hi - min[a]) / h[a] + 1e-6).floor().min(f64::from(last));
        (i0 <= i1).then_some((i0 as u32, i1 as u32))
    };
    for s in sources {
        let v = s.volume;
        for (t, ids) in v.tets.iter().enumerate() {
            if ids.iter().any(|&i| i as usize >= v.positions.len()) {
                continue;
            }
            // Cheap z rejection before building the tetrahedron.
            let zs = ids.map(|i| v.origin[2] + f64::from(v.positions[i as usize][2]));
            let (tz0, tz1) = (
                zs.iter().copied().fold(f64::INFINITY, f64::min),
                zs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            );
            if tz1 < z_lo - h[2] * 1e-6 || tz0 > z_hi + h[2] * 1e-6 {
                continue;
            }
            let Some(tet) = Tet::new(ids.map(|i| s.corner(i))) else { continue };
            let (Some((i0, i1)), Some((j0, j1)), Some((ka, kb))) = (
                span(tet.lo[0], tet.hi[0], 0, 0, dims[0] - 1),
                span(tet.lo[1], tet.hi[1], 1, 0, dims[1] - 1),
                span(tet.lo[2], tet.hi[2], 2, k0, k1),
            ) else {
                continue;
            };
            let corner_values = if s.cells { None } else { Some(ids.map(|i| f64::from(s.values[i as usize]))) };
            let cell_value = if s.cells { s.values[t] } else { 0.0 };
            for k in ka..=kb {
                let z = min[2] + h[2] * f64::from(k);
                let base = (k - k0) as usize * nx * ny;
                for j in j0..=j1 {
                    let y = min[1] + h[1] * f64::from(j);
                    let row = base + j as usize * nx;
                    for i in i0..=i1 {
                        let x = min[0] + h[0] * f64::from(i);
                        let Some(w) = tet.weights([x, y, z]) else { continue };
                        out[row + i as usize] = match corner_values {
                            Some(c) => (w[0] * c[0] + w[1] * c[1] + w[2] * c[2] + w[3] * c[3]) as f32,
                            None => cell_value,
                        };
                    }
                }
            }
        }
    }
}

/// F3D's opacity transfer function as a table of [`OPACITY_TABLE_SIZE`] opacities over the colouring range (entry
/// 0 at the range minimum, the last at the maximum).
///
/// `map` holds `value, opacity` pairs with values normalised to the colouring range (F3D `--volume-opacity-map`,
/// default `0,0,1,1`); `inverse` (F3D `--volume-inverse`) uses `1 - opacity`. The function is piecewise linear
/// between the points (sorted by value) and constant beyond the first and last, as `vtkPiecewiseFunction` with
/// clamping. An empty map or one with an odd number of entries falls back to the linear ramp (0 to 1, or 1 to 0
/// inverted), as F3D does with a warning.
pub fn opacity_table(map: &[f32], inverse: bool) -> Vec<f32> {
    let mut pts: Vec<(f32, f32)> = if map.is_empty() || !map.len().is_multiple_of(2) {
        vec![(0.0, 0.0), (1.0, 1.0)]
    } else {
        map.as_chunks::<2>().0.iter().filter(|p| p[0].is_finite() && p[1].is_finite()).map(|p| (p[0], p[1])).collect()
    };
    if pts.is_empty() {
        pts = vec![(0.0, 0.0), (1.0, 1.0)];
    }
    if inverse {
        for p in &mut pts {
            p.1 = 1.0 - p.1;
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    (0..OPACITY_TABLE_SIZE)
        .map(|i| {
            let x = i as f32 / (OPACITY_TABLE_SIZE - 1) as f32;
            let o = match pts.iter().position(|p| p.0 >= x) {
                None => pts[pts.len() - 1].1,
                Some(0) => pts[0].1,
                Some(n) => {
                    let (a, b) = (pts[n - 1], pts[n]);
                    let t = if b.0 > a.0 { (x - a.0) / (b.0 - a.0) } else { 1.0 };
                    a.1 + (b.1 - a.1) * t
                }
            };
            o.clamp(0.0, 1.0)
        })
        .collect()
}

/// Whether a map is usable as given (an even, non-zero number of entries); otherwise [`opacity_table`] uses the
/// default ramp.
pub fn opacity_map_valid(map: &[f32]) -> bool {
    !map.is_empty() && map.len().is_multiple_of(2)
}

#[cfg(test)]
#[path = "volume_render_tests.rs"]
mod tests;
