//! Probes and line plots: the value of every field (or one field) at a point, and along a segment.
//!
//! A volume is searched for the tetrahedron containing the point (a linear scan with a cheap bounding-box reject)
//! and point arrays are interpolated with its barycentric coordinates, so a linear field is reproduced exactly. Cell
//! arrays give the containing cell's value. Points outside every tetrahedron have no value.
//!
//! A mesh probe uses the closest point on a triangle or line segment and reports the distance from the query.
//! Point arrays are interpolated using the hit's corner weights. A triangle hit also returns its cell arrays.
//! Ties prefer triangles, then the first primitive of that kind in index order.
//!
//! Points are in the source's own coordinates including its `origin`, as for the slice and clip passes.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::volume::VolumeMesh;
use glam::{DMat3, DVec3};
use std::ops::Range;

const TET_TOL: f64 = 1e-9;

/// How a probe found its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeMethod {
    /// Barycentric interpolation in the tetrahedron containing the point.
    TetContainment,
    /// Barycentric interpolation at the closest point of the closest triangle.
    ClosestTriangle,
    /// Linear interpolation at the closest point of a line segment.
    ClosestSegment,
}

impl ProbeMethod {
    pub fn name(self) -> &'static str {
        match self {
            ProbeMethod::TetContainment => "tet_containment",
            ProbeMethod::ClosestTriangle => "closest_triangle",
            ProbeMethod::ClosestSegment => "closest_segment",
        }
    }
}

/// One array's value at the probe point.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldValue {
    pub name: String,
    pub location: ScalarLocation,
    pub components: u32,
    pub units: Option<String>,
    pub values: Vec<f32>,
}

impl FieldValue {
    /// The value for plotting: the value itself for a scalar, the magnitude for a vector.
    pub fn scalar(&self) -> f32 {
        if self.values.len() == 1 { self.values[0] } else { self.values.iter().map(|v| v * v).sum::<f32>().sqrt() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    pub method: ProbeMethod,
    /// Sampled location, either the volume query point or the closest point on the mesh.
    pub position: [f64; 3],
    /// Distance from the query point to `position` (0 inside a volume).
    pub distance: f64,
    pub fields: Vec<FieldValue>,
}

/// One sample of a line plot.
#[derive(Debug, Clone, PartialEq)]
pub struct LineSample {
    /// 0 at `a`, 1 at `b`.
    pub t: f64,
    pub point: [f64; 3],
    /// `None` when the point is outside.
    pub value: Option<f32>,
    pub inside: bool,
    /// Distance to the sampled location (always 0 for volumes).
    pub distance: f64,
}

fn local(origin: [f64; 3], p: [f64; 3]) -> DVec3 {
    DVec3::from(p) - DVec3::from(origin)
}

fn pos(p: &[f32; 3]) -> DVec3 {
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

fn field_components<'a>(
    a: &'a ScalarArray,
    ids: &'a [u32],
    weights: &'a [f64],
    n_points: usize,
    cell: Option<(usize, usize)>,
) -> Option<impl ExactSizeIterator<Item = f32> + 'a> {
    let n = a.components.max(1) as usize;
    let tuples = a.values.len() / n;
    let cell_values = match a.location {
        ScalarLocation::Point => {
            if tuples != n_points {
                return None;
            }
            None
        }
        ScalarLocation::Cell => {
            let (cell, n_cells) = cell?;
            if tuples != n_cells {
                return None;
            }
            Some(&a.values[cell * n..(cell + 1) * n])
        }
    };
    Some((0..n).map(move |c| match cell_values {
        Some(values) => values[c],
        None => ids.iter().zip(weights).map(|(&i, w)| w * f64::from(a.values[i as usize * n + c])).sum::<f64>() as f32,
    }))
}

/// Value at the weighted corners or at the cell given by its index and the cell count.
fn sample(
    a: &ScalarArray,
    ids: &[u32],
    weights: &[f64],
    n_points: usize,
    cell: Option<(usize, usize)>,
) -> Option<FieldValue> {
    let values = field_components(a, ids, weights, n_points, cell)?.collect();
    Some(FieldValue {
        name: a.name.clone(),
        location: a.location,
        components: a.components,
        units: a.units.clone(),
        values,
    })
}

/// The scalar or vector magnitude at the weighted corners, without allocating field metadata or components.
pub(crate) fn sample_scalar(
    a: &ScalarArray,
    ids: &[u32],
    weights: &[f64],
    n_points: usize,
    cell: Option<(usize, usize)>,
) -> Option<f32> {
    let mut values = field_components(a, ids, weights, n_points, cell)?;
    if values.len() == 1 { values.next() } else { Some(values.map(|value| value * value).sum::<f32>().sqrt()) }
}

fn fields_at(
    arrays: &[ScalarArray],
    ids: &[u32],
    weights: &[f64],
    n_points: usize,
    cell: Option<(usize, usize)>,
) -> Vec<FieldValue> {
    arrays.iter().filter_map(|a| sample(a, ids, weights, n_points, cell)).collect()
}

/// Barycentric coordinates of `p` in the tetrahedron `v`, or `None` for a degenerate one.
pub(crate) fn tet_bary(p: DVec3, v: [DVec3; 4]) -> Option<[f64; 4]> {
    let m = DMat3::from_cols(v[0] - v[3], v[1] - v[3], v[2] - v[3]);
    let det = m.determinant();
    if !det.is_finite() || det == 0.0 {
        return None;
    }
    let l = m.inverse() * (p - v[3]);
    let w = [l.x, l.y, l.z, 1.0 - l.x - l.y - l.z];
    w.iter().all(|x| x.is_finite()).then_some(w)
}

fn tet_vertices(vol: &VolumeMesh, ids: &[u32; 4]) -> Option<[DVec3; 4]> {
    let mut vertices = [DVec3::ZERO; 4];
    for (vertex, &id) in vertices.iter_mut().zip(ids) {
        *vertex = pos(vol.positions.get(id as usize)?);
    }
    Some(vertices)
}

fn tet_limits(vertices: &[DVec3; 4], axis: usize) -> [f64; 2] {
    let lo = vertices.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
    let hi = vertices.iter().map(|p| p[axis]).fold(f64::NEG_INFINITY, f64::max);
    let pad = TET_TOL * (hi - lo).abs().max(1e-12);
    [lo - pad, hi + pad]
}

fn outside(value: f64, [lo, hi]: [f64; 2]) -> bool {
    value < lo || value > hi
}

fn containing_weights(p: DVec3, vertices: [DVec3; 4]) -> Option<[f64; 4]> {
    tet_bary(p, vertices).filter(|w| w.iter().all(|&x| x >= -TET_TOL))
}

/// Find the tetrahedron containing a point (local coordinates): `(cell, corner weights)`.
pub(crate) fn locate(vol: &VolumeMesh, p: DVec3) -> Option<(usize, [f64; 4])> {
    for (cell, ids) in vol.tets.iter().enumerate() {
        let vertices = tet_vertices(vol, ids)?;
        if (0..3).any(|axis| outside(p[axis], tet_limits(&vertices, axis))) {
            continue;
        }
        if let Some(weights) = containing_weights(p, vertices) {
            return Some((cell, weights));
        }
    }
    None
}

/// Uniform 3D spatial grid over a `VolumeMesh`'s tetrahedron AABBs (CSR layout, zero per-cell heap allocations).
/// Bucket entries are stored in ascending tetrahedron index order so queries match linear [`locate`] on shared faces.
pub(crate) struct TetGrid {
    lo: [f64; 3],
    hi: [f64; 3],
    pad: [f64; 3],
    inv_step: [f64; 3],
    dims: [usize; 3],
    offsets: Vec<u32>,
    cells: Vec<u32>,
    overflow: Vec<u32>,
}

impl TetGrid {
    const MAX_AXIS: usize = 32;
    const MAX_OVERLAP_CELLS: usize = 512;

    pub(crate) fn new(vol: &VolumeMesh) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut aabbs: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(vol.tets.len());
        for ids in &vol.tets {
            let Some(v) = tet_vertices(vol, ids) else {
                aabbs.push(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
                continue;
            };
            let mut tlo = [f64::INFINITY; 3];
            let mut thi = [f64::NEG_INFINITY; 3];
            for axis in 0..3 {
                let [a, b] = tet_limits(&v, axis);
                tlo[axis] = a;
                thi[axis] = b;
                lo[axis] = lo[axis].min(a);
                hi[axis] = hi[axis].max(b);
            }
            aabbs.push((tlo, thi));
        }
        if vol.tets.is_empty() || !lo.iter().all(|x| x.is_finite()) || !hi.iter().all(|x| x.is_finite()) {
            return Self {
                lo: [0.0; 3],
                hi: [-1.0; 3],
                pad: [0.0; 3],
                inv_step: [0.0; 3],
                dims: [0; 3],
                offsets: Vec::new(),
                cells: Vec::new(),
                overflow: Vec::new(),
            };
        }
        let ext: [f64; 3] = std::array::from_fn(|a| (hi[a] - lo[a]).max(0.0));
        let longest = ext.iter().copied().fold(0.0f64, f64::max).max(1e-12);
        let pad: [f64; 3] = std::array::from_fn(|a| TET_TOL * ext[a].max(1e-12));
        let target =
            (vol.tets.len() as f64 / 4.0).clamp(1.0, (Self::MAX_AXIS * Self::MAX_AXIS * Self::MAX_AXIS) as f64);
        let active: Vec<usize> = (0..3).filter(|&a| ext[a] > 1e-12 * longest).collect();
        let mut dims = [1usize; 3];
        if !active.is_empty() {
            let vol_active: f64 = active.iter().map(|&a| ext[a]).product();
            let scale = (target / vol_active).powf(1.0 / active.len() as f64);
            for &a in &active {
                dims[a] = ((ext[a] * scale).round() as usize).clamp(1, Self::MAX_AXIS);
            }
        }
        let inv_step: [f64; 3] = std::array::from_fn(|a| if ext[a] > 0.0 { dims[a] as f64 / ext[a] } else { 0.0 });
        let total_buckets = dims[0] * dims[1] * dims[2];
        let mut counts = vec![0u32; total_buckets];
        let mut overflow = Vec::new();
        let cell_range = |tlo: [f64; 3], thi: [f64; 3]| -> [(usize, usize); 3] {
            std::array::from_fn(|a| {
                let d = dims[a];
                if d <= 1 || inv_step[a] == 0.0 {
                    (0, 0)
                } else {
                    let i0 = (((tlo[a] - lo[a]) * inv_step[a]).floor() as isize).clamp(0, d as isize - 1) as usize;
                    let i1 = (((thi[a] - lo[a]) * inv_step[a]).floor() as isize).clamp(0, d as isize - 1) as usize;
                    (i0, i1)
                }
            })
        };
        let mut ranges: Vec<Option<[(usize, usize); 3]>> = Vec::with_capacity(aabbs.len());
        for (ti, &(tlo, thi)) in aabbs.iter().enumerate() {
            if !tlo[0].is_finite() {
                ranges.push(None);
                continue;
            }
            let r = cell_range(tlo, thi);
            let span = (r[0].1 - r[0].0 + 1) * (r[1].1 - r[1].0 + 1) * (r[2].1 - r[2].0 + 1);
            if span > Self::MAX_OVERLAP_CELLS {
                overflow.push(ti as u32);
                ranges.push(None);
                continue;
            }
            for iz in r[2].0..=r[2].1 {
                for iy in r[1].0..=r[1].1 {
                    let row = (iz * dims[1] + iy) * dims[0];
                    for ix in r[0].0..=r[0].1 {
                        counts[row + ix] += 1;
                    }
                }
            }
            ranges.push(Some(r));
        }
        let mut offsets = Vec::with_capacity(total_buckets + 1);
        let mut acc = 0u32;
        offsets.push(0);
        for &c in &counts {
            acc += c;
            offsets.push(acc);
        }
        let mut cursor = offsets[..total_buckets].to_vec();
        let mut cells = vec![0u32; acc as usize];
        for (ti, r) in ranges.into_iter().enumerate() {
            let Some(r) = r else { continue };
            for iz in r[2].0..=r[2].1 {
                for iy in r[1].0..=r[1].1 {
                    let row = (iz * dims[1] + iy) * dims[0];
                    for ix in r[0].0..=r[0].1 {
                        let b = row + ix;
                        cells[cursor[b] as usize] = ti as u32;
                        cursor[b] += 1;
                    }
                }
            }
        }
        Self { lo, hi, pad, inv_step, dims, offsets, cells, overflow }
    }

    /// Locate `p` (local coordinates) in `vol`. Returns the smallest matching cell index, identical to [`locate`].
    pub(crate) fn locate(&self, vol: &VolumeMesh, p: DVec3) -> Option<(usize, [f64; 4])> {
        if self.dims[0] == 0 {
            return None;
        }
        for a in 0..3 {
            if !p[a].is_finite() || p[a] < self.lo[a] - self.pad[a] || p[a] > self.hi[a] + self.pad[a] {
                return None;
            }
        }
        let idx: [usize; 3] = std::array::from_fn(|a| {
            let d = self.dims[a];
            if d <= 1 || self.inv_step[a] == 0.0 {
                0
            } else {
                (((p[a] - self.lo[a]) * self.inv_step[a]).floor() as isize).clamp(0, d as isize - 1) as usize
            }
        });
        let b = (idx[2] * self.dims[1] + idx[1]) * self.dims[0] + idx[0];
        let bucket = &self.cells[self.offsets[b] as usize..self.offsets[b + 1] as usize];
        let check = |cell: usize| -> Option<[f64; 4]> {
            let ids = vol.tets.get(cell)?;
            let vertices = tet_vertices(vol, ids)?;
            if (0..3).any(|axis| outside(p[axis], tet_limits(&vertices, axis))) {
                return None;
            }
            containing_weights(p, vertices)
        };
        let mut best: Option<(usize, [f64; 4])> = None;
        for &c in bucket {
            let cell = c as usize;
            if let Some(w) = check(cell) {
                best = Some((cell, w));
                break;
            }
        }
        for &c in &self.overflow {
            let cell = c as usize;
            if best.is_some_and(|(bc, _)| cell >= bc) {
                break;
            }
            if let Some(w) = check(cell) {
                best = Some((cell, w));
                break;
            }
        }
        best
    }
}

/// All fields at a point of a volume, or `None` when the point is outside every cell.
pub fn probe_volume(vol: &VolumeMesh, point: [f64; 3]) -> Option<Probe> {
    let (cell, w) = locate(vol, local(vol.origin, point))?;
    let fields = fields_at(&vol.scalars, &vol.tets[cell], &w, vol.positions.len(), Some((cell, vol.tets.len())));
    Some(Probe { method: ProbeMethod::TetContainment, position: point, distance: 0.0, fields })
}

/// Closest point of triangle `abc` to `p` and its barycentric weights.
fn closest_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, [f64; 3]) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let sum = va + vb + vc;
    if sum == 0.0 || !sum.is_finite() {
        return (a, [1.0, 0.0, 0.0]); // degenerate triangle
    }
    let (v, w) = (vb / sum, vc / sum);
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

struct MeshPrimitive<'a> {
    ids: &'a [u32],
    cell: Option<usize>,
    vertices: [DVec3; 3],
}

impl MeshPrimitive<'_> {
    fn closest(&self, p: DVec3) -> (DVec3, [f64; 3]) {
        let [a, b, c] = self.vertices;
        if self.cell.is_some() {
            return closest_on_triangle(p, a, b, c);
        }
        let edge = b - a;
        let length2 = edge.length_squared();
        let t = if length2 > 0.0 { ((p - a).dot(edge) / length2).clamp(0.0, 1.0) } else { 0.0 };
        (a + edge * t, [1.0 - t, t, 0.0])
    }

    fn limits(&self, max_distance: f64) -> [[f64; 2]; 3] {
        let vertices = &self.vertices[..self.ids.len()];
        if vertices.iter().any(|v| !v.is_finite()) {
            return [[f64::NEG_INFINITY, f64::INFINITY]; 3];
        }
        std::array::from_fn(|axis| {
            let [lo, hi] = axis_limits(vertices, axis);
            // Allow round-off at the cutoff and keep the exact distance check for accepted hits.
            let pad = max_distance + 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
            [lo - pad, hi + pad]
        })
    }
}

fn mesh_primitives(mesh: &MeshData) -> impl Iterator<Item = MeshPrimitive<'_>> {
    let triangles = mesh.indices.as_chunks::<3>().0.iter().enumerate().map(|(cell, ids)| (&ids[..], Some(cell)));
    let segments = mesh.lines.as_chunks::<2>().0.iter().map(|ids| (&ids[..], None));
    triangles.chain(segments).filter_map(|(ids, cell)| {
        let mut vertices = [DVec3::ZERO; 3];
        for (vertex, &id) in vertices.iter_mut().zip(ids) {
            *vertex = pos(mesh.positions.get(id as usize)?);
        }
        Some(MeshPrimitive { ids, cell, vertices })
    })
}

/// All available fields at the closest point on a triangle or line segment.
pub fn probe_mesh(mesh: &MeshData, point: [f64; 3]) -> Option<Probe> {
    let p = local(mesh.origin, point);
    let mut distance2 = f64::INFINITY;
    let mut nearest = None;
    for primitive in mesh_primitives(mesh) {
        let (q, weights) = primitive.closest(p);
        let d = (q - p).length_squared();
        if d < distance2 {
            distance2 = d;
            nearest = Some((primitive, q, weights));
        }
    }
    let (primitive, q, weights) = nearest?;
    let method = if primitive.cell.is_some() { ProbeMethod::ClosestTriangle } else { ProbeMethod::ClosestSegment };
    let fields = fields_at(
        &mesh.scalars,
        primitive.ids,
        &weights[..primitive.ids.len()],
        mesh.positions.len(),
        primitive.cell.map(|cell| (cell, mesh.triangle_count())),
    );
    let position = (q + DVec3::from(mesh.origin)).to_array();
    Some(Probe { method, position, distance: distance2.sqrt(), fields })
}

fn line_points(a: [f64; 3], b: [f64; 3], samples: usize) -> Result<Vec<(f64, [f64; 3])>, String> {
    if samples < 2 {
        return Err("samples must be at least 2".into());
    }
    if a.iter().chain(&b).any(|v| !v.is_finite()) {
        return Err("a and b must be finite".into());
    }
    Ok((0..samples)
        .map(|i| {
            let t = i as f64 / (samples - 1) as f64;
            (t, [0, 1, 2].map(|k| a[k] + t * (b[k] - a[k])))
        })
        .collect())
}

#[cfg(test)]
fn plot_value(p: &Probe) -> Option<f32> {
    p.fields.iter().find(|f| f.location == ScalarLocation::Point).or(p.fields.first()).map(FieldValue::scalar)
}

fn plot_array<'a>(arrays: &'a [ScalarArray], name: &str, points: usize, cells: usize) -> Option<&'a ScalarArray> {
    arrays
        .iter()
        .filter(|array| array.name == name)
        .filter(|array| {
            let tuples = array.values.len() / array.components.max(1) as usize;
            tuples
                == match array.location {
                    ScalarLocation::Point => points,
                    ScalarLocation::Cell => cells,
                }
        })
        .min_by_key(|array| array.location == ScalarLocation::Cell)
}

fn axis_limits(positions: &[DVec3], axis: usize) -> [f64; 2] {
    positions.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], p| [lo.min(p[axis]), hi.max(p[axis])])
}

/// A single set of world-space samples and the corresponding local coordinates used to query primitives.
struct SampledLine {
    plot: Vec<LineSample>,
    points: Vec<DVec3>,
    limits: [[f64; 2]; 3],
    descending: [Option<bool>; 3],
}

impl SampledLine {
    fn new(origin: [f64; 3], a: [f64; 3], b: [f64; 3], count: usize, distance: f64) -> Result<Self, String> {
        let plot: Vec<_> = line_points(a, b, count)?
            .into_iter()
            .map(|(t, point)| LineSample { t, point, value: None, inside: false, distance })
            .collect();
        let points: Vec<_> = plot.iter().map(|sample| local(origin, sample.point)).collect();
        let limits = std::array::from_fn(|axis| axis_limits(&points, axis));
        let descending = std::array::from_fn(|axis| {
            let reverse = points[0][axis] > points[points.len() - 1][axis];
            points
                .windows(2)
                .all(|p| if reverse { p[0][axis] >= p[1][axis] } else { p[0][axis] <= p[1][axis] })
                .then_some(reverse)
        });
        Ok(Self { plot, points, limits, descending })
    }

    /// Narrow a primitive's sample range using axes whose sample coordinates are monotonic.
    fn candidates(&self, limits: [[f64; 2]; 3]) -> Range<usize> {
        if (0..3).any(|axis| self.limits[axis][1] < limits[axis][0] || self.limits[axis][0] > limits[axis][1]) {
            return 0..0;
        }
        let mut candidates = 0..self.points.len();
        for (axis, direction) in self.descending.into_iter().enumerate() {
            let Some(reverse) = direction else { continue };
            let [lo, hi] = limits[axis];
            if lo.is_nan() || hi.is_nan() {
                continue;
            }
            let span = &self.points[candidates.clone()];
            let skip = span.partition_point(|p| if reverse { p[axis] > hi } else { p[axis] < lo });
            let count = span[skip..].partition_point(|p| if reverse { p[axis] >= lo } else { p[axis] <= hi });
            candidates.start += skip;
            candidates.end = candidates.start + count;
            if candidates.is_empty() {
                break;
            }
        }
        candidates
    }
}

/// Samples of array `field` at `samples` evenly spaced points from `a` to `b` (both included). Points outside the
/// volume have `inside: false` and no value. Vector arrays are plotted by magnitude.
pub fn line_plot_volume(
    vol: &VolumeMesh,
    a: [f64; 3],
    b: [f64; 3],
    samples: usize,
    field: &str,
) -> Result<Vec<LineSample>, String> {
    if !vol.scalars.iter().any(|s| s.name == field) {
        return Err(format!("volume '{}' has no array '{field}'", vol.name));
    }
    let mut line = SampledLine::new(vol.origin, a, b, samples, 0.0)?;
    let array = plot_array(&vol.scalars, field, vol.positions.len(), vol.tets.len());
    if vol.tets.len() >= 64 {
        let grid = TetGrid::new(vol);
        for (&p, hit) in line.points.iter().zip(&mut line.plot) {
            if let Some((cell, weights)) = grid.locate(vol, p) {
                hit.inside = true;
                hit.value = array.and_then(|a| {
                    sample_scalar(a, &vol.tets[cell], &weights, vol.positions.len(), Some((cell, vol.tets.len())))
                });
            }
        }
        return Ok(line.plot);
    }
    // Visit cells in probe order so a sample on a shared face keeps the first match.
    let mut remaining = samples;
    for (cell, ids) in vol.tets.iter().enumerate() {
        let Some(vertices) = tet_vertices(vol, ids) else { break };
        let limits = std::array::from_fn(|axis| tet_limits(&vertices, axis));
        let range = line.candidates(limits);
        for (&p, hit) in line.points[range.clone()].iter().zip(&mut line.plot[range]) {
            if hit.inside || (0..3).any(|axis| outside(p[axis], limits[axis])) {
                continue;
            }
            if let Some(weights) = containing_weights(p, vertices) {
                hit.inside = true;
                hit.value = array
                    .and_then(|a| sample_scalar(a, ids, &weights, vol.positions.len(), Some((cell, vol.tets.len()))));
                remaining -= 1;
            }
        }
        if remaining == 0 {
            break;
        }
    }
    Ok(line.plot)
}

/// As [`line_plot_volume`] for a mesh. A sample is `inside` when a triangle or line segment is within
/// `max_distance`.
pub fn line_plot_mesh(
    mesh: &MeshData,
    a: [f64; 3],
    b: [f64; 3],
    samples: usize,
    field: &str,
    max_distance: f64,
) -> Result<Vec<LineSample>, String> {
    if !mesh.scalars.iter().any(|s| s.name == field) {
        return Err(format!("mesh '{}' has no array '{field}'", mesh.name));
    }
    let mut line = SampledLine::new(mesh.origin, a, b, samples, f64::INFINITY)?;
    let array = plot_array(&mesh.scalars, field, mesh.positions.len(), mesh.triangle_count());
    if max_distance >= 0.0 {
        // Triangles are visited before segments. Equal distances keep the earlier primitive.
        for primitive in mesh_primitives(mesh) {
            let limits = primitive.limits(max_distance);
            let range = line.candidates(limits);
            for (&p, hit) in line.points[range.clone()].iter().zip(&mut line.plot[range]) {
                if (0..3).any(|axis| outside(p[axis], limits[axis])) {
                    continue;
                }
                let (q, weights) = primitive.closest(p);
                let distance2 = (q - p).length_squared();
                if distance2 < hit.distance {
                    hit.distance = distance2;
                    hit.value = array.and_then(|a| {
                        sample_scalar(
                            a,
                            primitive.ids,
                            &weights[..primitive.ids.len()],
                            mesh.positions.len(),
                            primitive.cell.map(|cell| (cell, mesh.triangle_count())),
                        )
                    });
                }
            }
        }
    }
    for hit in &mut line.plot {
        let distance = hit.distance.sqrt();
        hit.inside = distance.is_finite() && distance <= max_distance;
        if hit.inside {
            hit.distance = distance;
        } else {
            hit.distance = f64::NAN;
            hit.value = None;
        }
    }
    Ok(line.plot)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(p: [f64; 3]) -> f64 {
        p[0] + 2.0 * p[1] + 3.0 * p[2]
    }

    /// A unit cube of six tetrahedra, shifted by `origin`, with point field `f = x + 2y + 3z` (in world
    /// coordinates), a vector field `u = (x, y, z)` and a cell field `id`.
    fn cube(origin: [f64; 3]) -> VolumeMesh {
        let mut v = VolumeMesh { name: "cube".into(), origin, ..Default::default() };
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..2 {
                    v.positions.push([i as f32, j as f32, k as f32]);
                }
            }
        }
        let n = v.add_cell(12, &[0, 1, 3, 2, 4, 5, 7, 6]).unwrap();
        let world = |p: &[f32; 3]| [0, 1, 2].map(|k| origin[k] + f64::from(p[k]));
        v.scalars.push(ScalarArray {
            name: "f".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: v.positions.iter().map(|p| linear(world(p)) as f32).collect(),
            units: Some("Pa".into()),
        });
        v.scalars.push(ScalarArray {
            name: "u".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: v.positions.iter().flat_map(|p| world(p).map(|x| x as f32)).collect(),
            units: None,
        });
        v.scalars.push(ScalarArray {
            name: "id".into(),
            location: ScalarLocation::Cell,
            components: 1,
            values: (0..n).map(|i| i as f32).collect(),
            units: None,
        });
        v
    }

    fn get<'a>(p: &'a Probe, name: &str) -> &'a FieldValue {
        p.fields.iter().find(|f| f.name == name).unwrap()
    }

    #[test]
    fn volume_probe_reproduces_a_linear_field() {
        for origin in [[0.0; 3], [100.0, -50.0, 7.0]] {
            let v = cube(origin);
            for q in
                [[0.1, 0.2, 0.3], [0.9, 0.5, 0.05], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, 0.9, 0.7]]
            {
                let w = [0, 1, 2].map(|k| origin[k] + q[k]);
                let p = probe_volume(&v, w).unwrap_or_else(|| panic!("{q:?} should be inside"));
                assert_eq!(p.method, ProbeMethod::TetContainment);
                assert_eq!(p.distance, 0.0);
                assert!((f64::from(get(&p, "f").values[0]) - linear(w)).abs() < 1e-4, "{q:?}");
                for (got, want) in get(&p, "u").values.iter().zip(w) {
                    assert!((f64::from(*got) - want).abs() < 1e-4);
                }
                assert_eq!(get(&p, "f").units.as_deref(), Some("Pa"));
                assert_eq!(p.fields.len(), 3);
            }
            assert!(probe_volume(&v, [origin[0] + 1.5, origin[1], origin[2]]).is_none());
            assert!(probe_volume(&v, [origin[0] - 0.01, origin[1] + 0.5, origin[2] + 0.5]).is_none());
        }
    }

    #[test]
    fn volume_probe_reads_cell_arrays_from_the_containing_cell() {
        let v = cube([0.0; 3]);
        let a = probe_volume(&v, [0.1, 0.2, 0.3]).unwrap();
        let id = get(&a, "id").values[0];
        assert!((0.0..6.0).contains(&id) && id.fract() == 0.0);
        assert_eq!(get(&a, "id").location, ScalarLocation::Cell);
        // two points in different cells of the 0-6 diagonal decomposition read different cells
        let b = probe_volume(&v, [0.9, 0.1, 0.5]).unwrap();
        assert_ne!(get(&b, "id").values[0], id);
    }

    fn tri() -> MeshData {
        let mut m = MeshData {
            name: "tri".into(),
            origin: [10.0, 0.0, 0.0],
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        m.scalars.push(ScalarArray {
            name: "f".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: vec![0.0, 2.0, 4.0], // f = x + 2y in local coordinates
            units: None,
        });
        m.scalars.push(ScalarArray {
            name: "c".into(),
            location: ScalarLocation::Cell,
            components: 1,
            values: vec![7.0],
            units: None,
        });
        m
    }

    #[test]
    fn surface_probe_uses_the_closest_point() {
        let m = tri();
        // above the face: distance is the height, value is the linear field at the foot point
        let p = probe_mesh(&m, [10.5, 0.25, 1.5]).unwrap();
        assert_eq!(p.method, ProbeMethod::ClosestTriangle);
        assert!((p.distance - 1.5).abs() < 1e-9);
        assert!(
            (p.position[0] - 10.5).abs() < 1e-9 && (p.position[1] - 0.25).abs() < 1e-9 && p.position[2].abs() < 1e-9
        );
        assert!((f64::from(get(&p, "f").values[0]) - 1.0).abs() < 1e-6);
        assert_eq!(get(&p, "c").values, vec![7.0]);
        // beyond the hypotenuse: clamps to the edge, value still linear there
        let p = probe_mesh(&m, [10.0 + 2.0, 2.0, 0.0]).unwrap();
        assert!((p.distance - 2.0f64.sqrt()).abs() < 1e-9);
        assert!((p.position[0] - 11.0).abs() < 1e-9 && (p.position[1] - 1.0).abs() < 1e-9);
        assert!((f64::from(get(&p, "f").values[0]) - 3.0).abs() < 1e-6);
        // past a corner
        let p = probe_mesh(&m, [10.0 - 1.0, -1.0, 0.0]).unwrap();
        assert!((p.distance - 2.0f64.sqrt()).abs() < 1e-9);
        assert_eq!(get(&p, "f").values, vec![0.0]);
        assert!(probe_mesh(&MeshData::default(), [0.0; 3]).is_none());
    }

    #[test]
    fn segment_probe_and_line_plot_interpolate_point_fields() {
        let mesh = MeshData {
            name: "boundary".into(),
            origin: [10.0, 0.0, 0.0],
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0]],
            lines: vec![99, 0, 0, 1, 1, 2],
            scalars: vec![ScalarArray {
                name: "p".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vec![0.0, 2.0, 6.0],
                units: Some("Pa".into()),
            }],
            ..Default::default()
        };
        let hit = probe_mesh(&mesh, [11.5, 1.5, 0.0]).unwrap();
        assert_eq!(hit.method, ProbeMethod::ClosestSegment);
        assert_eq!(hit.position, [12.0, 1.5, 0.0]);
        assert_eq!(hit.distance, 0.5);
        assert_eq!(get(&hit, "p").values, [5.0]);
        assert_eq!(get(&hit, "p").units.as_deref(), Some("Pa"));
        let end = probe_mesh(&mesh, [13.0, 3.0, 0.0]).unwrap();
        assert_eq!(end.position, [12.0, 2.0, 0.0]);
        assert_eq!(get(&end, "p").values, [6.0]);
        let plot = line_plot_mesh(&mesh, [9.0, -0.125, 0.0], [12.0, -0.125, 0.0], 4, "p", 0.25).unwrap();
        assert!(!plot[0].inside);
        assert_eq!(plot.iter().map(|s| s.value).collect::<Vec<_>>(), [None, Some(0.0), Some(1.0), Some(2.0)]);
    }

    #[test]
    fn mixed_mesh_keeps_triangle_cells_and_probes_closer_lines() {
        let mut mesh = tri();
        mesh.positions.extend([[3.0, 0.0, 0.0], [3.0, 2.0, 0.0]]);
        mesh.lines = vec![0, 1, 3, 4];
        mesh.scalars[0].values.extend([3.0, 7.0]);
        let tie = probe_mesh(&mesh, [11.0, 0.0, 1.0]).unwrap();
        assert_eq!(tie.method, ProbeMethod::ClosestTriangle);
        assert_eq!(get(&tie, "c").values, [7.0]);
        let wire = probe_mesh(&mesh, [13.0, 1.0, 0.25]).unwrap();
        assert_eq!(wire.method, ProbeMethod::ClosestSegment);
        assert_eq!(wire.distance, 0.25);
        assert_eq!(get(&wire, "f").values, [5.0]);
        assert_eq!(wire.fields.len(), 1);
    }

    #[test]
    fn line_plot_of_a_linear_field_is_linear_and_marks_outside_points() {
        let v = cube([0.0; 3]);
        let a = [0.0, 0.0, 0.0];
        let b = [2.0, 0.0, 0.0]; // leaves the cube at x = 1
        let s = line_plot_volume(&v, a, b, 5, "f").unwrap();
        assert_eq!(s.len(), 5);
        assert_eq!(s.iter().map(|x| x.t).collect::<Vec<_>>(), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        let inside: Vec<bool> = s.iter().map(|x| x.inside).collect();
        assert_eq!(inside, vec![true, true, true, false, false]);
        for x in &s[..3] {
            assert!((f64::from(x.value.unwrap()) - linear(x.point)).abs() < 1e-5);
        }
        assert!(s[3].value.is_none() && s[4].value.is_none());
        // a diagonal segment inside the cube: values are linear in t
        let s = line_plot_volume(&v, [0.1, 0.1, 0.1], [0.9, 0.8, 0.7], 9, "f").unwrap();
        assert!(s.iter().all(|x| x.inside));
        let step = f64::from(s[1].value.unwrap() - s[0].value.unwrap());
        for w in s.windows(2) {
            assert!((f64::from(w[1].value.unwrap() - w[0].value.unwrap()) - step).abs() < 1e-5);
        }
        // a vector field is plotted by magnitude
        let s = line_plot_volume(&v, [0.5, 0.0, 0.0], [0.5, 0.0, 0.0], 2, "u").unwrap();
        assert!((s[0].value.unwrap() - 0.5).abs() < 1e-6);
        assert!(line_plot_volume(&v, a, b, 5, "nope").is_err());
        assert!(line_plot_volume(&v, a, b, 1, "f").is_err());
    }

    #[test]
    fn volume_line_plot_matches_point_probes_at_cell_boundaries() {
        for origin in [[0.0; 3], [1e8, -2e8, 1e8]] {
            let mut volume = cube(origin);
            volume.scalars.insert(
                0,
                ScalarArray {
                    name: "f".into(),
                    location: ScalarLocation::Cell,
                    components: 1,
                    values: vec![99.0; volume.tets.len()],
                    units: None,
                },
            );
            // Include tied cells on the cube diagonal, paths that leave the mesh, and a repeated point.
            for (a, b) in [
                ([0.0; 3], [1.0; 3]),
                ([-0.25, 0.5, 0.5], [1.25, 0.5, 0.5]),
                ([1.0, 0.0, 0.75], [0.0, 1.0, 0.25]),
                ([0.5; 3], [0.5; 3]),
            ] {
                let (a, b) = (std::array::from_fn(|i| a[i] + origin[i]), std::array::from_fn(|i| b[i] + origin[i]));
                for (start, end) in [(a, b), (b, a)] {
                    for field in ["id", "f", "u"] {
                        for sample in line_plot_volume(&volume, start, end, 33, field).unwrap() {
                            let probe = probe_volume(&volume, sample.point).map(|mut probe| {
                                probe.fields.retain(|value| value.name == field);
                                probe
                            });
                            assert_eq!(sample.inside, probe.is_some(), "{sample:?}");
                            assert_eq!(sample.value, probe.as_ref().and_then(plot_value), "{field} {sample:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn surface_line_plot_matches_single_probes_with_ties_and_distance_cutoffs() {
        let mut mesh = MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.25, 0.0], [2.0, 0.25, 0.0]],
            indices: vec![0, 1, 2, 0, 1, 2, 3, 4, 3, 0, 0, u32::MAX],
            lines: vec![0, 1, 3, 4, 3, 3, u32::MAX, 0],
            scalars: vec![
                ScalarArray {
                    name: "f".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![0., 1., 2., 3., 4.],
                    units: None,
                },
                ScalarArray {
                    name: "id".into(),
                    location: ScalarLocation::Cell,
                    components: 1,
                    values: vec![11., 12., 13., 14.],
                    units: None,
                },
            ],
            ..Default::default()
        };
        for origin in [[0.0; 3], [1e7, -2e7, 3e7]] {
            mesh.origin = origin;
            for (a, b, tolerance) in [
                ([-0.25, 0.0, 0.0], [1.25, 0.0, 0.0], 0.0),
                ([2.25, 0.25, 0.0625], [-0.25, 0.25, 0.0625], 0.0625),
                ([0.5, 0.25, 1.0], [0.5, 0.25, -1.0], f64::INFINITY),
            ] {
                let a = std::array::from_fn(|i| a[i] + origin[i]);
                let b = std::array::from_fn(|i| b[i] + origin[i]);
                for field in ["f", "id"] {
                    for sample in line_plot_mesh(&mesh, a, b, 33, field, tolerance).unwrap() {
                        let mut expected = probe_mesh(&mesh, sample.point).filter(|p| p.distance <= tolerance);
                        if let Some(probe) = expected.as_mut() {
                            probe.fields.retain(|value| value.name == field);
                        }
                        assert_eq!(sample.inside, expected.is_some(), "{sample:?}");
                        if let Some(probe) = expected {
                            assert_eq!(sample.distance, probe.distance);
                            assert_eq!(sample.value, plot_value(&probe));
                        } else {
                            assert!(sample.distance.is_nan() && sample.value.is_none());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn line_plot_on_a_surface_uses_a_distance_tolerance() {
        let m = tri();
        let s = line_plot_mesh(&m, [10.0, 0.0, 1.0], [10.0, 0.0, -1.0], 3, "f", 1e-6).unwrap();
        assert_eq!(s.iter().map(|x| x.inside).collect::<Vec<_>>(), vec![false, true, false]);
        let s = line_plot_mesh(&m, [10.0, 0.0, 1.0], [12.0, 0.0, 1.0], 3, "f", 1.5).unwrap();
        assert!(s.iter().all(|x| x.inside));
        assert!((f64::from(s[2].value.unwrap()) - 2.0).abs() < 1e-6);
    }

    #[test]
    fn tet_grid_matches_linear_locate_across_grid_mesh() {
        // 6x6x6 hexahedral grid -> 1296 tetrahedra (exercises the TetGrid path in line_plot_volume too).
        let n = 6usize;
        let mut vol = VolumeMesh { name: "grid6".into(), origin: [10.0, -5.0, 2.0], ..Default::default() };
        for k in 0..=n {
            for j in 0..=n {
                for i in 0..=n {
                    vol.positions.push([i as f32 / n as f32, j as f32 / n as f32, k as f32 / n as f32]);
                }
            }
        }
        let idx = |i: usize, j: usize, k: usize| ((k * (n + 1) + j) * (n + 1) + i) as u32;
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let h = [
                        idx(i, j, k),
                        idx(i + 1, j, k),
                        idx(i + 1, j + 1, k),
                        idx(i, j + 1, k),
                        idx(i, j, k + 1),
                        idx(i + 1, j, k + 1),
                        idx(i + 1, j + 1, k + 1),
                        idx(i, j + 1, k + 1),
                    ];
                    assert_eq!(vol.add_cell(12, &h), Some(6));
                }
            }
        }
        let fvals: Vec<f32> = vol.positions.iter().map(|p| p[0] + 2.0 * p[1] + 3.0 * p[2]).collect();
        vol.scalars.push(ScalarArray {
            name: "f".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: fvals,
            units: None,
        });
        let grid = TetGrid::new(&vol);
        // Deterministic sweep including interior, shared faces, vertices, and outside points.
        for kz in -1..=7 {
            for jy in -1..=7 {
                for ix in -1..=7 {
                    let p = DVec3::new(ix as f64 / 6.0, jy as f64 / 6.0, kz as f64 / 6.0);
                    let expected = locate(&vol, p);
                    let got = grid.locate(&vol, p);
                    assert_eq!(got.map(|(c, _)| c), expected.map(|(c, _)| c), "cell mismatch at {p:?}");
                    if let (Some((_, wg)), Some((_, we))) = (got, expected) {
                        for k in 0..4 {
                            assert!((wg[k] - we[k]).abs() < 1e-12, "weight mismatch at {p:?}");
                        }
                    }
                }
            }
        }
        // line_plot_volume uses TetGrid for >= 64 tets: verify exact linear field reproduction + outside samples.
        let o = vol.origin;
        let samples = line_plot_volume(
            &vol,
            [o[0] - 0.25, o[1] + 0.5, o[2] + 0.5],
            [o[0] + 1.25, o[1] + 0.5, o[2] + 0.5],
            31,
            "f",
        )
        .unwrap();
        assert!(!samples[0].inside && !samples[30].inside);
        for s in &samples {
            if s.inside {
                let lx = s.point[0] - o[0];
                let ly = s.point[1] - o[1];
                let lz = s.point[2] - o[2];
                let exact = lx + 2.0 * ly + 3.0 * lz;
                assert!((f64::from(s.value.unwrap()) - exact).abs() < 1e-5);
            }
        }
    }
}
