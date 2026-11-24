//! Probes and line plots: the value of every field (or one field) at a point, and along a segment.
//!
//! A volume is searched for the tetrahedron containing the point (a linear scan with a cheap bounding-box reject)
//! and point arrays are interpolated with its barycentric coordinates, so a linear field is reproduced exactly. Cell
//! arrays give the containing cell's value. Points outside every tetrahedron have no value.
//!
//! A surface mesh has no inside, so the closest point on the closest triangle is used instead and point arrays are
//! interpolated on that triangle; the distance from the query point to it is reported. When two triangles are
//! equally close (the point projects onto a shared edge or vertex) the first in index order wins.
//!
//! Points are in the source's own coordinates including its `origin`, as for the slice and clip passes.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::volume::VolumeMesh;
use glam::{DMat3, DVec3};

/// How a probe found its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeMethod {
    /// Barycentric interpolation in the tetrahedron containing the point.
    TetContainment,
    /// Barycentric interpolation at the closest point of the closest triangle.
    ClosestTriangle,
}

impl ProbeMethod {
    pub fn name(self) -> &'static str {
        match self {
            ProbeMethod::TetContainment => "tet_containment",
            ProbeMethod::ClosestTriangle => "closest_triangle",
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
    /// The point the values were taken at: the query point for a volume, the closest surface point for a mesh.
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

/// Value of `a` at a location given by corner ids and weights (point arrays) or a cell index (cell arrays).
fn sample(a: &ScalarArray, ids: &[u32], weights: &[f64], cell: usize, n_points: usize, n_cells: usize) -> Option<FieldValue> {
    let n = a.components.max(1) as usize;
    let tuples = a.values.len() / n;
    let values = match a.location {
        ScalarLocation::Point => {
            if tuples != n_points {
                return None;
            }
            (0..n)
                .map(|c| {
                    ids.iter().zip(weights).map(|(&i, w)| w * f64::from(a.values[i as usize * n + c])).sum::<f64>() as f32
                })
                .collect()
        }
        ScalarLocation::Cell => {
            if tuples != n_cells {
                return None;
            }
            a.values[cell * n..(cell + 1) * n].to_vec()
        }
    };
    Some(FieldValue { name: a.name.clone(), location: a.location, components: a.components, units: a.units.clone(), values })
}

fn fields_at(
    arrays: &[ScalarArray],
    only: Option<&str>,
    ids: &[u32],
    weights: &[f64],
    cell: usize,
    n_points: usize,
    n_cells: usize,
) -> Vec<FieldValue> {
    arrays
        .iter()
        .filter(|a| only.is_none_or(|n| a.name == n))
        .filter_map(|a| sample(a, ids, weights, cell, n_points, n_cells))
        .collect()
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

/// Find the tetrahedron containing a point (local coordinates): `(cell, corner weights)`.
pub(crate) fn locate(vol: &VolumeMesh, p: DVec3) -> Option<(usize, [f64; 4])> {
    const TOL: f64 = 1e-9;
    'cells: for (ci, t) in vol.tets.iter().enumerate() {
        let mut v = [DVec3::ZERO; 4];
        for (k, &i) in t.iter().enumerate() {
            v[k] = pos(vol.positions.get(i as usize)?);
        }
        // bounding-box reject
        for axis in 0..3 {
            let lo = v.iter().map(|q| q[axis]).fold(f64::INFINITY, f64::min);
            let hi = v.iter().map(|q| q[axis]).fold(f64::NEG_INFINITY, f64::max);
            let pad = TOL * (hi - lo).abs().max(1e-12);
            if p[axis] < lo - pad || p[axis] > hi + pad {
                continue 'cells;
            }
        }
        if let Some(w) = tet_bary(p, v) {
            if w.iter().all(|&x| x >= -TOL) {
                return Some((ci, w));
            }
        }
    }
    None
}

/// All fields at a point of a volume, or `None` when the point is outside every cell.
pub fn probe_volume(vol: &VolumeMesh, point: [f64; 3]) -> Option<Probe> {
    probe_volume_fields(vol, point, None)
}

fn probe_volume_fields(vol: &VolumeMesh, point: [f64; 3], only: Option<&str>) -> Option<Probe> {
    let (cell, w) = locate(vol, local(vol.origin, point))?;
    let fields = fields_at(&vol.scalars, only, &vol.tets[cell], &w, cell, vol.positions.len(), vol.tets.len());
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

/// All fields at the point of a surface mesh closest to `point`, or `None` when the mesh has no triangles.
pub fn probe_mesh(mesh: &MeshData, point: [f64; 3]) -> Option<Probe> {
    probe_mesh_fields(mesh, point, None)
}

fn probe_mesh_fields(mesh: &MeshData, point: [f64; 3], only: Option<&str>) -> Option<Probe> {
    let p = local(mesh.origin, point);
    let mut best: Option<(f64, usize, DVec3, [f64; 3])> = None;
    for (ci, t) in mesh.indices.chunks_exact(3).enumerate() {
        let (Some(a), Some(b), Some(c)) =
            (mesh.positions.get(t[0] as usize), mesh.positions.get(t[1] as usize), mesh.positions.get(t[2] as usize))
        else {
            continue;
        };
        let (q, w) = closest_on_triangle(p, pos(a), pos(b), pos(c));
        let d = (q - p).length_squared();
        if d.is_finite() && best.as_ref().is_none_or(|(bd, ..)| d < *bd) {
            best = Some((d, ci, q, w));
        }
    }
    let (d2, cell, q, w) = best?;
    let ids = &mesh.indices[cell * 3..cell * 3 + 3];
    let fields = fields_at(&mesh.scalars, only, ids, &w, cell, mesh.positions.len(), mesh.triangle_count());
    let world = q + DVec3::from(mesh.origin);
    Some(Probe { method: ProbeMethod::ClosestTriangle, position: world.to_array(), distance: d2.sqrt(), fields })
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

fn plot_value(p: &Probe) -> Option<f32> {
    // a point array wins over a cell array of the same name
    p.fields.iter().find(|f| f.location == ScalarLocation::Point).or(p.fields.first()).map(FieldValue::scalar)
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
    Ok(line_points(a, b, samples)?
        .into_iter()
        .map(|(t, point)| {
            let probe = probe_volume_fields(vol, point, Some(field));
            let value = probe.as_ref().and_then(plot_value);
            LineSample { t, point, value, inside: probe.is_some(), distance: 0.0 }
        })
        .collect())
}

/// As [`line_plot_volume`] for a surface mesh: a sample is `inside` when the closest surface point is within
/// `max_distance` of it.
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
    Ok(line_points(a, b, samples)?
        .into_iter()
        .map(|(t, point)| {
            let probe = probe_mesh_fields(mesh, point, Some(field)).filter(|p| p.distance <= max_distance);
            let value = probe.as_ref().and_then(plot_value);
            let distance = probe.as_ref().map_or(f64::NAN, |p| p.distance);
            LineSample { t, point, value, inside: probe.is_some(), distance }
        })
        .collect())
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
            for q in [[0.1, 0.2, 0.3], [0.9, 0.5, 0.05], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, 0.9, 0.7]] {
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
        assert!((p.position[0] - 10.5).abs() < 1e-9 && (p.position[1] - 0.25).abs() < 1e-9 && p.position[2].abs() < 1e-9);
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
    fn line_plot_on_a_surface_uses_a_distance_tolerance() {
        let m = tri();
        let s = line_plot_mesh(&m, [10.0, 0.0, 1.0], [10.0, 0.0, -1.0], 3, "f", 1e-6).unwrap();
        assert_eq!(s.iter().map(|x| x.inside).collect::<Vec<_>>(), vec![false, true, false]);
        let s = line_plot_mesh(&m, [10.0, 0.0, 1.0], [12.0, 0.0, 1.0], 3, "f", 1.5).unwrap();
        assert!(s.iter().all(|x| x.inside));
        assert!((f64::from(s[2].value.unwrap()) - 2.0).abs() < 1e-6);
    }
}
