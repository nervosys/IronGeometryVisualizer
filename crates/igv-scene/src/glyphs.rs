//! Vector glyphs: arrows (a cone on a cylinder, six segments) placed at the points or cell centres of a mesh or a
//! volume, pointing along a vector array and sized by its magnitude. The result is one ordinary [`MeshData`] with a
//! per-vertex magnitude array, so the usual colouring, export and agent tools apply to it.
//!
//! Sizing: an arrow's length is `magnitude * scale`. With no explicit `scale`, the longest arrow is 5% of the source
//! bounds diagonal (times `relative_scale`). When more than `max_count` arrows qualify, `max_count` of them are kept
//! at an even, deterministic stride. Zero, non-finite and missing vectors get no arrow.
//! Arrows are built in the source's own coordinates, so they share its `origin`.
//!
//! Each glyph ends with its base centre and then its tip, so the tip is the last vertex of the glyph.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::volume::VolumeMesh;
use glam::{Quat, Vec3};

/// Fraction of the bounds diagonal taken by the longest arrow when no scale is given.
pub const DEFAULT_LENGTH_FRACTION: f64 = 0.05;
const SEGMENTS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlyphShape {
    /// A cone on a cylinder.
    #[default]
    Arrow,
    /// A cone alone.
    Cone,
}

impl GlyphShape {
    pub fn parse(s: &str) -> Option<GlyphShape> {
        match s {
            "arrow" => Some(GlyphShape::Arrow),
            "cone" => Some(GlyphShape::Cone),
            _ => None,
        }
    }

    /// Vertices per glyph.
    pub fn vertex_count(self) -> usize {
        match self {
            GlyphShape::Arrow => 3 * SEGMENTS + 2,
            GlyphShape::Cone => SEGMENTS + 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphOptions {
    /// Arrow length per unit of vector magnitude, in source units. `None`: the longest arrow is 5% of the bounds
    /// diagonal.
    pub scale: Option<f64>,
    /// Multiplier on the automatic scale (ignored when `scale` is given).
    pub relative_scale: f64,
    /// At most this many arrows (at least 1).
    pub max_count: usize,
    pub shape: GlyphShape,
}

impl Default for GlyphOptions {
    fn default() -> Self {
        GlyphOptions { scale: None, relative_scale: 1.0, max_count: 2000, shape: GlyphShape::Arrow }
    }
}

struct Site {
    pos: [f32; 3],
    v: [f32; 3],
}

/// Read a tuple of a 2- or 3-component array as a 3-vector (a missing third component is 0).
fn tuple3(a: &ScalarArray, i: usize) -> Option<[f32; 3]> {
    let n = a.components as usize;
    let t = a.values.get(i * n..(i + 1) * n)?;
    Some([t[0], t[1], if n > 2 { t[2] } else { 0.0 }])
}

fn centroid(pos: &[[f32; 3]], ids: &[u32]) -> Option<[f32; 3]> {
    let mut c = [0.0f32; 3];
    for &i in ids {
        let p = pos.get(i as usize)?;
        for k in 0..3 {
            c[k] += p[k];
        }
    }
    let n = ids.len() as f32;
    Some([c[0] / n, c[1] / n, c[2] / n])
}

/// Sites of a vector array: points for a point array, cell centroids for a cell array (`cells` yields each cell's
/// vertex ids in order).
fn sites_for(
    a: &ScalarArray,
    positions: &[[f32; 3]],
    cell_count: usize,
    cells: &mut dyn Iterator<Item = Vec<u32>>,
) -> Result<Vec<Site>, String> {
    if a.components != 2 && a.components != 3 {
        return Err(format!("array '{}' has {} components; glyphs need a vector of 2 or 3", a.name, a.components));
    }
    let tuples = a.values.len() / a.components as usize;
    let mut out = Vec::new();
    match a.location {
        ScalarLocation::Point => {
            if tuples != positions.len() {
                return Err(format!("array '{}' does not have one tuple per point", a.name));
            }
            for (i, p) in positions.iter().enumerate() {
                if let Some(v) = tuple3(a, i) {
                    out.push(Site { pos: *p, v });
                }
            }
        }
        ScalarLocation::Cell => {
            if tuples != cell_count {
                return Err(format!("array '{}' does not have one tuple per cell", a.name));
            }
            for (i, ids) in cells.enumerate() {
                if let (Some(c), Some(v)) = (centroid(positions, &ids), tuple3(a, i)) {
                    out.push(Site { pos: c, v });
                }
            }
        }
    }
    Ok(out)
}

fn magnitude(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Arrows for a vector array of a surface mesh: at the points for a point array, at triangle centroids for a cell
/// array.
pub fn glyphs_mesh(mesh: &MeshData, field: &str, opts: &GlyphOptions) -> Result<MeshData, String> {
    let a = mesh
        .scalars
        .iter()
        .find(|a| a.name == field)
        .ok_or_else(|| format!("mesh '{}' has no array '{field}'", mesh.name))?;
    let mut cells = mesh.indices.chunks_exact(3).map(<[u32]>::to_vec);
    let sites = sites_for(a, &mesh.positions, mesh.triangle_count(), &mut cells)?;
    Ok(build(
        format!("{} glyphs", mesh.name),
        mesh.origin,
        mesh.bounds().diagonal(),
        sites,
        field,
        a.units.clone(),
        opts,
    ))
}

/// Arrows along the vertex normals of a mesh (F3D's `--normal-glyphs`). Normals are computed when the mesh has
/// none.
pub fn glyphs_normals(mesh: &MeshData, opts: &GlyphOptions) -> Result<MeshData, String> {
    let normals = match &mesh.normals {
        Some(n) if n.len() == mesh.positions.len() => n.clone(),
        _ => {
            let mut m = MeshData {
                positions: mesh.positions.clone(),
                indices: mesh.indices.clone(),
                ..Default::default()
            };
            m.compute_normals();
            m.normals.unwrap_or_default()
        }
    };
    if normals.is_empty() {
        return Err(format!("mesh '{}' has no normals and no triangles to compute them from", mesh.name));
    }
    let sites = mesh.positions.iter().zip(&normals).map(|(p, n)| Site { pos: *p, v: *n }).collect();
    Ok(build(format!("{} normals", mesh.name), mesh.origin, mesh.bounds().diagonal(), sites, "Normals", None, opts))
}

/// Arrows for a vector array of a volume: at the points for a point array, at tetrahedron centroids for a cell array.
pub fn glyphs_volume(vol: &VolumeMesh, field: &str, opts: &GlyphOptions) -> Result<MeshData, String> {
    let a = vol
        .scalars
        .iter()
        .find(|a| a.name == field)
        .ok_or_else(|| format!("volume '{}' has no array '{field}'", vol.name))?;
    let mut cells = vol.tets.iter().map(|t| t.to_vec());
    let sites = sites_for(a, &vol.positions, vol.tets.len(), &mut cells)?;
    Ok(build(
        format!("{} glyphs", vol.name),
        vol.origin,
        vol.bounds().diagonal(),
        sites,
        field,
        a.units.clone(),
        opts,
    ))
}

fn build(
    name: String,
    origin: [f64; 3],
    diagonal: f64,
    sites: Vec<Site>,
    field: &str,
    units: Option<String>,
    opts: &GlyphOptions,
) -> MeshData {
    let valid: Vec<&Site> =
        sites.iter().filter(|s| s.v.iter().all(|c| c.is_finite()) && magnitude(s.v) > 0.0).collect();
    let max_mag = valid.iter().map(|s| f64::from(magnitude(s.v))).fold(0.0, f64::max);
    let diag = if diagonal > 0.0 { diagonal } else { 1.0 };
    let scale = opts
        .scale
        .unwrap_or(DEFAULT_LENGTH_FRACTION * diag * opts.relative_scale / max_mag.max(f64::MIN_POSITIVE));

    let keep = opts.max_count.max(1);
    let n = valid.len();
    let chosen: Vec<&Site> = if n > keep {
        (0..keep).map(|k| valid[(k as u128 * n as u128 / keep as u128) as usize]).collect()
    } else {
        valid
    };

    let mut m = MeshData { name, origin, ..Default::default() };
    let mut mags: Vec<f32> = Vec::new();
    let mut vecs: Vec<f32> = Vec::new();
    for s in chosen {
        let mag = magnitude(s.v);
        let dir = Vec3::from(s.v) / mag;
        push_arrow(&mut m, Vec3::from(s.pos), dir, (f64::from(mag) * scale) as f32, opts.shape);
        for _ in 0..opts.shape.vertex_count() {
            mags.push(mag);
            vecs.extend_from_slice(&s.v);
        }
    }
    if !m.indices.is_empty() {
        m.compute_normals();
        m.scalars.push(ScalarArray {
            name: format!("{field} magnitude"),
            location: ScalarLocation::Point,
            components: 1,
            values: mags,
            units: units.clone(),
        });
        m.scalars.push(ScalarArray {
            name: field.to_string(),
            location: ScalarLocation::Point,
            components: 3,
            values: vecs,
            units,
        });
    }
    m
}

/// Append one glyph of the given length with its base at `base`, pointing along the unit vector `dir`.
fn push_arrow(m: &mut MeshData, base: Vec3, dir: Vec3, len: f32, shape: GlyphShape) {
    let q = Quat::from_rotation_arc(Vec3::Z, dir);
    let at = |x: f32, y: f32, z: f32| (base + q * Vec3::new(x, y, z)).to_array();
    let ring = |i: usize| {
        let a = std::f32::consts::TAU * i as f32 / SEGMENTS as f32;
        (a.cos(), a.sin())
    };
    let s = m.positions.len() as u32;
    let n = SEGMENTS as u32;
    match shape {
        GlyphShape::Arrow => {
            let (shaft_len, shaft_r, cone_r) = (0.65 * len, 0.06 * len, 0.16 * len);
            // s..s+n shaft bottom, +n shaft top, +2n cone base, then base centre and tip
            for z in [0.0, shaft_len] {
                for i in 0..SEGMENTS {
                    let (c, sn) = ring(i);
                    m.positions.push(at(shaft_r * c, shaft_r * sn, z));
                }
            }
            for i in 0..SEGMENTS {
                let (c, sn) = ring(i);
                m.positions.push(at(cone_r * c, cone_r * sn, shaft_len));
            }
            m.positions.push(at(0.0, 0.0, 0.0));
            m.positions.push(at(0.0, 0.0, len));
            let (centre, tip) = (s + 3 * n, s + 3 * n + 1);
            for i in 0..n {
                let j = (i + 1) % n;
                let (b0, b1, t0, t1, c0, c1) = (s + i, s + j, s + n + i, s + n + j, s + 2 * n + i, s + 2 * n + j);
                m.indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]); // shaft side
                m.indices.extend_from_slice(&[c0, t0, t1, c0, t1, c1]); // cone underside
                m.indices.extend_from_slice(&[c0, c1, tip]); // cone side
                m.indices.extend_from_slice(&[centre, b1, b0]); // shaft end cap
            }
        }
        GlyphShape::Cone => {
            let cone_r = 0.25 * len;
            for i in 0..SEGMENTS {
                let (c, sn) = ring(i);
                m.positions.push(at(cone_r * c, cone_r * sn, 0.0));
            }
            m.positions.push(at(0.0, 0.0, 0.0));
            m.positions.push(at(0.0, 0.0, len));
            let (centre, tip) = (s + n, s + n + 1);
            for i in 0..n {
                let j = (i + 1) % n;
                m.indices.extend_from_slice(&[s + i, s + j, tip, centre, s + j, s + i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(vectors: &[[f32; 3]]) -> MeshData {
        MeshData {
            name: "pts".into(),
            positions: (0..vectors.len()).map(|i| [i as f32, 0.0, 0.0]).collect(),
            scalars: vec![ScalarArray {
                name: "U".into(),
                location: ScalarLocation::Point,
                components: 3,
                values: vectors.concat(),
                units: Some("m/s".into()),
            }],
            ..Default::default()
        }
    }

    const PER: usize = 3 * SEGMENTS + 2;

    #[test]
    fn one_arrow_per_vector_with_magnitude_array() {
        let m = points(&[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]);
        let g = glyphs_mesh(&m, "U", &GlyphOptions::default()).unwrap();
        // the zero vector gets no arrow
        assert_eq!(g.positions.len(), 2 * PER);
        assert_eq!(g.triangle_count(), 2 * 6 * 6);
        assert_eq!(g.name, "pts glyphs");
        assert!(g.normals.is_some());
        let mag = g.scalars.iter().find(|a| a.name == "U magnitude").unwrap();
        assert_eq!(mag.location, ScalarLocation::Point);
        assert_eq!(mag.values.len(), g.positions.len());
        assert_eq!(mag.units.as_deref(), Some("m/s"));
        assert!(mag.values[..PER].iter().all(|&v| v == 1.0));
        assert!(mag.values[PER..].iter().all(|&v| v == 2.0));
        assert!(g.indices.iter().all(|&i| (i as usize) < g.positions.len()));
        let cone = glyphs_mesh(&m, "U", &GlyphOptions { shape: GlyphShape::Cone, ..Default::default() }).unwrap();
        assert_eq!(cone.positions.len(), 2 * GlyphShape::Cone.vertex_count());
        assert!(cone.indices.iter().all(|&i| (i as usize) < cone.positions.len()));
    }

    #[test]
    fn subsampling_is_even_and_deterministic() {
        let vs: Vec<[f32; 3]> = (0..100).map(|_| [0.0, 1.0, 0.0]).collect();
        let m = points(&vs);
        let opts = GlyphOptions { max_count: 10, ..Default::default() };
        let g = glyphs_mesh(&m, "U", &opts).unwrap();
        assert_eq!(g.positions.len(), 10 * PER);
        assert_eq!(g, glyphs_mesh(&m, "U", &opts).unwrap());
        // the glyph bases (the vertex before each tip) are at x = 0, 10, 20 ...
        let xs: Vec<f32> = (0..10).map(|k| g.positions[(k + 1) * PER - 2][0].round()).collect();
        assert_eq!(xs, (0..10).map(|k| (k * 10) as f32).collect::<Vec<_>>());
        let all = glyphs_mesh(&m, "U", &GlyphOptions { max_count: 1000, ..Default::default() }).unwrap();
        assert_eq!(all.positions.len(), 100 * PER);
    }

    /// (base, tip) of the glyph with the given index.
    fn tip_of(g: &MeshData, arrow: usize) -> (Vec3, Vec3) {
        let tip = Vec3::from(g.positions[(arrow + 1) * PER - 1]);
        let base = Vec3::from(g.positions[(arrow + 1) * PER - 2]);
        (base, tip)
    }

    #[test]
    fn arrows_point_along_their_vectors() {
        for v in [[0.0, 0.0, 2.0], [3.0, 0.0, 0.0], [1.0, 2.0, 2.0], [0.0, 0.0, -1.0], [-1.0, -1.0, 0.5]] {
            let m = points(&[v]);
            let g = glyphs_mesh(&m, "U", &GlyphOptions { scale: Some(0.5), ..Default::default() }).unwrap();
            let (base, tip) = tip_of(&g, 0);
            assert!(base.length() < 1e-6, "base at the site");
            let d = (tip - base).normalize();
            let want = Vec3::from(v).normalize();
            assert!((d - want).length() < 1e-5, "{v:?}: {d:?} vs {want:?}");
            // length is magnitude * scale
            assert!(((tip - base).length() - magnitude(v) * 0.5).abs() < 1e-5);
        }
    }

    #[test]
    fn size_follows_magnitude_and_scale() {
        let m = points(&[[1.0, 0.0, 0.0], [0.0, 4.0, 0.0]]);
        let g = glyphs_mesh(&m, "U", &GlyphOptions::default()).unwrap();
        let (b0, t0) = tip_of(&g, 0);
        let (b1, t1) = tip_of(&g, 1);
        let (l0, l1) = ((t0 - b0).length(), (t1 - b1).length());
        assert!((l1 / l0 - 4.0).abs() < 1e-4);
        // default: the longest arrow is 5% of the source bounds diagonal (a 1 x 0 x 0 box here)
        assert!((f64::from(l1) - DEFAULT_LENGTH_FRACTION).abs() < 1e-5);
        let twice = glyphs_mesh(&m, "U", &GlyphOptions { relative_scale: 2.0, ..Default::default() }).unwrap();
        let (b, t) = tip_of(&twice, 1);
        assert!(((t - b).length() / l1 - 2.0).abs() < 1e-4);
        let fixed = glyphs_mesh(&m, "U", &GlyphOptions { scale: Some(0.1), ..Default::default() }).unwrap();
        let (b, t) = tip_of(&fixed, 1);
        assert!(((t - b).length() - 0.4).abs() < 1e-5);
    }

    #[test]
    fn cell_arrays_sit_at_centroids_and_errors_are_clear() {
        let mut m = MeshData {
            name: "tri".into(),
            positions: vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        m.scalars.push(ScalarArray {
            name: "F".into(),
            location: ScalarLocation::Cell,
            components: 3,
            values: vec![0.0, 0.0, 1.0],
            units: None,
        });
        let g = glyphs_mesh(&m, "F", &GlyphOptions { scale: Some(1.0), ..Default::default() }).unwrap();
        let (base, tip) = tip_of(&g, 0);
        assert!((base - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-6);
        assert!((tip - Vec3::new(1.0, 1.0, 1.0)).length() < 1e-6);
        assert!(glyphs_mesh(&m, "nope", &GlyphOptions::default()).is_err());
        m.scalars[0].components = 1;
        m.scalars[0].values = vec![1.0];
        assert!(glyphs_mesh(&m, "F", &GlyphOptions::default()).unwrap_err().contains("components"));
    }

    #[test]
    fn normals_and_volumes() {
        let m = MeshData {
            name: "tri".into(),
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        let g = glyphs_normals(&m, &GlyphOptions::default()).unwrap();
        assert_eq!(g.positions.len(), 3 * PER);
        let (b, t) = tip_of(&g, 1);
        assert!(((t - b).normalize() - Vec3::Z).length() < 1e-5);

        let mut v = VolumeMesh { name: "v".into(), ..Default::default() };
        v.positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        v.add_tet([0, 1, 2, 3]);
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Cell,
            components: 3,
            values: vec![1.0, 0.0, 0.0],
            units: None,
        });
        let g = glyphs_volume(&v, "U", &GlyphOptions { scale: Some(1.0), ..Default::default() }).unwrap();
        let (b, t) = tip_of(&g, 0);
        assert!((b - Vec3::splat(0.25)).length() < 1e-6);
        assert!((t - b - Vec3::X).length() < 1e-5);
    }
}
