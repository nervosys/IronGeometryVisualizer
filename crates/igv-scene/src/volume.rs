//! Volume cells and the CPU passes that turn them into ordinary meshes (CFD post-processing).
//!
//! A [`VolumeMesh`] is an unstructured volume reduced to tetrahedra: hexahedra, wedges and pyramids are decomposed
//! when they are added. It is never rendered. [`slice_volume`], [`clip_volume`] and [`iso_surface`] produce a
//! [`MeshData`], so colouring, export and the agent tools work on the result unchanged. [`slice_mesh`] and
//! [`clip_mesh`] do the same for surface meshes that have no volume cells.
//!
//! The algorithms are the textbook ones: plane-cell intersection and marching tetrahedra (one case per
//! positive/non-positive vertex split). Every output vertex is made once per cut edge (or reused when the cut falls
//! on a vertex), so results are indexed meshes with shared vertices. Point arrays are interpolated linearly along the
//! cut edge; cell arrays are copied from the source cell.
//!
//! Degenerate cuts: a vertex exactly on the cut counts as non-positive for slices and iso-surfaces, and as kept for
//! clips. Triangles that collapse to a point or a line are dropped, so a plane through vertices gives clean output.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A volume of tetrahedra with point and cell data. Positions are relative to `origin`, as for [`MeshData`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VolumeMesh {
    pub name: String,
    /// `f64` offset added to every position.
    pub origin: [f64; 3],
    pub positions: Vec<[f32; 3]>,
    /// Tetrahedra as indices into `positions`.
    pub tets: Vec<[u32; 4]>,
    /// Point arrays have `positions.len()` tuples; cell arrays have one tuple per entry of `tets`.
    pub scalars: Vec<ScalarArray>,
    /// The source cell of each tetrahedron, when the tets come from splitting larger cells with [`Self::add_cell`].
    /// Either empty or as long as `tets`. Averaging cell data onto points counts each source cell once, so a hex's
    /// six tets do not weight its diagonal corners three times as much as the others.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub source_cell: Vec<u32>,
}

impl VolumeMesh {
    pub fn is_empty(&self) -> bool {
        self.tets.is_empty()
    }

    /// Local bounds including `origin`.
    pub fn bounds(&self) -> crate::scene::Aabb {
        let mut b = crate::scene::Aabb::EMPTY;
        for p in &self.positions {
            b.grow([
                self.origin[0] + f64::from(p[0]),
                self.origin[1] + f64::from(p[1]),
                self.origin[2] + f64::from(p[2]),
            ]);
        }
        b
    }

    pub fn add_tet(&mut self, ids: [u32; 4]) {
        self.tets.push(ids);
    }

    /// Add a cell by its VTK type number (10 tetra, 12 hexahedron, 13 wedge, 14 pyramid) and node ids in VTK order.
    /// Returns how many tetrahedra it became, or `None` for an unknown type or a wrong node count (nothing added).
    /// Cell arrays must repeat the source cell's value for every tetrahedron it produced.
    ///
    /// A hexahedron becomes six tetrahedra around the 0-6 diagonal. That is conforming between parallel neighbours;
    /// on a warped mesh the shared quad faces may be split along different diagonals, which does not affect slices
    /// or iso-surfaces beyond the usual marching-tetrahedra facet pattern.
    pub fn add_cell(&mut self, vtk_type: u8, ids: &[u32]) -> Option<usize> {
        let t: &[[usize; 4]] = match (vtk_type, ids.len()) {
            (10, 4) => &[[0, 1, 2, 3]],
            (12, 8) => &[[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]],
            (13, 6) => &[[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]],
            (14, 5) => &[[0, 1, 2, 4], [0, 2, 3, 4]],
            _ => return None,
        };
        // Keep `source_cell` in step with `tets` only while every tet so far came from `add_cell`.
        let tracked = self.source_cell.len() == self.tets.len();
        let cell = self.source_cell.last().map_or(0, |c| c + 1);
        for c in t {
            self.tets.push([ids[c[0]], ids[c[1]], ids[c[2]], ids[c[3]]]);
            if tracked {
                self.source_cell.push(cell);
            }
        }
        if !tracked {
            self.source_cell.clear();
        }
        Some(t.len())
    }
}

/// A plane in world coordinates. The positive side is the one the normal points to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    pub origin: [f64; 3],
    /// Unit normal.
    pub normal: [f64; 3],
}

impl Plane {
    /// `None` when the normal is zero or not finite.
    pub fn new(origin: [f64; 3], normal: [f64; 3]) -> Option<Plane> {
        let l = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if !l.is_finite() || l <= 0.0 || origin.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Plane { origin, normal: [normal[0] / l, normal[1] / l, normal[2] / l] })
    }

    /// The same plane facing the other way.
    pub fn flipped(self) -> Plane {
        Plane { origin: self.origin, normal: [-self.normal[0], -self.normal[1], -self.normal[2]] }
    }

    /// Signed distance of a world point (positive on the normal's side).
    pub fn distance(&self, p: [f64; 3]) -> f64 {
        (p[0] - self.origin[0]) * self.normal[0]
            + (p[1] - self.origin[1]) * self.normal[1]
            + (p[2] - self.origin[2]) * self.normal[2]
    }

    fn distances(&self, positions: &[[f32; 3]], origin: [f64; 3]) -> Vec<f64> {
        positions
            .iter()
            .map(|p| {
                self.distance([origin[0] + f64::from(p[0]), origin[1] + f64::from(p[1]), origin[2] + f64::from(p[2])])
            })
            .collect()
    }
}

// ---- shared machinery ------------------------------------------------------------------------------------------

/// Output vertices, made on demand from source vertices or cut edges, with every data channel interpolated.
struct Pool<'a> {
    src: Vec<(usize, &'a [f32])>,
    out: Vec<Vec<f32>>,
    cache: HashMap<(u32, u32), u32>,
    count: u32,
}

impl<'a> Pool<'a> {
    fn new(src: Vec<(usize, &'a [f32])>) -> Self {
        let out = vec![Vec::new(); src.len()];
        Pool { src, out, cache: HashMap::new(), count: 0 }
    }

    /// Output vertex at parameter `t` from source vertex `a` to `b`. Ends reuse the source vertex.
    fn vertex(&mut self, a: u32, b: u32, t: f64) -> u32 {
        let (a, b, t) = if t.is_nan() || t <= 0.0 {
            (a, a, 0.0)
        } else if t >= 1.0 {
            (b, b, 0.0)
        } else if a > b {
            (b, a, 1.0 - t)
        } else {
            (a, b, t)
        };
        if let Some(&i) = self.cache.get(&(a, b)) {
            return i;
        }
        for ((stride, data), out) in self.src.iter().zip(self.out.iter_mut()) {
            for k in 0..*stride {
                let va = f64::from(data[a as usize * stride + k]);
                out.push(if a == b {
                    va as f32
                } else {
                    let vb = f64::from(data[b as usize * stride + k]);
                    (va + (vb - va) * t) as f32
                });
            }
        }
        let i = self.count;
        self.count += 1;
        self.cache.insert((a, b), i);
        i
    }

    fn keep(&mut self, a: u32) -> u32 {
        self.vertex(a, a, 0.0)
    }

    fn pos(&self, i: u32) -> [f64; 3] {
        let p = &self.out[0][i as usize * 3..i as usize * 3 + 3];
        [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Extra {
    Normals,
    Uvs,
    Colors,
    Tangents,
}

struct Out<'a> {
    pool: Pool<'a>,
    extras: Vec<Extra>,
    pt: Vec<&'a ScalarArray>,
    cell: Vec<&'a ScalarArray>,
    cell_out: Vec<Vec<f32>>,
    tris: Vec<u32>,
    lines: Vec<u32>,
}

fn stride(a: &ScalarArray) -> usize {
    a.components.max(1) as usize
}

impl<'a> Out<'a> {
    fn new(
        positions: &'a [[f32; 3]],
        extras: Vec<(Extra, usize, &'a [f32])>,
        scalars: &'a [ScalarArray],
        ncells: usize,
    ) -> Self {
        let n = positions.len();
        let mut src: Vec<(usize, &[f32])> = vec![(3, positions.as_flattened())];
        let mut kinds = Vec::new();
        for (k, s, d) in extras {
            if d.len() == n * s {
                src.push((s, d));
                kinds.push(k);
            }
        }
        let mut pt = Vec::new();
        let mut cell = Vec::new();
        for a in scalars {
            match a.location {
                ScalarLocation::Point if a.values.len() == n * stride(a) => {
                    src.push((stride(a), &a.values));
                    pt.push(a);
                }
                ScalarLocation::Cell if a.values.len() == ncells * stride(a) => cell.push(a),
                _ => {}
            }
        }
        let cell_out = vec![Vec::new(); cell.len()];
        Out { pool: Pool::new(src), extras: kinds, pt, cell, cell_out, tris: Vec::new(), lines: Vec::new() }
    }

    fn tri(&mut self, a: u32, b: u32, c: u32, cell: usize) {
        if a == b || b == c || a == c {
            return;
        }
        self.tris.extend_from_slice(&[a, b, c]);
        for (arr, out) in self.cell.iter().zip(self.cell_out.iter_mut()) {
            let k = stride(arr);
            out.extend_from_slice(&arr.values[cell * k..(cell + 1) * k]);
        }
    }

    fn finish(self, name: String, origin: [f64; 3]) -> MeshData {
        let p = &self.pool.out;
        let v3 = |d: &Vec<f32>| -> Vec<[f32; 3]> { d.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect() };
        let v4 =
            |d: &Vec<f32>| -> Vec<[f32; 4]> { d.as_chunks::<4>().0.iter().map(|c| [c[0], c[1], c[2], c[3]]).collect() };
        let mut m = MeshData {
            name,
            origin,
            positions: v3(&p[0]),
            indices: self.tris,
            lines: self.lines,
            ..Default::default()
        };
        for (k, e) in self.extras.iter().enumerate() {
            let d = &p[1 + k];
            match e {
                Extra::Normals => {
                    let mut n = v3(d);
                    for v in &mut n {
                        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                        if l > 0.0 {
                            *v = [v[0] / l, v[1] / l, v[2] / l];
                        }
                    }
                    m.normals = Some(n);
                }
                Extra::Uvs => m.uvs = Some(d.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect()),
                Extra::Colors => m.colors = Some(v4(d)),
                Extra::Tangents => m.tangents = Some(v4(d)),
            }
        }
        let base = 1 + self.extras.len();
        for (k, a) in self.pt.iter().enumerate() {
            m.scalars.push(ScalarArray {
                name: a.name.clone(),
                location: ScalarLocation::Point,
                components: a.components,
                values: p[base + k].clone(),
                units: a.units.clone(),
            });
        }
        for (a, v) in self.cell.iter().zip(self.cell_out) {
            m.scalars.push(ScalarArray {
                name: a.name.clone(),
                location: ScalarLocation::Cell,
                components: a.components,
                values: v,
                units: a.units.clone(),
            });
        }
        m
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn local(vol: &VolumeMesh, i: u32) -> [f64; 3] {
    let p = vol.positions[i as usize];
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

fn volume_out(vol: &VolumeMesh) -> Out<'_> {
    Out::new(&vol.positions, Vec::new(), &vol.scalars, vol.tets.len())
}

/// Marching tetrahedra on per-vertex signed values `d` (positive vs non-positive). Triangles face the positive side.
/// With `flip` they face the other way (the cap of a clip).
fn march_into(out: &mut Out, vol: &VolumeMesh, d: &[f64], flip: bool) {
    for (ci, tet) in vol.tets.iter().enumerate() {
        let ds = [d[tet[0] as usize], d[tet[1] as usize], d[tet[2] as usize], d[tet[3] as usize]];
        if ds.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let pos: Vec<usize> = (0..4).filter(|&i| ds[i] > 0.0).collect();
        let neg: Vec<usize> = (0..4).filter(|&i| ds[i] <= 0.0).collect();
        if pos.is_empty() || neg.is_empty() {
            continue;
        }
        let mut cut = |i: usize, j: usize| {
            let t = ds[i] / (ds[i] - ds[j]);
            out.pool.vertex(tet[i], tet[j], t)
        };
        let poly: Vec<u32> = match pos.len() {
            1 => neg.iter().map(|&j| cut(pos[0], j)).collect(),
            3 => pos.iter().map(|&j| cut(neg[0], j)).collect(),
            _ => vec![cut(pos[0], neg[0]), cut(pos[0], neg[1]), cut(pos[1], neg[1]), cut(pos[1], neg[0])],
        };
        let centroid = |set: &[usize]| {
            let mut c = [0.0; 3];
            for &i in set {
                let p = local(vol, tet[i]);
                for k in 0..3 {
                    c[k] += p[k] / set.len() as f64;
                }
            }
            c
        };
        let toward = sub(centroid(&pos), centroid(&neg));
        let n =
            cross(sub(out.pool.pos(poly[1]), out.pool.pos(poly[0])), sub(out.pool.pos(poly[2]), out.pool.pos(poly[0])));
        let mut reverse = dot(n, toward) < 0.0;
        if flip {
            reverse = !reverse;
        }
        let mut tris = vec![[poly[0], poly[1], poly[2]]];
        if poly.len() == 4 {
            tris.push([poly[0], poly[2], poly[3]]);
        }
        for t in tris {
            if reverse {
                out.tri(t[0], t[2], t[1], ci);
            } else {
                out.tri(t[0], t[1], t[2], ci);
            }
        }
    }
}

fn finish_volume(mut m: MeshData) -> MeshData {
    if !m.indices.is_empty() {
        m.compute_normals();
    }
    m
}

/// The planar cut through a volume: triangles facing the plane's normal, point arrays interpolated, cell arrays
/// copied from the cut cell.
pub fn slice_volume(vol: &VolumeMesh, plane: &Plane) -> MeshData {
    let d = plane.distances(&vol.positions, vol.origin);
    let mut out = volume_out(vol);
    march_into(&mut out, vol, &d, false);
    finish_volume(out.finish(format!("{} slice", vol.name), vol.origin))
}

/// Iso-surface of a point array at `value` by marching tetrahedra, with the other point arrays interpolated.
/// Triangles face the direction of increasing field. A multi-component array is contoured by its magnitude.
pub fn iso_surface(vol: &VolumeMesh, field: &str, value: f64) -> Result<MeshData, String> {
    if !value.is_finite() {
        return Err("iso value must be a finite number".into());
    }
    let (_, f) = field_values(&vol.scalars, vol.positions.len(), field, "volume")?;
    let d: Vec<f64> = f.iter().map(|v| v - value).collect();
    let mut out = volume_out(vol);
    march_into(&mut out, vol, &d, false);
    Ok(finish_volume(out.finish(format!("{} iso {field}={value}", vol.name), vol.origin)))
}

/// The point array `field` and its value per vertex (the magnitude for a vector array).
fn field_values<'a>(
    scalars: &'a [ScalarArray],
    n: usize,
    field: &str,
    what: &str,
) -> Result<(&'a ScalarArray, Vec<f64>), String> {
    let a = scalars
        .iter()
        .find(|a| a.name == field && a.location == ScalarLocation::Point)
        .ok_or_else(|| format!("{what} has no point array named '{field}'"))?;
    let k = stride(a);
    if a.values.len() != n * k {
        return Err(format!("point array '{field}' does not have one tuple per vertex"));
    }
    let v =
        a.values
            .chunks_exact(k)
            .map(|t| {
                if k == 1 {
                    f64::from(t[0])
                } else {
                    t.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>().sqrt()
                }
            })
            .collect();
    Ok((a, v))
}

/// The contour levels to extract: explicit values, or `count` levels evenly spaced strictly inside the field's range
/// (the ends excluded), so a field running 0 to 1 with a count of 3 gives 0.25, 0.5 and 0.75.
#[derive(Debug, Clone, PartialEq)]
pub enum Levels {
    Values(Vec<f64>),
    Count(usize),
}

/// The most levels one call produces.
pub const MAX_LEVELS: usize = 1000;

impl Levels {
    /// The level values for a field spanning `lo..=hi`.
    pub fn resolve(&self, lo: f64, hi: f64) -> Result<Vec<f64>, String> {
        match self {
            Levels::Values(v) => {
                if v.is_empty() {
                    return Err("give at least one contour level".into());
                }
                if v.len() > MAX_LEVELS {
                    return Err(format!("too many contour levels (limit {MAX_LEVELS})"));
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return Err("contour levels must be finite numbers".into());
                }
                Ok(v.clone())
            }
            Levels::Count(n) => {
                if *n == 0 || *n > MAX_LEVELS {
                    return Err(format!("count must be between 1 and {MAX_LEVELS}"));
                }
                if !(lo.is_finite() && hi.is_finite()) {
                    return Err("the field has no finite values to take a range from".into());
                }
                Ok((1..=*n).map(|i| lo + (hi - lo) * i as f64 / (*n + 1) as f64).collect())
            }
        }
    }
}

/// Several contours in one mesh.
#[derive(Debug, Clone)]
pub struct Contours {
    /// All levels in one mesh, with a point array `level` (the level each vertex lies on) for colouring.
    pub mesh: MeshData,
    /// The levels that were extracted, including those that hit nothing.
    pub levels: Vec<f64>,
}

fn range_of(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

/// Add `src` to `dst`: vertices, triangles, segments and the arrays (same set and order in both).
fn append(dst: &mut MeshData, src: MeshData) {
    if src.positions.is_empty() {
        return;
    }
    if dst.positions.is_empty() {
        let (name, origin) = (std::mem::take(&mut dst.name), dst.origin);
        *dst = MeshData { name, origin, ..src };
        return;
    }
    let base = dst.positions.len() as u32;
    dst.positions.extend(src.positions);
    dst.indices.extend(src.indices.iter().map(|i| i + base));
    dst.lines.extend(src.lines.iter().map(|i| i + base));
    match (&mut dst.normals, src.normals) {
        (Some(d), Some(s)) => d.extend(s),
        (d, _) => *d = None,
    }
    for (d, s) in dst.scalars.iter_mut().zip(src.scalars) {
        d.values.extend(s.values);
    }
}

fn with_level(mut m: MeshData, level: f64, units: &Option<String>) -> MeshData {
    let n = m.positions.len();
    m.scalars.push(ScalarArray {
        name: "level".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: vec![level as f32; n],
        units: units.clone(),
    });
    m
}

/// Several iso-surfaces of a point array in one mesh (see [`Levels`]), each vertex tagged with its level in the
/// `level` array. A multi-component array is contoured by its magnitude. Levels that hit nothing add nothing.
pub fn contours(vol: &VolumeMesh, field: &str, levels: &Levels) -> Result<Contours, String> {
    let (a, f) = field_values(&vol.scalars, vol.positions.len(), field, "volume")?;
    let (lo, hi) = range_of(&f);
    let levels = levels.resolve(lo, hi)?;
    let mut mesh =
        MeshData { name: format!("{} contours {field}", vol.name), origin: vol.origin, ..Default::default() };
    for &level in &levels {
        let d: Vec<f64> = f.iter().map(|v| v - level).collect();
        let mut out = volume_out(vol);
        march_into(&mut out, vol, &d, false);
        let m = finish_volume(out.finish(String::new(), vol.origin));
        append(&mut mesh, with_level(m, level, &a.units));
    }
    if mesh.positions.is_empty() {
        // keep the array layout of an empty result predictable
        mesh.scalars.clear();
    }
    Ok(Contours { mesh, levels })
}

/// Iso-lines of a point array on a triangle mesh, as line segments in one mesh with a `level` array. A
/// multi-component array is contoured by its magnitude. Point arrays are interpolated; cell arrays are dropped.
pub fn contour_lines(mesh: &MeshData, field: &str, levels: &Levels) -> Result<Contours, String> {
    let (a, f) = field_values(&mesh.scalars, mesh.positions.len(), field, "mesh")?;
    let (lo, hi) = range_of(&f);
    let levels = levels.resolve(lo, hi)?;
    let mut out =
        MeshData { name: format!("{} contour lines {field}", mesh.name), origin: mesh.origin, ..Default::default() };
    for &level in &levels {
        let d: Vec<f64> = f.iter().map(|v| v - level).collect();
        let m = cut_mesh(mesh, &d, String::new());
        append(&mut out, with_level(m, level, &a.units));
    }
    if out.positions.is_empty() {
        out.scalars.clear();
    }
    out.line_color = mesh.line_color;
    Ok(Contours { mesh: out, levels })
}

/// The outer surface of the volume: tetrahedron faces owned by exactly one tetrahedron, wound outward.
pub(crate) fn boundary_faces(vol: &VolumeMesh) -> Vec<([u32; 3], usize)> {
    let mut index: HashMap<[u32; 3], usize> = HashMap::new();
    let mut faces: Vec<(u32, [u32; 3], usize, u32)> = Vec::new();
    for (ci, t) in vol.tets.iter().enumerate() {
        for (f, w) in [([1, 2, 3], 0), ([0, 2, 3], 1), ([0, 1, 3], 2), ([0, 1, 2], 3)] {
            let ids = [t[f[0]], t[f[1]], t[f[2]]];
            let mut key = ids;
            key.sort_unstable();
            match index.get(&key) {
                Some(&k) => faces[k].0 += 1,
                None => {
                    index.insert(key, faces.len());
                    faces.push((1, ids, ci, t[w]));
                }
            }
        }
    }
    faces
        .into_iter()
        .filter(|f| f.0 == 1)
        .map(|(_, ids, ci, w)| {
            let (x, y, z) = (local(vol, ids[0]), local(vol, ids[1]), local(vol, ids[2]));
            let n = cross(sub(y, x), sub(z, x));
            if dot(n, sub(local(vol, w), x)) > 0.0 { ([ids[0], ids[2], ids[1]], ci) } else { (ids, ci) }
        })
        .collect()
}

/// Clip a clip-polygon (one triangle) against `d >= 0`, emitting triangles that keep the winding.
fn clip_triangle(out: &mut Out, ids: [u32; 3], d: [f64; 3], cell: usize) {
    let mut poly: Vec<u32> = Vec::with_capacity(4);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (ki, kj) = (d[i] >= 0.0, d[j] >= 0.0);
        if ki {
            poly.push(out.pool.keep(ids[i]));
        }
        if ki != kj {
            let t = d[i] / (d[i] - d[j]);
            poly.push(out.pool.vertex(ids[i], ids[j], t));
        }
    }
    poly.dedup();
    while poly.len() > 1 && poly.first() == poly.last() {
        poly.pop();
    }
    for k in 1..poly.len().saturating_sub(1) {
        out.tri(poly[0], poly[k], poly[k + 1], cell);
    }
}

/// Keep the half of a volume on the plane's positive side (`distance >= 0`) and return its outer surface: the
/// original boundary cut by the plane, closed by the cap where the plane passes through the volume. All faces point
/// outward.
pub fn clip_volume(vol: &VolumeMesh, plane: &Plane) -> MeshData {
    let d = plane.distances(&vol.positions, vol.origin);
    let mut out = volume_out(vol);
    for (ids, ci) in boundary_faces(vol) {
        let dd = [d[ids[0] as usize], d[ids[1] as usize], d[ids[2] as usize]];
        // A face lying in the plane is the cap's business: the cap supplies it when the kept side owns it.
        if dd.iter().all(|v| *v == 0.0) {
            continue;
        }
        clip_triangle(&mut out, ids, dd, ci);
    }
    march_into(&mut out, vol, &d, true);
    finish_volume(out.finish(format!("{} clip", vol.name), vol.origin))
}

fn mesh_out(m: &MeshData, with_extras: bool) -> Out<'_> {
    let mut extras: Vec<(Extra, usize, &[f32])> = Vec::new();
    if with_extras {
        if let Some(n) = &m.normals {
            extras.push((Extra::Normals, 3, n.as_flattened()));
        }
        if let Some(u) = &m.uvs {
            extras.push((Extra::Uvs, 2, u.as_flattened()));
        }
        if let Some(c) = &m.colors {
            extras.push((Extra::Colors, 4, c.as_flattened()));
        }
        if let Some(t) = &m.tangents {
            extras.push((Extra::Tangents, 4, t.as_flattened()));
        }
    }
    Out::new(&m.positions, extras, &m.scalars, if with_extras { m.indices.len() / 3 } else { 0 })
}

/// Intersect a surface mesh with a plane. The result has line segments only (no triangles); point arrays are
/// interpolated and cell arrays are dropped, since a segment has no source cell in `MeshData`.
pub fn slice_mesh(mesh: &MeshData, plane: &Plane) -> MeshData {
    let d = plane.distances(&mesh.positions, mesh.origin);
    cut_mesh(mesh, &d, format!("{} slice", mesh.name))
}

/// Line segments where the per-vertex values `d` cross zero (positive against non-positive) on each triangle.
fn cut_mesh(mesh: &MeshData, d: &[f64], name: String) -> MeshData {
    let mut out = mesh_out(mesh, false);
    for t in mesh.indices.as_chunks::<3>().0 {
        if t.iter().any(|&i| i as usize >= d.len()) {
            continue;
        }
        let ds = [d[t[0] as usize], d[t[1] as usize], d[t[2] as usize]];
        if ds.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let mut pts: Vec<u32> = Vec::with_capacity(2);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if (ds[i] > 0.0) != (ds[j] > 0.0) {
                let s = ds[i] / (ds[i] - ds[j]);
                pts.push(out.pool.vertex(t[i], t[j], s));
            }
        }
        if pts.len() == 2 && pts[0] != pts[1] {
            out.lines.extend_from_slice(&pts);
        }
    }
    let mut m = out.finish(name, mesh.origin);
    m.line_color = mesh.line_color;
    m
}

/// Keep the part of a surface mesh on the plane's positive side (`distance >= 0`), cutting the triangles. Normals,
/// UVs, colours, tangents and point arrays are interpolated at the cut; cell arrays follow the source triangle.
/// Line segments are not kept.
pub fn clip_mesh(mesh: &MeshData, plane: &Plane) -> MeshData {
    let d = plane.distances(&mesh.positions, mesh.origin);
    let mut out = mesh_out(mesh, true);
    for (ci, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        if t.iter().any(|&i| i as usize >= d.len()) {
            continue;
        }
        let dd = [d[t[0] as usize], d[t[1] as usize], d[t[2] as usize]];
        clip_triangle(&mut out, [t[0], t[1], t[2]], dd, ci);
    }
    out.finish(format!("{} clip", mesh.name), mesh.origin)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n`^3 hexahedra on the unit cube. Point arrays: x, y, z (the coordinates). Cell array: cell index per tet.
    fn grid(n: usize) -> VolumeMesh {
        let m = n + 1;
        let id = |i: usize, j: usize, k: usize| (i + m * (j + m * k)) as u32;
        let mut v = VolumeMesh { name: "grid".into(), ..Default::default() };
        for k in 0..m {
            for j in 0..m {
                for i in 0..m {
                    v.positions.push([i as f32 / n as f32, j as f32 / n as f32, k as f32 / n as f32]);
                }
            }
        }
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let ids = [
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i + 1, j + 1, k + 1),
                        id(i, j + 1, k + 1),
                    ];
                    assert_eq!(v.add_cell(12, &ids), Some(6));
                }
            }
        }
        for (c, name) in ["x", "y", "z"].iter().enumerate() {
            v.scalars.push(ScalarArray {
                name: (*name).into(),
                location: ScalarLocation::Point,
                components: 1,
                values: v.positions.iter().map(|p| p[c]).collect(),
                units: None,
            });
        }
        v.scalars.push(ScalarArray {
            name: "cell".into(),
            location: ScalarLocation::Cell,
            components: 1,
            values: (0..v.tets.len()).map(|i| i as f32).collect(),
            units: None,
        });
        v
    }

    fn area(m: &MeshData) -> f64 {
        m.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let p = |i: u32| m.positions[i as usize].map(f64::from);
                let c = cross(sub(p(t[1]), p(t[0])), sub(p(t[2]), p(t[0])));
                0.5 * dot(c, c).sqrt()
            })
            .sum()
    }

    /// Enclosed volume by the divergence theorem: positive only if every face is wound outward.
    fn enclosed_volume(m: &MeshData) -> f64 {
        m.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let p = |i: u32| m.positions[i as usize].map(f64::from);
                dot(p(t[0]), cross(p(t[1]), p(t[2]))) / 6.0
            })
            .sum()
    }

    fn point<'a>(m: &'a MeshData, name: &str) -> &'a ScalarArray {
        m.scalars.iter().find(|a| a.name == name && a.location == ScalarLocation::Point).unwrap()
    }

    fn plane(o: [f64; 3], n: [f64; 3]) -> Plane {
        Plane::new(o, n).unwrap()
    }

    #[test]
    fn cell_decomposition_counts_and_volume() {
        let mut v = VolumeMesh {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0., 0., 1.],
                [1., 0., 1.],
                [1., 1., 1.],
                [0., 1., 1.],
            ],
            ..Default::default()
        };
        assert_eq!(v.add_cell(10, &[0, 1, 2, 4]), Some(1));
        assert_eq!(v.add_cell(13, &[0, 1, 2, 4, 5, 6]), Some(3));
        assert_eq!(v.add_cell(14, &[0, 1, 2, 3, 4]), Some(2));
        assert_eq!(v.add_cell(12, &[0, 1, 2, 3, 4, 5, 6]), None);
        assert_eq!(v.add_cell(99, &[0]), None);
        let vol = |t: &[u32; 4]| {
            let p = |i: u32| local(&v, i);
            dot(sub(p(t[1]), p(t[0])), cross(sub(p(t[2]), p(t[0])), sub(p(t[3]), p(t[0])))).abs() / 6.0
        };
        // wedge = half a unit prism with a unit-ish triangle base: 3 tets of 1/6 each
        let wedge: f64 = v.tets[1..4].iter().map(vol).sum();
        assert!((wedge - 0.5).abs() < 1e-9, "{wedge}");
        let pyramid: f64 = v.tets[4..6].iter().map(vol).sum();
        assert!((pyramid - 1.0 / 3.0).abs() < 1e-9, "{pyramid}");
        let hexes = grid(1);
        let total: f64 = hexes
            .tets
            .iter()
            .map(|t| {
                let p = |i: u32| local(&hexes, i);
                dot(sub(p(t[1]), p(t[0])), cross(sub(p(t[2]), p(t[0])), sub(p(t[3]), p(t[0])))).abs() / 6.0
            })
            .sum();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn iso_surface_of_x_is_a_plane() {
        for n in [1usize, 3] {
            let v = grid(n);
            let m = iso_surface(&v, "x", 0.5).unwrap();
            assert!((area(&m) - 1.0).abs() < 1e-5, "n={n} area {}", area(&m));
            assert!(m.positions.iter().all(|p| (p[0] - 0.5).abs() < 1e-6));
            // other fields interpolated: x is constant, y and z equal the coordinates
            assert!(point(&m, "x").values.iter().all(|x| (x - 0.5).abs() < 1e-6));
            for (name, c) in [("y", 1), ("z", 2)] {
                for (p, f) in m.positions.iter().zip(&point(&m, name).values) {
                    assert!((p[c] - f).abs() < 1e-6);
                }
            }
            // triangles face increasing x
            assert!(m.normals.as_ref().unwrap().iter().all(|n| n[0] > 0.99));
            // cell array copied per triangle
            let cell = m.scalars.iter().find(|a| a.name == "cell").unwrap();
            assert_eq!(cell.location, ScalarLocation::Cell);
            assert_eq!(cell.values.len(), m.triangle_count());
        }
    }

    #[test]
    fn contours_at_count_are_planes_inside_the_range() {
        let v = grid(3);
        let c = contours(&v, "x", &Levels::Count(3)).unwrap();
        assert_eq!(c.levels, vec![0.25, 0.5, 0.75]);
        let m = &c.mesh;
        assert!((area(m) - 3.0).abs() < 1e-4, "area {}", area(m));
        let level = point(m, "level");
        assert_eq!(level.values.len(), m.positions.len());
        for (p, l) in m.positions.iter().zip(&level.values) {
            assert!([0.25, 0.5, 0.75].contains(l), "level {l}");
            assert!((p[0] - l).abs() < 1e-6);
        }
        for l in [0.25f32, 0.5, 0.75] {
            assert!(level.values.contains(&l));
        }
        // other point arrays are interpolated and cell arrays kept, in step with the merged triangles
        for (name, c) in [("y", 1), ("z", 2)] {
            for (p, f) in m.positions.iter().zip(&point(m, name).values) {
                assert!((p[c] - f).abs() < 1e-6);
            }
        }
        let cell = m.scalars.iter().find(|a| a.name == "cell").unwrap();
        assert_eq!(cell.values.len(), m.triangle_count());
        // triangles face increasing x, and the indices stay in range after merging
        assert!(m.normals.as_ref().unwrap().iter().all(|n| n[0] > 0.99));
        assert!(m.indices.iter().all(|&i| (i as usize) < m.positions.len()));
        assert_eq!(m.normals.as_ref().unwrap().len(), m.positions.len());
        assert!(m.name.contains("contours"));

        // explicit values: a level outside the range adds nothing but is still reported
        let c = contours(&v, "x", &Levels::Values(vec![0.5, 5.0])).unwrap();
        assert_eq!(c.levels, vec![0.5, 5.0]);
        assert!((area(&c.mesh) - 1.0).abs() < 1e-5);
        assert!(point(&c.mesh, "level").values.iter().all(|l| *l == 0.5));
        let none = contours(&v, "x", &Levels::Values(vec![5.0])).unwrap();
        assert!(none.mesh.positions.is_empty() && none.mesh.indices.is_empty());

        // one level equals iso_surface
        let one = contours(&v, "x", &Levels::Values(vec![0.4])).unwrap();
        let iso = iso_surface(&v, "x", 0.4).unwrap();
        assert_eq!(one.mesh.positions, iso.positions);
        assert_eq!(one.mesh.indices, iso.indices);
    }

    #[test]
    fn contour_levels_and_errors() {
        assert_eq!(Levels::Count(1).resolve(0.0, 10.0).unwrap(), vec![5.0]);
        let l = Levels::Count(4).resolve(-1.0, 1.0).unwrap();
        assert!(l.iter().zip([-0.6, -0.2, 0.2, 0.6]).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(Levels::Count(0).resolve(0.0, 1.0).is_err());
        assert!(Levels::Count(MAX_LEVELS + 1).resolve(0.0, 1.0).is_err());
        assert!(Levels::Values(vec![]).resolve(0.0, 1.0).is_err());
        assert!(Levels::Values(vec![f64::NAN]).resolve(0.0, 1.0).is_err());
        let v = grid(2);
        assert!(contours(&v, "nope", &Levels::Count(2)).is_err());
        assert!(contours(&v, "cell", &Levels::Count(2)).is_err());
        assert!(contours(&v, "x", &Levels::Count(0)).is_err());
        assert!(contour_lines(&tri_mesh(), "c", &Levels::Count(2)).is_err());
    }

    #[test]
    fn contour_lines_on_a_flat_mesh() {
        // 3x3 quads on the unit square in z = 0, point array f = x
        let n = 3usize;
        let mut m = MeshData { name: "flat".into(), ..Default::default() };
        for j in 0..=n {
            for i in 0..=n {
                m.positions.push([i as f32 / n as f32, j as f32 / n as f32, 0.0]);
            }
        }
        for j in 0..n {
            for i in 0..n {
                let a = (i + (n + 1) * j) as u32;
                let (b, c, d) = (a + 1, a + 1 + (n as u32 + 1), a + (n as u32 + 1));
                m.indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        m.scalars.push(ScalarArray {
            name: "f".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: m.positions.iter().map(|p| p[0]).collect(),
            units: Some("m".into()),
        });
        let c = contour_lines(&m, "f", &Levels::Count(3)).unwrap();
        assert_eq!(c.levels, vec![0.25, 0.5, 0.75]);
        let l = &c.mesh;
        assert!(l.indices.is_empty());
        assert!(l.name.contains("contour lines"));
        let level = point(l, "level");
        assert_eq!(level.units.as_deref(), Some("m"));
        let mut total = [0.0f64; 3];
        for s in l.lines.as_chunks::<2>().0 {
            let (a, b) = (l.positions[s[0] as usize], l.positions[s[1] as usize]);
            // every segment is vertical, on one level
            assert!((a[0] - b[0]).abs() < 1e-6);
            assert_eq!(level.values[s[0] as usize], level.values[s[1] as usize]);
            assert!((a[0] - level.values[s[0] as usize]).abs() < 1e-6);
            let k = [0.25f32, 0.5, 0.75].iter().position(|v| *v == level.values[s[0] as usize]).unwrap();
            total[k] += f64::from((a[1] - b[1]).abs());
        }
        for t in total {
            assert!((t - 1.0).abs() < 1e-5, "length {t}");
        }
        // the segments are indexed into one mesh with a per-vertex value in step with the positions
        assert_eq!(point(l, "f").values.len(), l.positions.len());
        assert!(l.lines.iter().all(|&i| (i as usize) < l.positions.len()));

        // a level through a vertex still gives a segment, and a level outside the range gives none
        let c = contour_lines(&tri_mesh(), "f", &Levels::Count(1)).unwrap();
        assert_eq!(c.levels, vec![10.0]);
        assert_eq!(c.mesh.lines.len(), 2);
        let c = contour_lines(&tri_mesh(), "f", &Levels::Values(vec![99.0])).unwrap();
        assert!(c.mesh.lines.is_empty() && c.mesh.positions.is_empty());
    }

    #[test]
    fn iso_surface_errors_and_empty() {
        let v = grid(2);
        assert!(iso_surface(&v, "nope", 0.5).is_err());
        assert!(iso_surface(&v, "cell", 0.5).is_err(), "cell arrays cannot be contoured");
        assert!(iso_surface(&v, "x", f64::NAN).is_err());
        let m = iso_surface(&v, "x", 5.0).unwrap();
        assert!(m.indices.is_empty() && m.positions.is_empty());
        assert_eq!(iso_surface(&v, "x", -1.0).unwrap().indices.len(), 0);
    }

    #[test]
    fn slice_interpolates_point_fields() {
        let v = grid(3);
        let m = slice_volume(&v, &plane([0.5, 0.5, 0.3], [0.0, 0.0, 2.0]));
        assert!((area(&m) - 1.0).abs() < 1e-5);
        assert!(m.positions.iter().all(|p| (p[2] - 0.3).abs() < 1e-6));
        assert!(point(&m, "z").values.iter().all(|z| (z - 0.3).abs() < 1e-6));
        for (p, x) in m.positions.iter().zip(&point(&m, "x").values) {
            assert!((p[0] - x).abs() < 1e-6);
        }
        // oblique plane: z = 1 - x - y ; field x + y + z is 1 everywhere on it
        let m = slice_volume(&v, &plane([0.0, 0.0, 1.0], [1.0, 1.0, 1.0]));
        assert!(!m.indices.is_empty());
        let (x, y, z) = (&point(&m, "x").values, &point(&m, "y").values, &point(&m, "z").values);
        for i in 0..x.len() {
            assert!((x[i] + y[i] + z[i] - 1.0).abs() < 1e-5);
        }
        // the slice carries its cell data
        assert!(m.scalars.iter().any(|a| a.name == "cell" && a.location == ScalarLocation::Cell));
    }

    #[test]
    fn slice_through_vertices_and_empty() {
        let v = grid(2);
        // plane x = 0.5 passes through a whole layer of vertices
        let m = slice_volume(&v, &plane([0.5, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!((area(&m) - 1.0).abs() < 1e-5, "area {}", area(&m));
        assert!(m.positions.iter().all(|p| (p[0] - 0.5).abs() < 1e-6));
        // plane touching only the boundary face x = 0 is seen from the positive side, once
        let m = slice_volume(&v, &plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!((area(&m) - 1.0).abs() < 1e-5, "area {}", area(&m));
        // a plane through one corner only: no area
        let m = slice_volume(&v, &plane([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]));
        assert_eq!(area(&m), 0.0);
        // a plane outside
        let m = slice_volume(&v, &plane([5.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!(m.indices.is_empty() && m.positions.is_empty());
        assert!(Plane::new([0.0; 3], [0.0; 3]).is_none());
    }

    #[test]
    fn clip_keeps_the_positive_half_and_closes_it() {
        for (n, x0) in [(3usize, 0.5), (2, 0.5)] {
            let v = grid(n);
            let m = clip_volume(&v, &plane([x0, 0.0, 0.0], [1.0, 0.0, 0.0]));
            assert!(m.positions.iter().all(|p| p[0] >= 0.5 - 1e-6), "n={n}");
            assert!(m.positions.iter().any(|p| p[0] > 0.99));
            assert!((area(&m) - 4.0).abs() < 1e-4, "n={n} area {}", area(&m));
            assert!((enclosed_volume(&m) - 0.5).abs() < 1e-5, "n={n} volume {}", enclosed_volume(&m));
            // the other half, by flipping the plane
            let o = clip_volume(&v, &plane([x0, 0.0, 0.0], [1.0, 0.0, 0.0]).flipped());
            assert!(o.positions.iter().all(|p| p[0] <= 0.5 + 1e-6));
            assert!((enclosed_volume(&o) - 0.5).abs() < 1e-5);
            assert!(m.scalars.iter().any(|a| a.name == "x"));
        }
    }

    #[test]
    fn clip_degenerate_cases() {
        let v = grid(2);
        // everything kept
        let all = clip_volume(&v, &plane([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!((area(&all) - 6.0).abs() < 1e-5);
        assert!((enclosed_volume(&all) - 1.0).abs() < 1e-5);
        // nothing kept
        let none = clip_volume(&v, &plane([2.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!(none.indices.is_empty());
        // plane along the boundary face x = 1, keep x >= 1: nothing with volume
        let sliver = clip_volume(&v, &plane([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!(enclosed_volume(&sliver).abs() < 1e-9);
        // oblique cut through vertices, keep the corner side
        let c = clip_volume(&v, &plane([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]));
        assert!(enclosed_volume(&c) > 0.0 && enclosed_volume(&c) < 1.0);
        // empty volume
        assert!(clip_volume(&VolumeMesh::default(), &plane([0.0; 3], [1.0, 0.0, 0.0])).indices.is_empty());
    }

    fn tri_mesh() -> MeshData {
        MeshData {
            name: "tri".into(),
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            indices: vec![0, 1, 2],
            normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
            scalars: vec![
                ScalarArray {
                    name: "f".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![0.0, 10.0, 20.0],
                    units: None,
                },
                ScalarArray {
                    name: "c".into(),
                    location: ScalarLocation::Cell,
                    components: 1,
                    values: vec![7.0],
                    units: None,
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn surface_clip_cuts_triangles() {
        let m = clip_mesh(&tri_mesh(), &plane([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!((area(&m) - 0.5).abs() < 1e-6, "{}", area(&m));
        assert!(m.positions.iter().all(|p| p[0] >= 1.0 - 1e-6));
        // f = 5 x + 10 y on this triangle... f(1,0)=5, f(1,1)=15 by linear interpolation
        for (p, f) in m.positions.iter().zip(&point(&m, "f").values) {
            assert!((f - (5.0 * p[0] + 10.0 * p[1])).abs() < 1e-4);
        }
        assert_eq!(m.normals.as_ref().unwrap().len(), m.positions.len());
        let c = m.scalars.iter().find(|a| a.name == "c").unwrap();
        assert_eq!(c.values, vec![7.0; m.triangle_count()]);
        // two kept vertices: a quad becomes two triangles, winding preserved
        let q = clip_mesh(&tri_mesh(), &plane([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]));
        assert_eq!(q.triangle_count(), 2);
        assert!((area(&q) - 1.5).abs() < 1e-6);
        assert!(enclosed_volume_z_up(&q));
        // nothing kept and everything kept
        assert!(clip_mesh(&tri_mesh(), &plane([5.0, 0.0, 0.0], [1.0, 0.0, 0.0])).indices.is_empty());
        assert_eq!(clip_mesh(&tri_mesh(), &plane([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0])).triangle_count(), 1);
        // a plane through a vertex keeps the whole triangle on the kept side
        assert_eq!(clip_mesh(&tri_mesh(), &plane([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])).triangle_count(), 1);
    }

    fn enclosed_volume_z_up(m: &MeshData) -> bool {
        m.indices.as_chunks::<3>().0.iter().all(|t| {
            let p = |i: u32| m.positions[i as usize].map(f64::from);
            cross(sub(p(t[1]), p(t[0])), sub(p(t[2]), p(t[0])))[2] > 0.0
        })
    }

    #[test]
    fn surface_slice_gives_interpolated_segments() {
        let m = slice_mesh(&tri_mesh(), &plane([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]));
        assert!(m.indices.is_empty());
        assert_eq!(m.lines.len(), 2);
        assert_eq!(m.positions.len(), 2);
        let mut ys: Vec<f32> = m.positions.iter().map(|p| p[1]).collect();
        ys.sort_by(f32::total_cmp);
        assert!((ys[0] - 0.0).abs() < 1e-6 && (ys[1] - 1.0).abs() < 1e-6);
        assert!(m.positions.iter().all(|p| (p[0] - 1.0).abs() < 1e-6));
        for (p, f) in m.positions.iter().zip(&point(&m, "f").values) {
            assert!((f - (5.0 * p[0] + 10.0 * p[1])).abs() < 1e-4);
        }
        // plane through a vertex and the opposite edge
        let m = slice_mesh(&tri_mesh(), &plane([0.0, 0.0, 0.0], [1.0, -1.0, 0.0]));
        assert_eq!(m.lines.len(), 2);
        // misses, or only touches a vertex
        assert!(slice_mesh(&tri_mesh(), &plane([9.0, 0.0, 0.0], [1.0, 0.0, 0.0])).lines.is_empty());
        assert!(slice_mesh(&tri_mesh(), &plane([2.0, 0.0, 0.0], [1.0, 0.0, 0.0])).lines.is_empty());
    }
}
