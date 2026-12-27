//! Converter `Mesh`/`PointCloud`/curve data -> `igv_scene` geometry.

use crate::weld;
use igc_core::Vec3;
use igc_geom::{AttributeData, Domain, Mesh, PointCloud};
use igv_scene::{MeshData, PointData, ScalarArray, ScalarLocation};
use rayon::prelude::*;
use std::collections::HashMap;

const PAR_THRESHOLD: usize = 200_000;

/// A numeric attribute flattened to `f32` tuples.
struct Flat {
    name: String,
    domain: Domain,
    comps: usize,
    v: Vec<f32>,
}

impl Flat {
    fn len(&self) -> usize {
        self.v.len() / self.comps.max(1)
    }
}

fn flatten(name: &str, domain: Domain, data: &AttributeData<f64>) -> Option<Flat> {
    let (comps, v): (usize, Vec<f32>) = match data {
        AttributeData::Scalar(a) => (1, a.iter().map(|x| *x as f32).collect()),
        AttributeData::Vec2(a) => (2, a.iter().flat_map(|p| p.c.map(|x| x as f32)).collect()),
        AttributeData::Vec3(a) => (3, a.iter().flat_map(|p| p.c.map(|x| x as f32)).collect()),
        AttributeData::Vec4(a) => (4, a.iter().flat_map(|p| p.c.map(|x| x as f32)).collect()),
        AttributeData::Int(a) => (1, a.iter().map(|x| *x as f32).collect()),
        AttributeData::Bool(_) | AttributeData::Text(_) => return None,
    };
    Some(Flat { name: name.to_string(), domain, comps, v })
}

fn is_identity(indices: &[u32]) -> bool {
    let ok = |(ch, c): (usize, &[u32])| c.iter().enumerate().all(|(i, &v)| v as usize == ch * 65_536 + i);
    if indices.len() >= PAR_THRESHOLD {
        indices.par_chunks(65_536).enumerate().all(ok)
    } else {
        indices.chunks(65_536).enumerate().all(ok)
    }
}

fn is_standard(name: &str) -> bool {
    matches!(name, "normal" | "uv" | "color" | "tangent")
}

type Bounds = ([f64; 3], [f64; 3]);

fn merge_bounds(a: Bounds, b: Bounds) -> Bounds {
    let (mut lo, mut hi) = a;
    for i in 0..3 {
        lo[i] = lo[i].min(b.0[i]);
        hi[i] = hi[i].max(b.1[i]);
    }
    (lo, hi)
}

/// Bounding-box centre of an f64 point set (the geometry origin).
fn centre_of(points: &[Vec3<f64>]) -> [f64; 3] {
    let identity: Bounds = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let fold = |(mut lo, mut hi): Bounds, p: &Vec3<f64>| {
        for i in 0..3 {
            if p.c[i].is_finite() {
                lo[i] = lo[i].min(p.c[i]);
                hi[i] = hi[i].max(p.c[i]);
            }
        }
        (lo, hi)
    };
    let (lo, hi) = if points.len() >= PAR_THRESHOLD {
        points.par_chunks(65_536).map(|c| c.iter().fold(identity, fold)).reduce(|| identity, merge_bounds)
    } else {
        points.iter().fold(identity, fold)
    };
    let mut o = [0.0; 3];
    for i in 0..3 {
        if lo[i] <= hi[i] {
            o[i] = 0.5 * (lo[i] + hi[i]);
        }
    }
    o
}

fn relative_positions(points: &[Vec3<f64>], origin: [f64; 3]) -> Vec<[f32; 3]> {
    let f = |p: &Vec3<f64>| {
        let r = [(p.c[0] - origin[0]) as f32, (p.c[1] - origin[1]) as f32, (p.c[2] - origin[2]) as f32];
        // Non-finite input would poison bounds and picking; park it at the origin.
        if r.iter().all(|x| x.is_finite()) { r } else { [0.0; 3] }
    };
    if points.len() >= PAR_THRESHOLD { points.par_iter().map(f).collect() } else { points.iter().map(f).collect() }
}

fn arr2(v: &[f32]) -> Vec<[f32; 2]> {
    v.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect()
}
fn arr3(v: &[f32]) -> Vec<[f32; 3]> {
    v.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect()
}
fn arr4(v: &[f32]) -> Vec<[f32; 4]> {
    v.as_chunks::<4>().0.iter().map(|c| [c[0], c[1], c[2], c[3]]).collect()
}
pub(crate) fn srgb_to_linear(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}
fn srgb_to_linear_rgba(c: [f32; 4]) -> [f32; 4] {
    [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), c[3]]
}
fn colors(comps: usize, v: &[f32]) -> Option<Vec<[f32; 4]>> {
    match comps {
        4 => Some(arr4(v)),
        3 => Some(v.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect()),
        _ => None,
    }
}

/// For each unwelded vertex: (source vertex, source corner).
struct Unweld {
    src: Vec<(u32, u32)>,
}

fn gather(f: &Flat, un: &Unweld) -> Vec<f32> {
    let n = f.comps;
    let mut out = Vec::with_capacity(un.src.len() * n);
    for &(v, c) in &un.src {
        let i = if f.domain == Domain::Corner { c } else { v } as usize;
        out.extend_from_slice(&f.v[i * n..i * n + n]);
    }
    out
}

/// Convert a converter mesh. Consumes it so index buffers are moved, not copied.
/// Returns `None` when the mesh has nothing drawable.
pub(crate) fn convert_mesh(m: Mesh<f64>, notes: &mut Vec<String>) -> Option<MeshData> {
    convert_mesh_with_options(m, notes, false)
}

/// Like [`convert_mesh`], optionally disabling triangle-soup vertex welding (needed to preserve 1-to-1 vertex
/// correspondence for glTF skinning and morph target accessors on unindexed primitives).
pub(crate) fn convert_mesh_with_options(
    mut m: Mesh<f64>,
    notes: &mut Vec<String>,
    skip_soup_weld: bool,
) -> Option<MeshData> {
    let nv = m.positions.len();
    if nv == 0 || m.indices.is_empty() {
        return None;
    }
    let name = m.name.clone();
    let num_faces = m.num_faces();
    let num_corners = m.indices.len();

    // ---- attributes, validated against their declared domains ----
    let mut flats: Vec<Flat> = Vec::new();
    for (aname, a) in m.attributes.iter() {
        let expected = match a.domain {
            Domain::Vertex => nv,
            Domain::Face => num_faces,
            Domain::Corner => num_corners,
            Domain::Object => continue,
        };
        if a.len() != expected {
            notes.push(format!(
                "mesh '{name}': attribute '{aname}' has {} values, expected {expected}; ignored",
                a.len()
            ));
            continue;
        }
        if let Some(f) = flatten(aname, a.domain, &a.data) {
            flats.push(f);
        }
    }

    // ---- triangulate (fan), remembering source corner / face ----
    let polygons = m.face_offsets.is_some() && !m.is_triangulated();
    let has_corner_attr = flats.iter().any(|f| f.domain == Domain::Corner);
    let has_face_attr = flats.iter().any(|f| f.domain == Domain::Face);
    let mut tri_corner: Option<Vec<u32>> = None;
    let mut tri_face: Option<Vec<u32>> = None;
    let mut dropped = 0usize;
    let indices: Vec<u32> = if polygons {
        let mut idx = Vec::with_capacity(num_corners);
        let mut cm = Vec::new();
        let mut fm = Vec::new();
        for f in 0..num_faces {
            let face = m.face(f);
            let base = m.face_corner_start(f) as u32;
            for k in 1..face.len().saturating_sub(1) {
                let tri = [face[0], face[k], face[k + 1]];
                if tri.iter().any(|&i| i as usize >= nv) {
                    dropped += 1;
                    continue;
                }
                idx.extend_from_slice(&tri);
                if has_corner_attr {
                    cm.extend_from_slice(&[base, base + k as u32, base + k as u32 + 1]);
                }
                if has_face_attr {
                    fm.push(f as u32);
                }
            }
        }
        if has_corner_attr {
            tri_corner = Some(cm);
        }
        if has_face_attr {
            tri_face = Some(fm);
        }
        idx
    } else {
        let mut idx = std::mem::take(&mut m.indices);
        idx.truncate(idx.len() / 3 * 3);
        if idx.iter().any(|&i| i as usize >= nv) {
            // Rare: drop bad triangles, keeping corner/face maps aligned.
            let mut keep = Vec::with_capacity(idx.len());
            let mut cm = Vec::new();
            let mut fm = Vec::new();
            for (t, tri) in idx.as_chunks::<3>().0.iter().enumerate() {
                if tri.iter().any(|&i| i as usize >= nv) {
                    dropped += 1;
                    continue;
                }
                keep.extend_from_slice(tri);
                cm.extend_from_slice(&[3 * t as u32, 3 * t as u32 + 1, 3 * t as u32 + 2]);
                fm.push(t as u32);
            }
            tri_corner = Some(cm);
            tri_face = Some(fm);
            keep
        } else {
            idx
        }
    };
    if dropped > 0 {
        notes.push(format!("mesh '{name}': dropped {dropped} triangle(s) with out-of-range indices"));
    }
    if indices.is_empty() {
        return None;
    }
    let corner_of = |c: usize| -> u32 { tri_corner.as_ref().map_or(c as u32, |t| t[c]) };

    // ---- geometry origin and f32 positions ----
    let origin = centre_of(&m.positions);
    let mut pos32 = relative_positions(&m.positions, origin);
    drop(std::mem::take(&mut m.positions));

    // ---- triangle soup: weld identical positions, then crease-angle normals ----
    // Only when no per-vertex/per-corner data could differ between duplicates (face data is per triangle and
    // survives, since the triangle order is unchanged). Welding a soup typically cuts vertices ~6x.
    let mut indices = indices;
    let mut soup_normals: Option<Vec<[f32; 3]>> = None;
    if !skip_soup_weld && nv == indices.len() && flats.iter().all(|f| f.domain == Domain::Face) && is_identity(&indices)
    {
        let weld::Welded { indices: widx, positions: wpos } = weld::weld(&pos32);
        indices = widx;
        pos32 = wpos;
        soup_normals = Some(weld::crease_normals(&mut pos32, &mut indices, weld::CREASE_DEGREES));
        notes.push(format!(
            "mesh '{name}': welded triangle soup {nv} -> {} vertices; normals use a {} degree crease angle",
            pos32.len(),
            weld::CREASE_DEGREES
        ));
    }

    let mut out = MeshData { name: name.clone(), origin, ..Default::default() };

    // ---- unweld when corner attributes exist (dedupe identical corners) ----
    let unweld = if has_corner_attr {
        let corner_attrs: Vec<&Flat> = flats.iter().filter(|f| f.domain == Domain::Corner).collect();
        let total: usize = corner_attrs.iter().map(|f| f.comps).sum();
        let mut src: Vec<(u32, u32)> = Vec::new();
        let mut new_idx = Vec::with_capacity(indices.len());
        if total <= 16 {
            let mut map: HashMap<(u32, [u32; 16]), u32> = HashMap::with_capacity(nv);
            for (c, &v) in indices.iter().enumerate() {
                let sc = corner_of(c);
                let mut key = [0u32; 16];
                let mut k = 0;
                for f in &corner_attrs {
                    let s = sc as usize * f.comps;
                    for j in 0..f.comps {
                        key[k] = f.v[s + j].to_bits();
                        k += 1;
                    }
                }
                let next = src.len() as u32;
                let id = *map.entry((v, key)).or_insert_with(|| {
                    src.push((v, sc));
                    next
                });
                new_idx.push(id);
            }
        } else {
            for (c, &v) in indices.iter().enumerate() {
                new_idx.push(src.len() as u32);
                src.push((v, corner_of(c)));
            }
        }
        indices = new_idx;
        Some(Unweld { src })
    } else {
        None
    };
    out.positions = match &unweld {
        Some(un) => un.src.iter().map(|&(v, _)| pos32[v as usize]).collect(),
        None => pos32,
    };
    let tri_count = indices.len() / 3;
    out.indices = indices;
    out.normals = soup_normals;

    // ---- distribute attributes ----
    for f in flats {
        match f.domain {
            Domain::Face => {
                if is_standard(&f.name) {
                    continue;
                }
                let values = match &tri_face {
                    Some(fm) => {
                        let mut vals = Vec::with_capacity(fm.len() * f.comps);
                        for &fi in fm {
                            vals.extend_from_slice(&f.v[fi as usize * f.comps..(fi as usize + 1) * f.comps]);
                        }
                        vals
                    }
                    None if f.len() == tri_count => f.v,
                    None => continue,
                };
                out.scalars.push(ScalarArray {
                    name: f.name,
                    location: ScalarLocation::Cell,
                    components: f.comps as u32,
                    values,
                    units: None,
                });
            }
            Domain::Vertex | Domain::Corner => {
                let comps = f.comps;
                let std_name = is_standard(&f.name);
                let name = f.name.clone();
                let v = match &unweld {
                    Some(un) => gather(&f, un),
                    None => f.v,
                };
                match (name.as_str(), comps) {
                    ("normal", 3) => out.normals = Some(arr3(&v)),
                    ("uv", 2) => out.uvs = Some(arr2(&v)),
                    ("color", c) => out.colors = colors(c, &v),
                    ("tangent", 4) => out.tangents = Some(arr4(&v)),
                    _ if std_name => {}
                    _ => out.scalars.push(ScalarArray {
                        name,
                        location: ScalarLocation::Point,
                        components: comps as u32,
                        values: v,
                        units: None,
                    }),
                }
            }
            Domain::Object => {}
        }
    }

    // No stated normals and no soup welding: leave them unset so the renderer shades flat from screen-space
    // derivatives, as F3D/VTK does (a smooth average would round off a cube's edges).
    Some(out)
}

/// Split a converted mesh by its per-triangle `material` scalar (the converter's per-face material index).
///
/// Returns `(sub-mesh, material)` pairs in order of first appearance, where `material` is an index into the
/// scene's material table, or `None` (face value `-1`, or outside the table) for "use the node's material".
/// A mesh without the attribute, or whose triangles all share one value, comes back whole and un-reindexed.
/// Otherwise each sub-mesh keeps only the vertices its triangles use, with every vertex attribute and
/// per-triangle scalar carried across; the `material` scalar itself is kept on each part.
#[cfg(test)]
pub(crate) fn split_by_material(md: MeshData, material_count: usize) -> Vec<(MeshData, Option<usize>)> {
    split_by_material_with_remap(md, material_count).into_iter().map(|(m, mat, _)| (m, mat)).collect()
}

/// Like [`split_by_material`], also returning each split part's `new_vertex -> original_vertex` remap (`None` when
/// unsplit and identity).
pub(crate) fn split_by_material_with_remap(
    md: MeshData,
    material_count: usize,
) -> Vec<(MeshData, Option<usize>, Option<Vec<u32>>)> {
    let tri_count = md.indices.len() / 3;
    let per_tri: Option<Vec<Option<usize>>> = md
        .scalars
        .iter()
        .find(|s| s.name == igc_geom::attribute::names::MATERIAL && s.location == ScalarLocation::Cell)
        .filter(|s| s.components == 1 && s.values.len() == tri_count)
        .map(|s| {
            s.values
                .iter()
                .map(|&v| (v >= 0.0 && v.is_finite()).then_some(v as usize).filter(|&m| m < material_count))
                .collect()
        });
    let Some(per_tri) = per_tri else { return vec![(md, None, None)] };
    let mut order: Vec<Option<usize>> = Vec::new();
    let mut groups: HashMap<Option<usize>, Vec<u32>> = HashMap::new();
    for (t, m) in per_tri.iter().enumerate() {
        groups
            .entry(*m)
            .or_insert_with(|| {
                order.push(*m);
                Vec::new()
            })
            .push(t as u32);
    }
    if order.len() <= 1 {
        let m = order.first().copied().flatten();
        return vec![(md, m, None)];
    }
    let nv = md.positions.len();
    order
        .into_iter()
        .map(|key| {
            let tris = &groups[&key];
            let mut remap = vec![u32::MAX; nv];
            let mut used: Vec<u32> = Vec::new();
            let mut indices = Vec::with_capacity(tris.len() * 3);
            for &t in tris {
                for &v in &md.indices[t as usize * 3..t as usize * 3 + 3] {
                    if remap[v as usize] == u32::MAX {
                        remap[v as usize] = used.len() as u32;
                        used.push(v);
                    }
                    indices.push(remap[v as usize]);
                }
            }
            let scalars = md
                .scalars
                .iter()
                .filter_map(|s| {
                    let comps = s.components.max(1) as usize;
                    let (ids, expect) = match s.location {
                        ScalarLocation::Cell => (tris, tri_count),
                        ScalarLocation::Point => (&used, nv),
                    };
                    (s.values.len() == expect * comps).then(|| ScalarArray {
                        values: ids
                            .iter()
                            .flat_map(|&i| s.values[i as usize * comps..(i as usize + 1) * comps].iter().copied())
                            .collect(),
                        ..s.clone()
                    })
                })
                .collect();
            let name = match key {
                Some(m) => format!("{} [material {m}]", md.name),
                None => md.name.clone(),
            };
            let part = MeshData {
                name,
                origin: md.origin,
                positions: used.iter().map(|&i| md.positions[i as usize]).collect(),
                normals: md.normals.as_ref().map(|v| used.iter().map(|&i| v[i as usize]).collect()),
                uvs: md.uvs.as_ref().map(|v| used.iter().map(|&i| v[i as usize]).collect()),
                colors: md.colors.as_ref().map(|v| used.iter().map(|&i| v[i as usize]).collect()),
                tangents: md.tangents.as_ref().map(|v| used.iter().map(|&i| v[i as usize]).collect()),
                indices,
                lines: Vec::new(),
                line_color: md.line_color,
                scalars,
            };
            (part, key, Some(used))
        })
        .collect()
}

/// A set of polylines as a line-only mesh.
pub(crate) fn lines_mesh(name: &str, polylines: &[Vec<Vec3<f64>>]) -> Option<MeshData> {
    let all: Vec<Vec3<f64>> = polylines.iter().flatten().copied().collect();
    if all.len() < 2 {
        return None;
    }
    let origin = centre_of(&all);
    let positions = relative_positions(&all, origin);
    let mut lines = Vec::new();
    let mut base = 0u32;
    for pl in polylines {
        for i in 1..pl.len() as u32 {
            lines.extend_from_slice(&[base + i - 1, base + i]);
        }
        base += pl.len() as u32;
    }
    Some(MeshData { name: name.to_string(), origin, positions, lines, ..Default::default() })
}

/// Convert a point cloud.
pub(crate) fn convert_cloud(c: PointCloud<f64>, notes: &mut Vec<String>) -> Option<PointData> {
    let n = c.positions.len();
    if n == 0 {
        return None;
    }
    let origin = centre_of(&c.positions);
    let mut out = PointData {
        name: c.name.clone(),
        origin,
        positions: relative_positions(&c.positions, origin),
        ..Default::default()
    };
    let mut intensity: Option<Vec<f32>> = None;
    for (name, a) in c.attributes.iter() {
        if a.domain != Domain::Vertex && a.domain != Domain::Corner {
            continue;
        }
        if a.len() != n {
            notes.push(format!(
                "cloud '{}': attribute '{name}' has {} values for {n} points; ignored",
                c.name,
                a.len()
            ));
            continue;
        }
        let Some(f) = flatten(name, a.domain, &a.data) else { continue };
        match (name, f.comps) {
            ("normal", 3) => out.normals = Some(arr3(&f.v)),
            // F3D shows a point cloud's per-point RGB (`--coloring-mode=direct`) as display values, so the file's
            // colours are sRGB; the scene stores linear.
            ("color", k) => out.colors = colors(k, &f.v).map(|c| c.into_iter().map(srgb_to_linear_rgba).collect()),
            _ => {
                if name == "intensity" && f.comps == 1 {
                    intensity = Some(f.v.clone());
                }
                out.scalars.push(ScalarArray {
                    name: f.name,
                    location: ScalarLocation::Point,
                    components: f.comps as u32,
                    values: f.v,
                    units: None,
                });
            }
        }
    }
    if out.colors.is_none()
        && let Some(i) = intensity
    {
        let (lo, hi) = i
            .iter()
            .filter(|x| x.is_finite())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &x| (l.min(x), h.max(x)));
        if lo < hi {
            out.colors = Some(
                i.iter()
                    .map(|&x| {
                        let g = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
                        [g, g, g, 1.0]
                    })
                    .collect(),
            );
            notes.push(format!("cloud '{}': no colours; grey ramp generated from intensity [{lo}, {hi}]", c.name));
        }
    }
    Some(out)
}
