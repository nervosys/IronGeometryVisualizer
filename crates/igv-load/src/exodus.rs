//! Native EXODUS II (`.e`, `.ex2`, `.exo`, `.g`) finite-element mesh & field reader built on [`crate::netcdf::NcFile`].
//!
//! Supports `coordx`/`coordy`/`coordz` and 2D `coord`, element blocks (`HEX8`/`HEX20`/`HEX27`, `TET4`/`TET10`,
//! `WEDGE6`, `PYRAMID5`, `QUAD4`/`SHELL4`, `TRI3`), outer-surface boundary extraction, tetrahedralized `VolumeMesh`
//! (`Scene::volumes`), and both nodal (`vals_nod_var` / `vals_nod_var{k}`) and element (`vals_elem_var{k}eb{b}`)
//! scalar fields.

use crate::netcdf::NcFile;
use crate::vti::compute_smooth_normals;
use glam::DVec3;
use igv_scene::{Aabb, LoadError, MeshData, ScalarArray, ScalarLocation, Scene, VolumeMesh};
use std::collections::HashMap;
use std::path::Path;

pub(crate) fn is_exodus_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        e.eq_ignore_ascii_case("e")
            || e.eq_ignore_ascii_case("ex2")
            || e.eq_ignore_ascii_case("exo")
            || e.eq_ignore_ascii_case("g")
    })
}

pub(crate) fn is_exodus_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("e")
        || h.eq_ignore_ascii_case("ex2")
        || h.eq_ignore_ascii_case("exo")
        || h.eq_ignore_ascii_case("g")
        || h.eq_ignore_ascii_case("exodus")
        || h.eq_ignore_ascii_case("exodusii")
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let nc = NcFile::parse(path, bytes)?;
    load_from_nc(path, &nc, forced)
}

#[derive(Clone, Copy)]
enum ElemKind {
    Hex,
    Tet,
    Wedge,
    Pyramid,
    Quad,
    Tri,
}

fn classify_elem_type(ty: &str, nodes_per_el: usize) -> Option<ElemKind> {
    let up = ty.trim().to_ascii_uppercase();
    if up.starts_with("HEX") {
        Some(ElemKind::Hex)
    } else if up.starts_with("TET") {
        Some(ElemKind::Tet)
    } else if up.starts_with("WEDGE") || up.starts_with("PRISM") {
        Some(ElemKind::Wedge)
    } else if up.starts_with("PYR") {
        Some(ElemKind::Pyramid)
    } else if up.starts_with("QUAD") || up.starts_with("SHELL") {
        Some(ElemKind::Quad)
    } else if up.starts_with("TRI") {
        Some(ElemKind::Tri)
    } else {
        match nodes_per_el {
            8 | 20 | 27 => Some(ElemKind::Hex),
            4 => Some(ElemKind::Quad),
            3 => Some(ElemKind::Tri),
            6 => Some(ElemKind::Wedge),
            5 => Some(ElemKind::Pyramid),
            _ => None,
        }
    }
}

fn cell_faces(kind: ElemKind, c: &[u32]) -> Vec<Vec<u32>> {
    match kind {
        ElemKind::Hex if c.len() >= 8 => vec![
            vec![c[0], c[3], c[2], c[1]],
            vec![c[4], c[5], c[6], c[7]],
            vec![c[0], c[1], c[5], c[4]],
            vec![c[1], c[2], c[6], c[5]],
            vec![c[2], c[3], c[7], c[6]],
            vec![c[3], c[0], c[4], c[7]],
        ],
        ElemKind::Tet if c.len() >= 4 => {
            vec![vec![c[0], c[2], c[1]], vec![c[0], c[1], c[3]], vec![c[1], c[2], c[3]], vec![c[2], c[0], c[3]]]
        }
        ElemKind::Wedge if c.len() >= 6 => vec![
            vec![c[0], c[2], c[1]],
            vec![c[3], c[4], c[5]],
            vec![c[0], c[1], c[4], c[3]],
            vec![c[1], c[2], c[5], c[4]],
            vec![c[2], c[0], c[3], c[5]],
        ],
        ElemKind::Pyramid if c.len() >= 5 => vec![
            vec![c[0], c[3], c[2], c[1]],
            vec![c[0], c[1], c[4]],
            vec![c[1], c[2], c[4]],
            vec![c[2], c[3], c[4]],
            vec![c[3], c[0], c[4]],
        ],
        ElemKind::Quad if c.len() >= 4 => vec![vec![c[0], c[1], c[2], c[3]]],
        ElemKind::Tri if c.len() >= 3 => vec![vec![c[0], c[1], c[2]]],
        _ => Vec::new(),
    }
}

pub(crate) fn load_from_nc(path: &Path, nc: &NcFile<'_>, forced: Option<&str>) -> Result<Scene, LoadError> {
    let num_nodes = nc
        .dim_len("num_nodes")
        .ok_or_else(|| LoadError::Parse(format!("{}: EXODUS II missing 'num_nodes' dimension", path.display())))?;
    if num_nodes == 0 || num_nodes > 20_000_000 {
        return Err(LoadError::Parse(format!("{}: EXODUS II num_nodes={num_nodes} out of range", path.display())));
    }

    // 1. Read node coordinates from `coordx`/`coordy`/`coordz` OR 2D `coord[num_dim, num_nodes]`.
    let mut coords = vec![[0.0f64; 3]; num_nodes];
    if let Some(vx) = nc.var("coordx") {
        let xs = nc.read_f64(vx, 0)?;
        let ys = nc.var("coordy").map(|v| nc.read_f64(v, 0)).transpose()?.unwrap_or_default();
        let zs = nc.var("coordz").map(|v| nc.read_f64(v, 0)).transpose()?.unwrap_or_default();
        for (i, dst) in coords.iter_mut().enumerate() {
            dst[0] = xs.get(i).copied().unwrap_or(0.0);
            dst[1] = ys.get(i).copied().unwrap_or(0.0);
            dst[2] = zs.get(i).copied().unwrap_or(0.0);
        }
    } else if let Some(vc) = nc.var("coord") {
        let flat = nc.read_f64(vc, 0)?;
        let shape = nc.var_shape(vc);
        let ndim = shape.first().copied().unwrap_or(3).min(3);
        for a in 0..ndim {
            for (i, dst) in coords.iter_mut().enumerate() {
                if let Some(&v) = flat.get(a * num_nodes + i) {
                    dst[a] = v;
                }
            }
        }
    } else {
        return Err(LoadError::Parse(format!("{}: EXODUS II missing coordinate variables", path.display())));
    }

    let mut bounds = Aabb::EMPTY;
    for &p in &coords {
        if p.iter().all(|c| c.is_finite()) {
            bounds.grow(p);
        }
    }
    let origin = if !bounds.is_empty() { bounds.center().to_array() } else { [0.0; 3] };
    let positions_all: Vec<[f32; 3]> =
        coords.iter().map(|p| std::array::from_fn(|a| (p[a] - origin[a]) as f32)).collect();

    // 2. Parse element blocks `connect1..=num_el_blk`.
    let num_blks = nc.dim_len("num_el_blk").unwrap_or(1).max(1);
    let mut volume =
        VolumeMesh { name: "exodus".into(), origin, positions: positions_all.clone(), ..Default::default() };
    let mut tet_src_elem: Vec<(usize, usize)> = Vec::new(); // (block_1based, elem_in_block)

    // Map canonical sorted face key -> Option<(oriented_face, cell_centroid, block_1based, elem_in_block)>
    // Setting value to `None` marks an interior shared face (seen twice).
    type FaceEntry = Option<(Vec<u32>, DVec3, usize, usize)>;
    let mut boundary_faces: HashMap<Vec<u32>, FaceEntry> = HashMap::new();
    let mut shell_faces: Vec<(Vec<u32>, usize, usize)> = Vec::new();
    let mut total_elems = 0usize;

    for blk in 1..=num_blks {
        let Some(cv) = nc.var(&format!("connect{blk}")) else { continue };
        let shape = nc.var_shape(cv);
        if shape.len() != 2 || shape[0] == 0 || shape[1] < 3 {
            continue;
        }
        let (n_el, n_per_el) = (shape[0], shape[1]);
        let elem_type_str = cv.attrs.get("elem_type").map(String::as_str).unwrap_or("");
        let Some(kind) = classify_elem_type(elem_type_str, n_per_el) else { continue };
        let conn = nc.read_i32(cv, 0)?;
        if conn.len() < n_el * n_per_el {
            continue;
        }
        total_elems += n_el;

        let is_3d = matches!(kind, ElemKind::Hex | ElemKind::Tet | ElemKind::Wedge | ElemKind::Pyramid);
        for ei in 0..n_el {
            let raw = &conn[ei * n_per_el..(ei + 1) * n_per_el];
            let mut nodes = Vec::with_capacity(n_per_el);
            let mut valid = true;
            for &id1 in raw {
                if id1 <= 0 || (id1 as usize) > num_nodes {
                    valid = false;
                    break;
                }
                nodes.push((id1 - 1) as u32);
            }
            if !valid {
                continue;
            }
            if is_3d {
                let vtk_kind = match kind {
                    ElemKind::Hex => 12u8,
                    ElemKind::Tet => 10u8,
                    ElemKind::Wedge => 13u8,
                    ElemKind::Pyramid => 14u8,
                    _ => 0,
                };
                let corner_n = match kind {
                    ElemKind::Hex => 8,
                    ElemKind::Tet => 4,
                    ElemKind::Wedge => 6,
                    ElemKind::Pyramid => 5,
                    _ => 0,
                };
                if nodes.len() >= corner_n
                    && let Some(tets_added) = volume.add_cell(vtk_kind, &nodes[..corner_n])
                {
                    tet_src_elem.extend(std::iter::repeat_n((blk, ei), tets_added));
                }
                let mut cen = DVec3::ZERO;
                for &nid in &nodes[..corner_n] {
                    cen += DVec3::from_array(coords[nid as usize]);
                }
                cen /= corner_n as f64;
                for face in cell_faces(kind, &nodes) {
                    let mut key = face.clone();
                    key.sort_unstable();
                    boundary_faces.entry(key).and_modify(|slot| *slot = None).or_insert(Some((face, cen, blk, ei)));
                }
            } else {
                for face in cell_faces(kind, &nodes) {
                    shell_faces.push((face, blk, ei));
                }
            }
        }
    }

    // 3. Build surface triangle mesh from outer boundary faces + 2D shell faces.
    let mut surf_indices = Vec::new();
    let mut tri_src_elem: Vec<(usize, usize)> = Vec::new();
    for entry in boundary_faces.into_values().flatten() {
        let (mut face, cell_cen, blk, ei) = entry;
        if face.len() >= 3 {
            let p0 = DVec3::from_array(coords[face[0] as usize]);
            let p1 = DVec3::from_array(coords[face[1] as usize]);
            let p2 = DVec3::from_array(coords[face[2] as usize]);
            let fnrm = (p1 - p0).cross(p2 - p0);
            let fcen =
                face.iter().fold(DVec3::ZERO, |a, &i| a + DVec3::from_array(coords[i as usize])) / face.len() as f64;
            if fnrm.dot(fcen - cell_cen) < 0.0 {
                face.reverse();
            }
            for k in 1..face.len() - 1 {
                surf_indices.extend_from_slice(&[face[0], face[k], face[k + 1]]);
                tri_src_elem.push((blk, ei));
            }
        }
    }
    for (face, blk, ei) in shell_faces {
        for k in 1..face.len() - 1 {
            surf_indices.extend_from_slice(&[face[0], face[k], face[k + 1]]);
            tri_src_elem.push((blk, ei));
        }
    }

    if surf_indices.is_empty() {
        return Err(LoadError::Parse(format!("{}: EXODUS II contains no supported element faces", path.display())));
    }

    // 4. Read nodal & element scalar variables (timestep 0).
    let mut point_scalars: Vec<ScalarArray> = Vec::new();
    if nc.num_recs > 0 {
        let nod_names = nc.var("name_nod_var").and_then(|v| nc.read_string_table(v).ok()).unwrap_or_default();
        if let Some(combined) = nc.var("vals_nod_var") {
            // Layout [time_step, num_nod_var, num_nodes] (e.g. disk_out_ref.ex2).
            let shape = nc.var_shape(combined);
            if shape.len() == 3
                && shape[2] == num_nodes
                && let Ok(vals) = nc.read_f64(combined, 0)
            {
                let nvars = shape[1];
                for vi in 0..nvars {
                    let start = vi * num_nodes;
                    if start + num_nodes <= vals.len() {
                        let name = nod_names
                            .get(vi)
                            .filter(|s| !s.is_empty())
                            .cloned()
                            .unwrap_or_else(|| format!("nod_var_{}", vi + 1));
                        point_scalars.push(ScalarArray {
                            name,
                            location: ScalarLocation::Point,
                            components: 1,
                            values: vals[start..start + num_nodes]
                                .iter()
                                .map(|&x| if x.is_finite() { x as f32 } else { 0.0 })
                                .collect(),
                            units: None,
                        });
                    }
                }
            }
        } else {
            // Layout vals_nod_var1, vals_nod_var2, ... (e.g. box.exo, small.ex2, single_timestep.e).
            let nvars = nod_names.len().max(nc.dim_len("num_nod_var").unwrap_or(0));
            for vi in 0..nvars {
                let Some(v) = nc.var(&format!("vals_nod_var{}", vi + 1)) else { continue };
                if let Ok(vals) = nc.read_f64(v, 0)
                    && vals.len() == num_nodes
                {
                    let name = nod_names
                        .get(vi)
                        .filter(|s| !s.is_empty())
                        .cloned()
                        .unwrap_or_else(|| format!("nod_var_{}", vi + 1));
                    point_scalars.push(ScalarArray {
                        name,
                        location: ScalarLocation::Point,
                        components: 1,
                        values: vals.iter().map(|&x| if x.is_finite() { x as f32 } else { 0.0 }).collect(),
                        units: None,
                    });
                }
            }
        }
    }

    let mut surf_cell_scalars: Vec<ScalarArray> = Vec::new();
    let mut vol_cell_scalars: Vec<ScalarArray> = Vec::new();
    if nc.num_recs > 0 {
        let elem_names = nc.var("name_elem_var").and_then(|v| nc.read_string_table(v).ok()).unwrap_or_default();
        let n_evars = elem_names.len().max(nc.dim_len("num_elem_var").unwrap_or(0));
        for vi in 0..n_evars {
            let mut per_blk: HashMap<usize, Vec<f32>> = HashMap::new();
            for blk in 1..=num_blks {
                if let Some(v) = nc.var(&format!("vals_elem_var{}eb{blk}", vi + 1))
                    && let Ok(vals) = nc.read_f64(v, 0)
                {
                    per_blk.insert(blk, vals.into_iter().map(|x| if x.is_finite() { x as f32 } else { 0.0 }).collect());
                }
            }
            if per_blk.is_empty() {
                continue;
            }
            let name =
                elem_names.get(vi).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| format!("elem_var_{}", vi + 1));
            let s_vals: Vec<f32> = tri_src_elem
                .iter()
                .map(|&(blk, ei)| per_blk.get(&blk).and_then(|v| v.get(ei).copied()).unwrap_or(0.0))
                .collect();
            surf_cell_scalars.push(ScalarArray {
                name: name.clone(),
                location: ScalarLocation::Cell,
                components: 1,
                values: s_vals,
                units: None,
            });
            if !volume.is_empty() {
                let v_vals: Vec<f32> = tet_src_elem
                    .iter()
                    .map(|&(blk, ei)| per_blk.get(&blk).and_then(|v| v.get(ei).copied()).unwrap_or(0.0))
                    .collect();
                vol_cell_scalars.push(ScalarArray {
                    name,
                    location: ScalarLocation::Cell,
                    components: 1,
                    values: v_vals,
                    units: None,
                });
            }
        }
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("exodus");
    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), "EXODUS II".into());
    if nc.num_recs > 0 {
        scene.metadata.insert("timesteps".into(), nc.num_recs.to_string());
    }

    let normals = compute_smooth_normals(&positions_all, &surf_indices);
    let mut mesh_scalars = point_scalars.clone();
    mesh_scalars.extend(surf_cell_scalars);
    scene.add_mesh(
        MeshData {
            name: stem.into(),
            origin,
            positions: positions_all,
            normals: Some(normals),
            indices: surf_indices,
            scalars: mesh_scalars,
            ..Default::default()
        },
        None,
    );

    if !volume.is_empty() {
        volume.name = stem.into();
        volume.scalars = point_scalars;
        volume.scalars.extend(vol_cell_scalars);
        scene.add_volume(volume);
    }

    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as EXODUS II (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as EXODUS II ({num_nodes} nodes, {total_elems} elems, {} block(s), {} timestep(s))",
            path.display(),
            num_blks,
            nc.num_recs
        ),
    });
    scene.touch();
    Ok(scene)
}
