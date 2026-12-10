//! Scene conversion in both directions.

use crate::polygonise::{contour_2d, surface_3d};
use igv_scene as igv;
use physicality_core::{Mesh, MeshTopology};
use physicality_viz_core as pv;
use pv::{FieldSpec, FieldStatus, Object};
use serde_json::Value;
use std::collections::HashMap;

/// Resolution cap per axis when polygonising a 3D SDF.
const SDF3D_CELLS: usize = 48;
/// Cap for 2D SDF grids.
const SDF2D_MAX: usize = 2048;

/// Stable lowercase name of a field status, as written to `field.<name>.status`.
pub fn status_name(s: FieldStatus) -> &'static str {
    match s {
        FieldStatus::Certified => "certified",
        FieldStatus::Sampled => "sampled",
        FieldStatus::MeshDependent => "mesh_dependent",
        FieldStatus::Singular => "singular",
        FieldStatus::Predicted => "predicted",
    }
}

fn dropped(scene: &mut igv::Scene, what: &str) {
    scene.provenance.push(format!("physicality: {what} not representable"));
}

fn color_arr(c: pv::Color) -> [f32; 4] {
    [c.r, c.g, c.b, c.a]
}

fn aabb_center(nodes: &[[f64; 3]]) -> [f64; 3] {
    let mut b = igv::Aabb::EMPTY;
    for p in nodes {
        b.grow(*p);
    }
    if b.is_empty() { [0.0; 3] } else { b.center().to_array() }
}

fn rel_positions(nodes: &[[f64; 3]], origin: [f64; 3]) -> Vec<[f32; 3]> {
    nodes.iter().map(|p| [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]).collect()
}

/// Triangulated surface of a Physicality mesh. Node numbering is preserved so per-node values map directly.
struct Surface {
    nodes: Vec<[f64; 3]>,
    tris: Vec<u32>,
    /// True when each triangle is exactly one source element (so per-cell values map onto triangles).
    one_tri_per_element: bool,
    elements: usize,
}

fn surface(mesh: &Mesh) -> Result<Surface, String> {
    let nodes: Vec<[f64; 3]> = mesh.nodes.iter().map(|n| [n.x, n.y, n.z]).collect();
    let npe = mesh.nodes_per_element();
    if npe == 0 {
        return Err(format!("{:?} topology", mesh.topology));
    }
    let elems: Vec<&[u32]> = mesh.connectivity.chunks_exact(npe).collect();
    if elems.iter().any(|e| e.iter().any(|&i| i as usize >= nodes.len())) {
        return Err("mesh connectivity references a missing node".into());
    }
    let mut tris = Vec::new();
    let mut one = false;
    match mesh.topology {
        MeshTopology::Tri3 => {
            one = true;
            for e in &elems {
                tris.extend_from_slice(e);
            }
        }
        MeshTopology::Quad4 => {
            for e in &elems {
                tris.extend_from_slice(&[e[0], e[1], e[2], e[0], e[2], e[3]]);
            }
        }
        MeshTopology::Tet4 | MeshTopology::Hex8 => {
            // Faces seen once are on the boundary. Hex numbering assumed to follow VTK_HEXAHEDRON.
            let tet: &[&[usize]] = &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[0, 3, 2]];
            let hex: &[&[usize]] =
                &[&[0, 3, 2, 1], &[4, 5, 6, 7], &[0, 1, 5, 4], &[2, 3, 7, 6], &[0, 4, 7, 3], &[1, 2, 6, 5]];
            let local = if mesh.topology == MeshTopology::Tet4 { tet } else { hex };
            let mut count: HashMap<Vec<u32>, u32> = HashMap::new();
            let mut faces: Vec<Vec<u32>> = Vec::new();
            for e in &elems {
                for f in local {
                    let face: Vec<u32> = f.iter().map(|&k| e[k]).collect();
                    let mut key = face.clone();
                    key.sort_unstable();
                    *count.entry(key).or_insert(0) += 1;
                    faces.push(face);
                }
            }
            for face in faces {
                let mut key = face.clone();
                key.sort_unstable();
                if count[&key] == 1 {
                    tris.extend_from_slice(&[face[0], face[1], face[2]]);
                    if face.len() == 4 {
                        tris.extend_from_slice(&[face[0], face[2], face[3]]);
                    }
                }
            }
        }
        MeshTopology::StructuredGrid3D => unreachable!(),
    }
    Ok(Surface { nodes, tris, one_tri_per_element: one, elements: elems.len() })
}

fn mesh_data(name: &str, s: &Surface) -> igv::MeshData {
    let origin = aabb_center(&s.nodes);
    let mut m = igv::MeshData {
        name: name.into(),
        origin,
        positions: rel_positions(&s.nodes, origin),
        indices: s.tris.clone(),
        ..Default::default()
    };
    m.compute_normals();
    m
}

fn material(name: &str, c: [f32; 4]) -> igv::PbrMaterial {
    igv::PbrMaterial {
        name: name.into(),
        base_color: c,
        alpha_mode: if c[3] < 1.0 { igv::AlphaMode::Blend } else { igv::AlphaMode::Opaque },
        ..Default::default()
    }
}

fn add_material(scene: &mut igv::Scene, m: igv::PbrMaterial) -> usize {
    scene.materials.push(m);
    scene.materials.len() - 1
}

fn lines_mesh(name: &str, pts: &[[f64; 3]], lines: Vec<u32>, colors: Option<Vec<[f32; 4]>>) -> igv::MeshData {
    let origin = aabb_center(pts);
    igv::MeshData {
        name: name.into(),
        origin,
        positions: rel_positions(pts, origin),
        lines,
        colors,
        ..Default::default()
    }
}

/// Record field provenance. Without a `FieldSpec` the field is flagged as having none (VIZ_PLAN honesty rule).
fn field_meta(scene: &mut igv::Scene, key: &str, spec: Option<&FieldSpec>) {
    let k = |s: &str| format!("field.{key}.{s}");
    match spec {
        Some(spec) => {
            scene.metadata.insert(k("status"), status_name(spec.status).into());
            scene.metadata.insert(k("units"), spec.units.clone());
            scene.metadata.insert(k("source"), spec.source.clone());
            scene.metadata.insert(k("gradient"), format!("{:?}", spec.gradient).to_lowercase());
            if let Some(b) = pv::caveat_banner(spec) {
                if !scene.banners.contains(&b) {
                    scene.banners.push(b.clone());
                }
                scene.metadata.insert(k("caveat"), b);
            }
        }
        None => {
            let cav = format!("NO PROVENANCE: units, source and status are unknown [{key}]");
            scene.metadata.insert(k("status"), "no_provenance".into());
            scene.metadata.insert(k("caveat"), cav.clone());
            if !scene.banners.contains(&cav) {
                scene.banners.push(cav);
            }
        }
    }
}

fn unique_key(scene: &igv::Scene, wanted: &str) -> String {
    let taken = |k: &str| scene.metadata.contains_key(&format!("field.{k}.status"));
    if !taken(wanted) {
        return wanted.to_string();
    }
    (2..).map(|i| format!("{wanted}#{i}")).find(|k| !taken(k)).unwrap()
}

fn nearest_up(up: [f64; 3]) -> igv::UpAxis {
    let a = up.map(f64::abs);
    let (i, _) = a.iter().enumerate().fold((0, -1.0), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    match (i, up[i] >= 0.0) {
        (0, true) => igv::UpAxis::PosX,
        (0, false) => igv::UpAxis::NegX,
        (1, true) => igv::UpAxis::PosY,
        (1, false) => igv::UpAxis::NegY,
        (_, true) => igv::UpAxis::PosZ,
        (_, false) => igv::UpAxis::NegZ,
    }
}

/// Toolpath segments (start, end, is_feed) from a serialized `ToolpathPlan`.
fn go(pos: &mut Option<[f64; 3]>, to: [f64; 3], feed: bool, segs: &mut Vec<([f64; 3], [f64; 3], bool)>) {
    if let Some(p) = *pos {
        segs.push((p, to, feed));
    }
    *pos = Some(to);
}

/// Toolpath segments (start, end, is_feed) from a serialized `ToolpathPlan`.
fn toolpath_segments(plan: &Value, notes: &mut Vec<String>) -> Vec<([f64; 3], [f64; 3], bool)> {
    let mut segs = Vec::new();
    let vec3 = |v: &Value| -> Option<[f64; 3]> {
        let a = v.as_array()?;
        Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?])
    };
    let Some(steps) = plan.get("steps").and_then(Value::as_array) else {
        notes.push("toolpath plan_json without a `steps` array".into());
        return segs;
    };
    for step in steps {
        let prog = &step["program"];
        let mut pos: Option<[f64; 3]> = None;
        if let Some(moves) = prog.get("Ir").and_then(Value::as_array) {
            for mv in moves {
                if let Some(to) = mv.get("Rapid").and_then(|m| vec3(&m["to"])) {
                    go(&mut pos, to, false, &mut segs);
                } else if let Some(to) = mv.get("Feed").and_then(|m| vec3(&m["to"])) {
                    go(&mut pos, to, true, &mut segs);
                } else if let Some(to) = mv.get("Feed5Axis").and_then(|m| vec3(&m["to"])) {
                    go(&mut pos, to, true, &mut segs);
                } else if let Some(arc) = mv.get("Arc") {
                    if let (Some(to), Some(c)) = (vec3(&arc["to"]), arc["center"].as_array()) {
                        let c = [
                            c.first().and_then(Value::as_f64).unwrap_or(0.0),
                            c.get(1).and_then(Value::as_f64).unwrap_or(0.0),
                        ];
                        let cw = arc["cw"].as_bool().unwrap_or(false);
                        match pos {
                            Some(p) => {
                                let (a0, a1) = ((p[1] - c[1]).atan2(p[0] - c[0]), (to[1] - c[1]).atan2(to[0] - c[0]));
                                let mut d = a1 - a0;
                                if cw && d > 0.0 {
                                    d -= std::f64::consts::TAU;
                                }
                                if !cw && d < 0.0 {
                                    d += std::f64::consts::TAU;
                                }
                                let r = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt();
                                let n = ((d.abs() / 0.1).ceil() as usize).clamp(1, 512);
                                for i in 1..=n {
                                    let t = i as f64 / n as f64;
                                    let a = a0 + d * t;
                                    let q = if i == n {
                                        to
                                    } else {
                                        [c[0] + r * a.cos(), c[1] + r * a.sin(), p[2] + (to[2] - p[2]) * t]
                                    };
                                    go(&mut pos, q, true, &mut segs);
                                }
                            }
                            None => pos = Some(to),
                        }
                    }
                } else if let Some(to) = mv.get("RobotLinear").and_then(|m| vec3(&m["pose"]["position"])) {
                    go(&mut pos, to, true, &mut segs);
                }
                // Non-motion moves (spindle, extrusion, markers, joint moves) draw nothing.
            }
            if moves.iter().any(|m| m.get("RobotJoint").is_some()) {
                notes.push("RobotJoint moves (joint space, no Cartesian position)".into());
            }
        } else if let Some(code) = prog.get("Gcode").and_then(Value::as_str) {
            let mut cur = [0.0f64; 3];
            let mut known = false;
            for line in code.lines() {
                let line = line.split(';').next().unwrap_or("").trim();
                let mut words = line.split_whitespace();
                let feed = match words.next().map(str::to_ascii_uppercase).as_deref() {
                    Some("G0") | Some("G00") => false,
                    Some("G1") | Some("G01") | Some("G2") | Some("G02") | Some("G3") | Some("G03") => true,
                    _ => continue,
                };
                let mut to = cur;
                for w in words {
                    let (axis, val) = w.split_at(1);
                    if let (Some(i), Ok(v)) = ("XYZ".find(axis.to_ascii_uppercase().as_str()), val.parse::<f64>()) {
                        to[i] = v;
                    }
                }
                if known {
                    segs.push((cur, to, feed));
                }
                cur = to;
                known = true;
            }
        } else {
            notes.push("toolpath program form other than Ir or Gcode".into());
        }
    }
    segs
}

/// Convert a Physicality scene into igv-scene, camera and render options.
///
/// Lossy parts are listed in `scene.provenance` as `physicality: <what> not representable`.
pub fn to_igv_scene(p: &pv::Scene) -> (igv::Scene, igv::Camera, igv::RenderOptions) {
    let mut scene = igv::Scene::new(p.name.clone());
    let mut options = igv::RenderOptions::default();
    scene.metadata.insert("source".into(), "physicality-viz-core".into());

    // Camera.
    let c = &p.camera;
    let camera = igv::Camera {
        eye: c.eye,
        target: c.target,
        up: c.up,
        projection: igv::Projection::Perspective { fov_y_deg: c.fov_y.to_degrees() },
    };
    options.up = nearest_up(c.up);
    dropped(&mut scene, "camera near/far planes (igv derives them from scene bounds)");

    // Background.
    match &p.background {
        pv::Background::SolidColor(col) => options.background = color_arr(*col),
        pv::Background::Studio => dropped(&mut scene, "Studio gradient background (default solid background used)"),
        pv::Background::EnvMap { uri } => {
            options.hdri_file = Some(uri.clone());
            options.hdri_skybox = true;
        }
    }

    // Lights.
    for l in &p.lights {
        match l.kind {
            pv::LightKind::Directional { dir } => scene.lights.push(igv::Light {
                kind: igv::LightKind::Directional,
                color: [l.color.r, l.color.g, l.color.b],
                intensity: l.intensity,
                position: [0.0; 3],
                direction: dir.map(f64::from),
                cone: 0.0,
            }),
            pv::LightKind::Ambient => dropped(&mut scene, "ambient light (igv-scene has no ambient light kind)"),
        }
    }

    let mut colouring_set = false;
    let mut skipped_field_style = false;
    for (idx, obj) in p.objects.iter().enumerate() {
        match obj {
            Object::Axes { .. } => {
                options.axes = true;
                dropped(&mut scene, "axes length");
            }
            Object::Mesh { mesh, color } => match surface(mesh) {
                Ok(s) => {
                    let m = add_material(&mut scene, material(&format!("mesh{idx}"), color_arr(*color)));
                    scene.add_mesh(mesh_data(&format!("mesh{idx}"), &s), Some(m));
                }
                Err(e) => dropped(&mut scene, &format!("mesh {idx} ({e})")),
            },
            Object::ScalarField { mesh, values, colormap, range, spec } => {
                let s = match surface(mesh) {
                    Ok(s) => s,
                    Err(e) => {
                        dropped(&mut scene, &format!("scalar field {idx} ({e})"));
                        continue;
                    }
                };
                let location = if values.len() == s.nodes.len() {
                    Some(igv::ScalarLocation::Point)
                } else if values.len() == s.elements && s.one_tri_per_element {
                    Some(igv::ScalarLocation::Cell)
                } else {
                    None
                };
                let mut md = mesh_data(&format!("field{idx}"), &s);
                match location {
                    Some(location) => {
                        let wanted = spec.as_ref().map_or(format!("scalar{idx}"), |s| s.name.clone());
                        let key = unique_key(&scene, &wanted);
                        md.scalars.push(igv::ScalarArray {
                            name: key.clone(),
                            location,
                            components: 1,
                            values: values.iter().map(|v| *v as f32).collect(),
                            units: spec.as_ref().map(|s| s.units.clone()),
                        });
                        field_meta(&mut scene, &key, spec.as_ref());
                        if !colouring_set {
                            colouring_set = true;
                            options.scalar_coloring = Some(key);
                            options.colormap = colormap.clone();
                            options.scalar_range = range.map(|r| [r[0] as f32, r[1] as f32]);
                            options.scalar_bar = true;
                        } else if !skipped_field_style {
                            skipped_field_style = true;
                            dropped(
                                &mut scene,
                                "per-object colormap and range for additional fields (options are global)",
                            );
                        }
                    }
                    None => dropped(
                        &mut scene,
                        &format!(
                            "scalar field {idx} values ({} values fit neither nodes nor triangle cells)",
                            values.len()
                        ),
                    ),
                }
                let m = add_material(&mut scene, material(&format!("field{idx}"), [0.8, 0.8, 0.8, 1.0]));
                scene.add_mesh(md, Some(m));
            }
            Object::VectorField { mesh, vectors, mode, colormap, .. } => {
                let s = match surface(mesh) {
                    Ok(s) => s,
                    Err(e) => {
                        dropped(&mut scene, &format!("vector field {idx} ({e})"));
                        continue;
                    }
                };
                let mut md = mesh_data(&format!("vectors{idx}"), &s);
                if vectors.len() == 3 * s.nodes.len() {
                    let key = unique_key(&scene, &format!("vector{idx}"));
                    md.scalars.push(igv::ScalarArray {
                        name: key.clone(),
                        location: igv::ScalarLocation::Point,
                        components: 3,
                        values: vectors.iter().map(|v| *v as f32).collect(),
                        units: None,
                    });
                    field_meta(&mut scene, &key, None);
                    if !colouring_set {
                        colouring_set = true;
                        options.scalar_coloring = Some(key);
                        options.colormap = colormap.clone();
                        options.scalar_bar = true;
                    }
                } else {
                    dropped(
                        &mut scene,
                        &format!("vector field {idx} values ({} values for {} nodes)", vectors.len(), s.nodes.len()),
                    );
                }
                let what = match mode {
                    pv::FieldMode::VectorGlyph => {
                        "vector glyph (arrow) drawing; magnitude colouring on the mesh instead"
                    }
                    pv::FieldMode::Streamline => "streamline drawing; magnitude colouring on the mesh instead",
                    pv::FieldMode::Scalar => "vector field in scalar mode; magnitude colouring on the mesh",
                };
                dropped(&mut scene, what);
                let m = add_material(&mut scene, material(&format!("vectors{idx}"), [0.8, 0.8, 0.8, 1.0]));
                scene.add_mesh(md, Some(m));
            }
            Object::Toolpath(tv) => {
                let mut notes = Vec::new();
                let mut segs = toolpath_segments(&tv.plan_json, &mut notes);
                let keep = ((tv.t_max.clamp(0.0, 1.0)) * segs.len() as f64).ceil() as usize;
                segs.truncate(keep);
                for n in notes {
                    dropped(&mut scene, &format!("toolpath {idx}: {n}"));
                }
                let mut pts = Vec::with_capacity(segs.len() * 2);
                let mut cols = Vec::with_capacity(segs.len() * 2);
                let mut lines = Vec::with_capacity(segs.len() * 2);
                for (a, b, feed) in &segs {
                    let col = if *feed { [1.0, 0.55, 0.1, 1.0] } else { [0.6, 0.6, 0.6, 1.0] };
                    lines.extend_from_slice(&[pts.len() as u32, pts.len() as u32 + 1]);
                    pts.extend_from_slice(&[*a, *b]);
                    cols.extend_from_slice(&[col, col]);
                }
                dropped(&mut scene, &format!("toolpath {idx} palette {:?} (rapid grey, feed orange used)", tv.palette));
                if pts.is_empty() {
                    dropped(&mut scene, &format!("toolpath {idx} (no drawable moves)"));
                    continue;
                }
                let m = add_material(&mut scene, material(&format!("toolpath{idx}"), [1.0, 1.0, 1.0, 1.0]));
                scene.add_mesh(lines_mesh(&format!("toolpath{idx}"), &pts, lines, Some(cols)), Some(m));
            }
            Object::Sdf2D { sdf, nx, ny, lx, ly, .. } => {
                let (nx, ny) = ((*nx).clamp(2, SDF2D_MAX), (*ny).clamp(2, SDF2D_MAX));
                let (hx, hy) = (lx / (nx - 1) as f64, ly / (ny - 1) as f64);
                let (pts, lines) = contour_2d(&|x, y| sdf.eval(x, y), nx, ny, hx, hy);
                if lines.is_empty() {
                    dropped(&mut scene, &format!("Sdf2D {idx} (zero contour is empty on the {nx}x{ny} grid)"));
                    continue;
                }
                dropped(
                    &mut scene,
                    &format!(
                        "Sdf2D {idx} filled field and boundary_width (zero contour drawn as lines, {nx}x{ny} marching squares)"
                    ),
                );
                let m = add_material(&mut scene, material(&format!("sdf2d{idx}"), [0.9, 0.9, 0.9, 1.0]));
                scene.add_mesh(lines_mesh(&format!("sdf2d{idx}"), &pts, lines, None), Some(m));
            }
            Object::Sdf3D { sdf, .. } => {
                let bb = sdf.aabb();
                if bb.iter().any(|v| !v.is_finite()) || (0..3).any(|i| bb[i + 3] <= bb[i]) {
                    dropped(&mut scene, &format!("Sdf3D {idx} (no finite bounding box to polygonise)"));
                    continue;
                }
                let pad = |i: usize| 0.05 * (bb[i + 3] - bb[i]);
                let lo = [bb[0] - pad(0), bb[1] - pad(1), bb[2] - pad(2)];
                let hi = [bb[3] + pad(0), bb[4] + pad(1), bb[5] + pad(2)];
                let (pts, tris) = surface_3d(&|x, y, z| sdf.eval(x, y, z), lo, hi, [SDF3D_CELLS; 3]);
                dropped(
                    &mut scene,
                    &format!(
                        "Sdf3D {idx} raymarch eps/max_steps (surface polygonised by marching tetrahedra on {SDF3D_CELLS}^3 cells over its bounding box; sharp features are approximate)"
                    ),
                );
                if tris.is_empty() {
                    dropped(&mut scene, &format!("Sdf3D {idx} (empty surface)"));
                    continue;
                }
                let origin = aabb_center(&pts);
                let mut md = igv::MeshData {
                    name: format!("sdf3d{idx}"),
                    origin,
                    positions: rel_positions(&pts, origin),
                    indices: tris,
                    ..Default::default()
                };
                md.compute_normals();
                let m = add_material(&mut scene, material(&format!("sdf3d{idx}"), [0.75, 0.78, 0.85, 1.0]));
                scene.add_mesh(md, Some(m));
            }
        }
    }
    scene.touch();
    (scene, camera, options)
}

/// Build a Physicality mesh object from an igv mesh (triangles only; origin is folded into node positions).
///
/// Lines, normals, UVs, vertex colours and scalar arrays are not carried (Physicality attaches field values to
/// `Object::ScalarField`, not to meshes). `color` becomes the object colour.
pub fn from_igv_mesh(m: &igv::MeshData, color: [f32; 4]) -> Object {
    let nodes = m
        .positions
        .iter()
        .map(|p| {
            nalgebra::Vector3::new(
                m.origin[0] + f64::from(p[0]),
                m.origin[1] + f64::from(p[1]),
                m.origin[2] + f64::from(p[2]),
            )
        })
        .collect();
    let tris = m.indices.len() / 3;
    Object::Mesh {
        mesh: Mesh {
            topology: MeshTopology::Tri3,
            nodes,
            connectivity: m.indices[..tris * 3].to_vec(),
            regions: vec![0; tris],
        },
        color: pv::Color { r: color[0], g: color[1], b: color[2], a: color[3] },
    }
}

/// Accent colour (sRGB RGBA) for a Physicality `FieldStatus`.
fn status_color(s: FieldStatus) -> [f32; 4] {
    match s {
        FieldStatus::Certified => [0.15, 0.85, 0.45, 1.0],
        FieldStatus::Sampled => [0.35, 0.72, 1.0, 1.0],
        FieldStatus::MeshDependent => [1.0, 0.75, 0.15, 1.0],
        FieldStatus::Singular => [1.0, 0.22, 0.18, 1.0],
        FieldStatus::Predicted => [0.92, 0.38, 0.96, 1.0],
    }
}

fn crosshair_segments(
    center: [f64; 3],
    arm: f64,
    col: [f32; 4],
    pts: &mut Vec<[f64; 3]>,
    lines: &mut Vec<u32>,
    cols: &mut Vec<[f32; 4]>,
) {
    for axis in 0..3 {
        let mut a = center;
        let mut b = center;
        a[axis] -= arm;
        b[axis] += arm;
        let base = pts.len() as u32;
        pts.push(a);
        pts.push(b);
        lines.push(base);
        lines.push(base + 1);
        cols.push(col);
        cols.push(col);
    }
}

/// Attach verifier [`pv::Finding`]s to an `igv_scene::Scene` at their geometric locations:
///
/// * `Point`, `Node`, `WitnessPair`, and `PathSample` produce 3D marker / witness-line geometry AND a projected
///   [`igv::Annotation`] callout at the world position.
/// * Non-spatial locations (`Tag`, `Time`, or `None`) and any non-certified finding caveats are added to
///   `scene.banners` and `scene.metadata` so both rendered frames and agents surface them.
pub fn add_findings_to_scene(scene: &mut igv::Scene, findings: &[pv::Finding], reference_mesh: Option<&Mesh>) {
    if findings.is_empty() {
        return;
    }
    let diag = scene.bounds().diagonal();
    let arm = if diag > 1e-6 { diag * 0.03 } else { 0.05 };
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let mut lines: Vec<u32> = Vec::new();
    let mut cols: Vec<[f32; 4]> = Vec::new();

    for f in findings {
        let col = status_color(f.status);
        let st = status_name(f.status);
        let bound = match f.bound_kind {
            pv::BoundKind::Exact => "=",
            pv::BoundKind::LowerBound => ">=",
            pv::BoundKind::UpperBound => "<=",
        };
        let label = if f.units.is_empty() {
            format!("{} {bound} {:.4} [{st}]", f.title, f.value)
        } else {
            format!("{} {bound} {:.4} {} [{st}]", f.title, f.value, f.units)
        };
        let caveat = f
            .caveat
            .clone()
            .or_else(|| (f.status != FieldStatus::Certified).then(|| format!("NON-CERTIFIED ({st}) [{}]", f.id)));

        let prefix = format!("finding.{}", f.id);
        scene.metadata.insert(format!("{prefix}.title"), f.title.clone());
        scene.metadata.insert(format!("{prefix}.value"), format!("{}", f.value));
        scene.metadata.insert(format!("{prefix}.units"), f.units.clone());
        scene.metadata.insert(format!("{prefix}.status"), st.into());
        if let Some(c) = &caveat {
            scene.metadata.insert(format!("{prefix}.caveat"), c.clone());
            if !scene.banners.contains(c) {
                scene.banners.push(c.clone());
            }
        }

        match &f.location {
            Some(pv::FindingLocation::Point(p)) => {
                crosshair_segments(*p, arm, col, &mut pts, &mut lines, &mut cols);
                scene.annotations.push(igv::Annotation { id: f.id.clone(), label, position: *p, color: col, caveat });
            }
            Some(pv::FindingLocation::Node { node }) => {
                let idx = *node as usize;
                let resolved = reference_mesh.and_then(|m| m.nodes.get(idx).map(|n| [n.x, n.y, n.z])).or_else(|| {
                    scene.meshes.first().and_then(|m| {
                        m.positions.get(idx).map(|p| {
                            [
                                m.origin[0] + f64::from(p[0]),
                                m.origin[1] + f64::from(p[1]),
                                m.origin[2] + f64::from(p[2]),
                            ]
                        })
                    })
                });
                if let Some(p) = resolved {
                    crosshair_segments(p, arm, col, &mut pts, &mut lines, &mut cols);
                    scene.annotations.push(igv::Annotation {
                        id: f.id.clone(),
                        label,
                        position: p,
                        color: col,
                        caveat,
                    });
                } else {
                    let b = format!("[node {node}] {label}");
                    if !scene.banners.contains(&b) {
                        scene.banners.push(b);
                    }
                    dropped(scene, &format!("finding '{}' node index {node} out of range", f.id));
                }
            }
            Some(pv::FindingLocation::WitnessPair { a, b }) => {
                let base = pts.len() as u32;
                pts.push(*a);
                pts.push(*b);
                lines.push(base);
                lines.push(base + 1);
                cols.push(col);
                cols.push(col);
                crosshair_segments(*a, arm * 0.75, col, &mut pts, &mut lines, &mut cols);
                crosshair_segments(*b, arm * 0.75, col, &mut pts, &mut lines, &mut cols);
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
                scene.annotations.push(igv::Annotation { id: f.id.clone(), label, position: mid, color: col, caveat });
            }
            Some(pv::FindingLocation::PathSample { index, t }) => {
                let t = t.clamp(0.0, 1.0);
                let seg_idx = *index as usize;
                let resolved = scene.meshes.iter().find_map(|m| {
                    let pair = m.lines.chunks_exact(2).nth(seg_idx)?;
                    let pa = *m.positions.get(pair[0] as usize)?;
                    let pb = *m.positions.get(pair[1] as usize)?;
                    let lerp = |k: usize| m.origin[k] + f64::from(pa[k]) + (f64::from(pb[k]) - f64::from(pa[k])) * t;
                    Some([lerp(0), lerp(1), lerp(2)])
                });
                if let Some(p) = resolved {
                    crosshair_segments(p, arm, col, &mut pts, &mut lines, &mut cols);
                    scene.annotations.push(igv::Annotation {
                        id: f.id.clone(),
                        label,
                        position: p,
                        color: col,
                        caveat,
                    });
                } else {
                    let b = format!("[path seg {index} t={t:.2}] {label}");
                    if !scene.banners.contains(&b) {
                        scene.banners.push(b);
                    }
                }
            }
            Some(pv::FindingLocation::Tag(tag)) => {
                let b = format!("[tag:{tag}] {label}");
                if !scene.banners.contains(&b) {
                    scene.banners.push(b);
                }
            }
            Some(pv::FindingLocation::Time(t)) => {
                let b = format!("[t={t:.3}s] {label}");
                if !scene.banners.contains(&b) {
                    scene.banners.push(b);
                }
            }
            None => {
                if !scene.banners.contains(&label) {
                    scene.banners.push(label);
                }
            }
        }
    }

    if !pts.is_empty() {
        let mat_i = add_material(scene, material("findings_markers", [1.0, 1.0, 1.0, 1.0]));
        scene.add_mesh(lines_mesh("findings_markers", &pts, lines, Some(cols)), Some(mat_i));
    } else {
        scene.touch();
    }
}
