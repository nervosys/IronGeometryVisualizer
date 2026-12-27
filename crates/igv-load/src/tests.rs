use super::*;
use igc_core::{CoordinateFrame, Mat4, Transform, Vec3};
use igc_formats::{ExportContext, Format};
use igc_geom::{Document, GeometryRef, Material, Node, PointCloud, primitives};
use igv_scene::{AlphaMode, Geometry, LoadError, Loader};
use std::path::PathBuf;

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join("igv-load-tests").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_doc(doc: &Document<f64>, format: Format, path: &Path) {
    let reg = Registry::with_builtins();
    let bytes = reg.write_as(format, doc, &ExportContext::for_path(path)).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn cube_doc(frame: CoordinateFrame) -> Document<f64> {
    let mut doc = Document::new(frame);
    doc.add_mesh_node(primitives::box_mesh::<f64>(Vec3::new(20.0, 10.0, 5.0)).with_name("part"), None).unwrap();
    doc
}

fn extents(scene: &Scene) -> [f64; 3] {
    let b = scene.bounds();
    [b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]]
}

#[test]
fn binary_and_ascii_stl() {
    let d = dir("stl");
    for (fmt, name) in [(Format::StlBinary, "b.stl"), (Format::StlAscii, "a.stl")] {
        let p = d.join(name);
        write_doc(&cube_doc(CoordinateFrame::CAD_MM), fmt, &p);
        let s = ConverterLoader::new().load(&p).unwrap();
        assert_eq!(s.meshes.len(), 1, "{name}");
        assert_eq!(s.meshes[0].triangle_count(), 12, "{name}");
        assert_eq!(s.instances.len(), 1);
        assert!(s.meshes[0].normals.is_some());
        let e = extents(&s);
        assert!((e[0] - 20.0).abs() < 1e-4 && (e[1] - 10.0).abs() < 1e-4 && (e[2] - 5.0).abs() < 1e-4, "{e:?}");
        assert!(s.metadata.contains_key("up"));
        assert!(s.provenance[0].contains("loaded"));
    }
}

#[test]
fn large_coordinates_keep_precision_via_origin() {
    let d = dir("big");
    let mut doc = Document::new(CoordinateFrame::CAD_MM);
    let mut m = primitives::box_mesh::<f64>(Vec3::new(1.0, 1.0, 1.0)).with_name("far");
    m.transform(&Mat4::from_translation(Vec3::new(4_500_000.25, 5_000_000.5, 12.0)));
    doc.add_mesh_node(m, None).unwrap();
    let p = d.join("far.stl");
    write_doc(&doc, Format::StlBinary, &p);
    let s = ConverterLoader::new().load(&p).unwrap();
    let mesh = &s.meshes[0];
    assert!((mesh.origin[0] - 4_500_000.25).abs() < 1.0);
    assert!(mesh.positions.iter().all(|p| p.iter().all(|c| c.abs() <= 0.51)));
}

#[test]
fn obj_with_mtl_and_texture() {
    let d = dir("obj");
    image::RgbaImage::from_pixel(4, 4, image::Rgba([200, 10, 10, 255])).save(d.join("tex.png")).unwrap();
    std::fs::write(
        d.join("m.obj"),
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n\
         vn 0 0 1\nusemtl brick\nf 1/1/1 2/2/1 3/3/1 4/4/1\n",
    )
    .unwrap();
    std::fs::write(
        d.join("m.mtl"),
        "newmtl brick\nKd 0.5 0.25 0.1\nd 0.5\nmap_Kd tex.png\nmap_Bump missing_normal.png\n",
    )
    .unwrap();
    let s = ConverterLoader::new().load(&d.join("m.obj")).unwrap();
    assert_eq!(s.meshes[0].triangle_count(), 2, "quad triangulated");
    assert_eq!(s.meshes[0].positions.len(), 4);
    assert!(s.meshes[0].uvs.is_some());
    assert_eq!(s.materials.len(), 1);
    let m = &s.materials[0];
    assert_eq!(m.name, "brick");
    assert_eq!(m.alpha_mode, AlphaMode::Blend);
    assert_eq!(m.base_color_texture, Some(0));
    assert_eq!(m.normal_texture, None, "missing texture dropped");
    assert_eq!(s.textures.len(), 1);
    assert!(s.textures[0].srgb);
    assert_eq!((s.textures[0].width, s.textures[0].height), (4, 4));
    assert_eq!(s.textures[0].rgba8.len(), 64);
    assert!(s.provenance.iter().any(|p| p.contains("texture skipped")), "{:?}", s.provenance);
    assert_eq!(s.instances[0].material, Some(0));
}

#[test]
fn ply_with_colours() {
    let d = dir("ply");
    let p = d.join("c.ply");
    std::fs::write(
        &p,
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\n\
         property list uchar int vertex_indices\nend_header\n\
         0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n3 0 1 2\n",
    )
    .unwrap();
    let s = ConverterLoader::new().load(&p).unwrap();
    let c = s.meshes[0].colors.as_ref().expect("colours");
    assert_eq!(c.len(), 3);
    assert!(c[0][0] > 0.9 && c[0][1] < 0.1);
    assert_eq!(s.meshes[0].triangle_count(), 1);
}

#[test]
fn glb_scene_graph_and_materials() {
    let d = dir("glb");
    let mut doc = Document::new(CoordinateFrame::GLTF);
    let mut mat = Material::named("steel");
    mat.metallic = 1.0;
    mat.roughness = 0.2;
    mat.base_color = [0.5, 0.5, 0.6, 1.0];
    let mid = doc.add_material(mat);
    let mesh_id = doc.add_mesh(primitives::box_mesh::<f64>(Vec3::splat(1.0)).with_name("box"));

    let mut parent = Node::new("parent");
    parent.transform = Transform::from_translation(Vec3::new(1.0, 0.0, 0.0));
    let p = doc.scene.add(parent, None).unwrap();
    let mut child = Node::new("child");
    child.transform = Transform::from_translation(Vec3::new(0.0, 2.0, 0.0));
    child.geometry.push(GeometryRef::Mesh(mesh_id));
    child.material = Some(mid);
    doc.scene.add(child, Some(p)).unwrap();
    let mut second = Node::new("second");
    second.geometry.push(GeometryRef::Mesh(mesh_id));
    doc.scene.add(second, Some(p)).unwrap();

    let path = d.join("s.glb");
    write_doc(&doc, Format::Glb, &path);
    let s = ConverterLoader::new().load(&path).unwrap();
    assert!(!s.meshes.is_empty());
    assert_eq!(s.instances.len(), 2);
    let inst = s.instances.iter().find(|i| i.name == "child").unwrap();
    assert_eq!(&inst.transform[12..15], &[1.0, 2.0, 0.0]);
    assert!(inst.visible);
    assert!(matches!(inst.geometry, Geometry::Mesh(_)));
    assert_eq!(s.materials[inst.material.unwrap()].name, "steel");
    assert!((s.materials[0].metallic - 1.0).abs() < 1e-6);
    assert_eq!(s.metadata["up"], "+y");
    assert_eq!(s.units.as_deref(), Some("m"));
}

#[test]
fn point_cloud_with_intensity() {
    let d = dir("xyz");
    let mut doc = Document::new(CoordinateFrame::UNITLESS_Z_UP);
    let mut c =
        PointCloud::from_points(vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(-4.0, 5.0, 6.0), Vec3::new(0.5, 0.25, 0.125)]);
    c.attributes.set("intensity", igc_geom::Domain::Vertex, igc_geom::AttributeData::Scalar(vec![0.0, 0.5, 1.0]));
    let id = doc.add_cloud(c);
    let mut n = Node::new("scan");
    n.geometry.push(GeometryRef::PointCloud(id));
    doc.scene.add(n, None).unwrap();
    let p = d.join("p.pcd");
    write_doc(&doc, Format::Pcd, &p);
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(s.points.len(), 1);
    assert_eq!(s.points[0].positions.len(), 3);
    assert_eq!(s.instances[0].geometry, Geometry::Points(0));
    assert_eq!(s.metadata["up"], "+z");
    assert!(s.units.is_none());
}

#[test]
fn nurbs_surface_is_tessellated() {
    let d = dir("nurbs");
    let mut doc = Document::new(CoordinateFrame::CAD_MM);
    let cps: Vec<Vec3<f64>> = (0..3).flat_map(|i| (0..3).map(move |j| Vec3::new(i as f64, j as f64, 0.0))).collect();
    let surf = igc_geom::NurbsSurface::b_spline(2, 2, 3, 3, cps).unwrap();
    doc.add_surface(surf);
    let scene = convert_document(doc, &d, &d.join("x.igx"));
    assert!(scene.meshes[0].triangle_count() > 0);
    assert_eq!(scene.instances.len(), 1, "identity instance for node-less document");
}

#[test]
fn errors_are_mapped() {
    let d = dir("err");
    let l = ConverterLoader::new();
    assert!(matches!(l.load(&d.join("nope.stl")), Err(LoadError::NotFound(_))));
    assert!(matches!(l.load(&d), Err(LoadError::Io(_))));
    std::fs::write(d.join("junk.stl"), b"\x00\x01garbage garbage garbage").unwrap();
    let e = l.load(&d.join("junk.stl")).unwrap_err();
    assert!(matches!(e, LoadError::Parse(_) | LoadError::UnsupportedFormat(_)), "{e}");
    std::fs::write(d.join("junk.bin"), vec![0xABu8; 300]).unwrap();
    let e = l.load(&d.join("junk.bin")).unwrap_err();
    assert!(matches!(e, LoadError::UnsupportedFormat(_)), "{e}");
    std::fs::write(d.join("trunc.glb"), b"glTF\x02\x00\x00\x00\xff\xff").unwrap();
    assert!(l.load(&d.join("trunc.glb")).is_err());
    std::fs::write(d.join("empty.obj"), b"").unwrap();
    let _ = l.load(&d.join("empty.obj")); // must not panic
}

#[test]
fn formats_listed() {
    let f = ConverterLoader::new().formats();
    let stl = f.iter().find(|f| f.name == "stl-binary").unwrap();
    assert_eq!(stl.extensions, vec!["stl"]);
    assert_eq!(stl.carries, "triangles only");
    assert!(f.iter().any(|f| f.name == "glb"));
    assert!(f.len() >= 12);
}

/// Timing for a generated 1M-triangle binary STL. Run with
/// `cargo test -p igv-load --release -- --ignored --nocapture million`.
#[test]
#[ignore]
fn million_triangle_stl_timing() {
    let base = std::env::var_os("IGV_TMP").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("igv-tmp"));
    std::fs::create_dir_all(&base).unwrap();
    let path = base.join("million.stl");
    let n = 1_000_000usize;
    let mut buf = Vec::with_capacity(84 + n * 50);
    buf.extend_from_slice(&[0u8; 80]);
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    let side = 1000usize;
    for t in 0..n {
        let (x, y) = ((t / 2 % side) as f32, (t / 2 / side) as f32);
        let tri: [[f32; 3]; 3] = if t % 2 == 0 {
            [[x, y, 0.0], [x + 1.0, y, 0.0], [x, y + 1.0, 0.0]]
        } else {
            [[x + 1.0, y, 0.0], [x + 1.0, y + 1.0, 0.0], [x, y + 1.0, 0.0]]
        };
        for f in [0.0f32, 0.0, 1.0] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        for v in tri {
            for c in v {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        buf.extend_from_slice(&[0, 0]);
    }
    std::fs::write(&path, &buf).unwrap();
    drop(buf);
    let l = ConverterLoader::new();
    let t0 = std::time::Instant::now();
    let s = l.load(&path).unwrap();
    let dt = t0.elapsed();
    println!("loaded {} triangles in {dt:?}", s.meshes[0].triangle_count());
    assert_eq!(s.meshes[0].triangle_count(), n);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn hidden_nodes_hide_their_subtree() {
    let d = dir("vis");
    let mut doc = Document::new(CoordinateFrame::GLTF);
    let mesh_id = doc.add_mesh(primitives::box_mesh::<f64>(Vec3::splat(1.0)).with_name("box"));
    let mut parent = Node::new("parent");
    parent.visible = false;
    let p = doc.scene.add(parent, None).unwrap();
    let mut child = Node::new("child");
    child.geometry.push(GeometryRef::Mesh(mesh_id));
    doc.scene.add(child, Some(p)).unwrap();
    let s = convert_document(doc, &d, &d.join("x.glb"));
    assert_eq!(s.instances.len(), 1);
    assert!(!s.instances[0].visible);
}

// ---------------------------------------------------------------------------------------------------------------
// Triangle-soup welding and crease-angle normals
// ---------------------------------------------------------------------------------------------------------------

/// Explode an indexed mesh into a soup: one vertex per corner, identity indices, no attributes.
fn soup_of(m: &igc_geom::Mesh<f64>) -> igc_geom::Mesh<f64> {
    let tri = m.triangulated();
    let positions: Vec<Vec3<f64>> = tri.indices.iter().map(|&i| tri.positions[i as usize]).collect();
    let indices: Vec<u32> = (0..positions.len() as u32).collect();
    igc_geom::Mesh::from_triangles(positions, indices)
}

fn load_soup(m: igc_geom::Mesh<f64>) -> Scene {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let d = dir(&format!("soup-scratch-{}", NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut doc = Document::new(CoordinateFrame::UNITLESS_Z_UP);
    doc.add_mesh_node(m.with_name("soup"), None).unwrap();
    convert_document(doc, &d, &d.join("soup.igx"))
}

/// Deterministic pseudo-random numbers (no extra dependency).
fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state >> 33
}

fn key3(p: [f32; 3], scale: f32) -> [i32; 3] {
    p.map(|c| (c * scale).round() as i32)
}

#[test]
fn weld_merges_exact_duplicates_in_first_occurrence_order() {
    // Large enough for several stage-A blocks and the parallel stage B; duplicates are spread across blocks.
    let mut s = 7u64;
    let uniq: Vec<[f32; 3]> =
        (0..150_000).map(|i| [i as f32 * 0.25, (lcg(&mut s) % 1000) as f32, -(i as f32)]).collect();
    let mut soup: Vec<[f32; 3]> = Vec::new();
    for c in 0..600_000usize {
        let u = if c % 5 == 0 { (lcg(&mut s) as usize) % uniq.len() } else { (c * 7919) % uniq.len() };
        soup.push(uniq[u]);
    }
    // -0.0 and +0.0 are the same position; a one-ulp difference is not.
    soup[10] = [0.0, 0.0, 0.0];
    soup[400_000] = [-0.0, -0.0, 0.0];
    soup[500_000] = [f32::from_bits(1), 0.0, 0.0];
    let w = weld::weld(&soup);
    let expected: std::collections::HashSet<[u32; 3]> = soup.iter().map(|p| weld::key_of(*p)).collect();
    assert_eq!(w.positions.len(), expected.len());
    assert_eq!(w.indices.len(), soup.len());
    let mut next = 0u32;
    for (c, &id) in w.indices.iter().enumerate() {
        assert_eq!(weld::key_of(w.positions[id as usize]), weld::key_of(soup[c]), "corner {c}");
        if id == next {
            next += 1; // first occurrence: ids are handed out in order
        } else {
            assert!(id < next, "corner {c}: id {id} skipped ahead of {next}");
        }
    }
    assert_eq!(next as usize, w.positions.len());
    assert_eq!(w.indices[400_000], w.indices[10], "-0.0 welds to +0.0");
    assert_ne!(w.indices[500_000], w.indices[10], "one ulp apart stays distinct");
    // Tiny inputs take the serial path.
    let small = weld::weld(&[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0; 3]]);
    assert_eq!(small.indices, vec![0, 0, 1]);
    assert_eq!(small.positions, vec![[1.0, 2.0, 3.0], [0.0; 3]]);
    assert!(weld::weld(&[]).indices.is_empty());
}

#[test]
fn soup_cube_keeps_sharp_edges() {
    let cube = primitives::box_mesh::<f64>(Vec3::new(2.0, 2.0, 2.0));
    let soup = soup_of(&cube);
    assert_eq!(soup.positions.len(), 36);
    let scene = load_soup(soup);
    let m = &scene.meshes[0];
    assert_eq!(m.triangle_count(), 12);
    // 8 corners x 3 faces meeting there: welded, then split at the 90 degree creases.
    assert_eq!(m.positions.len(), 24, "{} vertices", m.positions.len());
    let distinct: std::collections::HashSet<[i32; 3]> = m.positions.iter().map(|p| key3(*p, 1000.0)).collect();
    assert_eq!(distinct.len(), 8, "eight distinct corner positions");
    let normals = m.normals.as_ref().expect("normals");
    for n in normals {
        let axis = n.iter().filter(|c| c.abs() > 0.999).count();
        let zero = n.iter().filter(|c| c.abs() < 1e-3).count();
        assert!(axis == 1 && zero == 2, "normal {n:?} is not axis aligned (sharp edges lost)");
    }
    // Flat look: all three corners of every triangle share one normal, and it points away from the centre.
    for t in m.indices.as_chunks::<3>().0 {
        let (a, b, c) = (normals[t[0] as usize], normals[t[1] as usize], normals[t[2] as usize]);
        assert_eq!((a, b), (b, c));
        let centroid: [f32; 3] =
            std::array::from_fn(|i| (0..3).map(|k| m.positions[t[k] as usize][i]).sum::<f32>() / 3.0);
        assert!(a.iter().zip(centroid).map(|(n, p)| n * p).sum::<f32>() > 0.5);
    }
    // Each corner position carries exactly three distinct normals.
    let mut per_pos: std::collections::HashMap<[i32; 3], std::collections::HashSet<[i32; 3]>> = Default::default();
    for (p, n) in m.positions.iter().zip(normals) {
        per_pos.entry(key3(*p, 1000.0)).or_default().insert(key3(*n, 100.0));
    }
    assert!(per_pos.values().all(|s| s.len() == 3));
}

#[test]
fn soup_sphere_welds_to_expected_count_and_stays_smooth() {
    let sphere = primitives::sphere_mesh::<f64>(1.0, 48, 24);
    let reference = sphere.triangulated();
    let soup = soup_of(&sphere);
    let corners = soup.positions.len();
    // Unique positions (exact duplicates only, which is what the weld merges).
    let expected: std::collections::HashSet<[u32; 3]> =
        soup.positions.iter().map(|p| weld::key_of([p.c[0] as f32, p.c[1] as f32, p.c[2] as f32])).collect();
    let scene = load_soup(soup);
    let m = &scene.meshes[0];
    assert_eq!(m.triangle_count(), reference.num_faces());
    assert!(corners > 4 * m.positions.len(), "soup {corners} -> {} vertices", m.positions.len());
    assert_eq!(m.positions.len(), expected.len(), "smooth surface: one vertex per unique position, no splits");
    // Smooth, radial normals (7.5 degree steps are far below the crease angle).
    let normals = m.normals.as_ref().unwrap();
    for (p, n) in m.positions.iter().zip(normals) {
        let abs = [m.origin[0] + f64::from(p[0]), m.origin[1] + f64::from(p[1]), m.origin[2] + f64::from(p[2])];
        let len = (abs[0] * abs[0] + abs[1] * abs[1] + abs[2] * abs[2]).sqrt();
        let dot = (abs[0] * f64::from(n[0]) + abs[1] * f64::from(n[1]) + abs[2] * f64::from(n[2])) / len;
        assert!(dot > 0.98, "normal at {abs:?} deviates from radial (dot {dot})");
    }
}

#[test]
fn soup_with_face_data_is_welded_and_keeps_it() {
    let cube = primitives::box_mesh::<f64>(Vec3::new(1.0, 1.0, 1.0));
    let mut soup = soup_of(&cube);
    let faces = soup.num_faces();
    let values: Vec<f64> = (0..faces).map(|f| f as f64 * 1.5).collect();
    soup.attributes.set("pressure", igc_geom::Domain::Face, igc_geom::AttributeData::Scalar(values.clone()));
    // The stated per-face normals are ignored (the winding is authoritative), exactly as for STL.
    soup.attributes.set(
        "normal",
        igc_geom::Domain::Face,
        igc_geom::AttributeData::Vec3(vec![Vec3::new(0.0, 0.0, 1.0); faces]),
    );
    let scene = load_soup(soup);
    let m = &scene.meshes[0];
    assert_eq!(m.positions.len(), 24, "welded and split at the creases");
    let arr = m.scalars.iter().find(|s| s.name == "pressure").expect("face scalar kept");
    assert_eq!(arr.location, igv_scene::ScalarLocation::Cell);
    assert_eq!(arr.values, values.iter().map(|v| *v as f32).collect::<Vec<_>>(), "per-triangle order unchanged");
    let n = m.normals.as_ref().unwrap();
    assert!(n.iter().all(|n| (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-4));
    assert!(n.iter().any(|n| n[2].abs() < 0.5), "the stated +Z normals were not used");
}

#[test]
fn soup_with_vertex_or_corner_data_is_not_welded() {
    let cube = primitives::box_mesh::<f64>(Vec3::new(1.0, 1.0, 1.0));
    // Per-vertex colours: duplicates may legitimately differ, so nothing is merged.
    let mut a = soup_of(&cube);
    let n = a.positions.len();
    a.attributes.set(
        "color",
        igc_geom::Domain::Vertex,
        igc_geom::AttributeData::Vec3((0..n).map(|i| Vec3::new(i as f64 / n as f64, 0.5, 0.25)).collect()),
    );
    let sa = load_soup(a);
    assert_eq!(sa.meshes[0].positions.len(), 36);
    assert_eq!(sa.meshes[0].colors.as_ref().map(Vec::len), Some(36));
    // Per-corner UVs: the existing unweld path keeps distinct corners distinct.
    let mut b = soup_of(&cube);
    b.attributes.set(
        "uv",
        igc_geom::Domain::Corner,
        igc_geom::AttributeData::Vec2((0..n).map(|i| igc_core::Vec2::new(i as f64, 0.0)).collect()),
    );
    let sb = load_soup(b);
    assert_eq!(sb.meshes[0].positions.len(), 36);
    assert_eq!(sb.meshes[0].uvs.as_ref().map(Vec::len), Some(36));
    // An indexed (non-identity) mesh is left alone.
    let sc = load_soup(cube);
    assert_eq!(sc.meshes[0].triangle_count(), 12);
}

#[test]
fn crease_normals_are_deterministic_and_split_only_at_creases() {
    roof_check(40); // serial paths
    roof_check(200); // 480K corners: parallel weld, adjacency and normals
}

/// A roof: two 45 degree planes meeting at a 90 degree ridge, each `n` x `n` quads, as a soup. The interior stays
/// smooth (one vertex per grid point) and only the ridge column is split in two.
fn roof_check(n: usize) {
    let mut tris: Vec<Vec3<f64>> = Vec::new();
    for side in 0..2 {
        for i in 0..n {
            for j in 0..n {
                let (x0, x1) = (i as f64, i as f64 + 1.0);
                let (z0, z1) = (j as f64, j as f64 + 1.0);
                // side 0 rises from y=0 to y=n along +x; side 1 descends from the ridge at x=n.
                let pt = |x: f64, z: f64| {
                    if side == 0 { Vec3::new(x, x, z) } else { Vec3::new(n as f64 + x, n as f64 - x, z) }
                };
                let (p0, p1, p2, p3) = (pt(x0, z0), pt(x1, z0), pt(x1, z1), pt(x0, z1));
                tris.extend_from_slice(&[p0, p1, p2, p0, p2, p3]);
            }
        }
    }
    let idx: Vec<u32> = (0..tris.len() as u32).collect();
    let mesh = igc_geom::Mesh::from_triangles(tris, idx);
    let first = load_soup(mesh.clone());
    let second = load_soup(mesh);
    assert_eq!(first.meshes[0], second.meshes[0], "parallel weld and normals are deterministic");
    let m = &first.meshes[0];
    let grid = (2 * n + 1) * (n + 1);
    assert_eq!(m.positions.len(), grid + (n + 1), "{} vertices", m.positions.len());
    let normals = m.normals.as_ref().unwrap();
    let on_plane = normals
        .iter()
        .filter(|nrm| {
            (nrm[0].abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01
                && (nrm[1].abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01
                && nrm[2].abs() < 1e-3
        })
        .count();
    assert_eq!(on_plane, normals.len(), "every vertex normal is one of the two plane normals");
}

/// A binary STL on disk takes the fast path; it must agree with the converter's `f64` path.
#[test]
fn binary_stl_fast_path_matches_converter_path() {
    let d = dir("stl-fast");
    let mut doc = Document::new(CoordinateFrame::CAD_MM);
    let mut mesh = primitives::sphere_mesh::<f64>(3.0, 40, 20).with_name("ball");
    mesh.transform(&Mat4::from_translation(Vec3::new(250_000.5, -3_000.25, 17.0)));
    doc.add_mesh_node(mesh, None).unwrap();
    let path = d.join("ball.stl");
    write_doc(&doc, Format::StlBinary, &path);

    let fast = ConverterLoader::new().load(&path).unwrap();
    // The reference: the converter's reader plus the generic mesh conversion (which also welds soups).
    let (cdoc, _) = Registry::with_builtins().read_path(&path).unwrap();
    let generic = convert_document(cdoc, &d, &path);

    assert_eq!(fast.meshes.len(), 1);
    let (a, b) = (&fast.meshes[0], &generic.meshes[0]);
    assert_eq!(a.name, b.name);
    assert_eq!(a.origin, b.origin);
    assert_eq!(a.triangle_count(), b.triangle_count());
    assert_eq!(a.positions, b.positions, "same unique vertices in the same order");
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.normals, b.normals);
    assert_eq!(fast.metadata["up"], generic.metadata["up"]);
    assert_eq!(fast.metadata["format"], "stl-binary");
    assert_eq!(fast.units, generic.units);
    assert_eq!(fast.instances.len(), generic.instances.len());
    assert_eq!(fast.instances[0].name, generic.instances[0].name);
    assert!(fast.provenance[0].contains("loaded") && fast.provenance[0].contains("stl-binary"));
    assert!(fast.provenance.iter().any(|p| p.contains("welded")), "{:?}", fast.provenance);
    assert!((fast.bounds().max[0] - generic.bounds().max[0]).abs() < 1e-9);
    assert!(a.positions.len() * 4 < a.triangle_count() * 3, "welded: {} vertices", a.positions.len());
}

#[test]
fn truncated_or_odd_binary_stl_falls_back_to_converter_errors() {
    let d = dir("stl-trunc");
    // Header claims 10 triangles but only 3 follow: not binary-sized, so the converter reports it.
    let mut bytes = vec![0u8; 80];
    bytes.extend_from_slice(&10u32.to_le_bytes());
    bytes.extend_from_slice(&[0u8; 150]);
    std::fs::write(d.join("short.stl"), &bytes).unwrap();
    let e = ConverterLoader::new().load(&d.join("short.stl")).unwrap_err();
    assert!(matches!(e, LoadError::Parse(_)), "{e}");
    // Zero triangles: left to the converter as well (no fast-path mesh with nothing to draw).
    let mut empty = vec![0u8; 80];
    empty.extend_from_slice(&0u32.to_le_bytes());
    std::fs::write(d.join("empty.stl"), &empty).unwrap();
    let _ = ConverterLoader::new().load(&d.join("empty.stl"));
}

// ---- 3D Gaussian splats ------------------------------------------------------------------------------------------

/// A binary little-endian 3DGS PLY with `n` splats and `rest` `f_rest_*` columns. Property values are a pure function
/// of (splat, column) so tests can predict them.
fn splat_ply(n: usize, rest: usize) -> Vec<u8> {
    let mut names: Vec<String> =
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"].iter().map(|s| s.to_string()).collect();
    names.extend((0..rest).map(|i| format!("f_rest_{i}")));
    names.extend(
        ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].iter().map(|s| s.to_string()),
    );
    let mut out = format!("ply\nformat binary_little_endian 1.0\nelement vertex {n}\n").into_bytes();
    for name in &names {
        out.extend_from_slice(format!("property float {name}\n").as_bytes());
    }
    out.extend_from_slice(b"end_header\n");
    for i in 0..n {
        for name in &names {
            let v: f32 = match name.as_str() {
                "x" => 1000.0 + i as f32,
                "y" => -2000.0 + 2.0 * i as f32,
                "z" => 5.0,
                "nx" | "ny" | "nz" => 0.0,
                "f_dc_0" => 1.0,
                "f_dc_1" => 0.0,
                "f_dc_2" => -1.0,
                "opacity" => 0.0,
                "scale_0" => 0.0,
                "scale_1" => 1.0f32.ln(),
                "scale_2" => 2.0f32.ln(),
                "rot_0" => 2.0,
                "rot_1" => 0.0,
                "rot_2" => 0.0,
                "rot_3" => 0.0,
                // f_rest_k = 100 * i + k, so channel-major position is visible after the reorder.
                other => {
                    let k: usize = other.trim_start_matches("f_rest_").parse().unwrap();
                    100.0 * i as f32 + k as f32
                }
            };
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// splat-transform stores merged splats with their opacity as it is, which may be above 1.
#[test]
fn linear_splat_opacity_is_read() {
    let d = dir("splat-linear");
    let mut float = splat_ply(2, 0);
    let at = float.windows(16).position(|w| w == b"property float o").unwrap();
    float.splice(at..at + 22, *b"property float opacity_linear");
    // Opacity is the tenth column of seventeen; the second splat gets e, whose flat top covers twice as much.
    let row = float.len() - 17 * 4;
    float[row + 36..row + 40].copy_from_slice(&std::f32::consts::E.to_le_bytes());
    // Another first property type sends the same splats through the converter's reader.
    let mut general = float.clone();
    let x = general.windows(16).position(|w| w == b"property float x").unwrap();
    general.splice(x..x, *b"property uchar tag\n");
    let body = general.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    general.insert(body, 0);
    general.insert(body + 1 + 17 * 4, 0);
    for (name, bytes) in [("plain", float), ("general", general)] {
        let p = d.join(format!("{name}.ply"));
        std::fs::write(&p, bytes).unwrap();
        let s = ConverterLoader::new().load(&p).unwrap();
        assert_eq!(s.splats.len(), 1, "{name}");
        let s = &s.splats[0];
        assert_eq!(s.opacities, [0.0, 1.0], "{name}");
        assert!(
            (s.scales[0][2] - 2.0).abs() < 1e-5 && (s.scales[1][2] - 8f32.sqrt()).abs() < 1e-5,
            "{name}: {:?}",
            s.scales
        );
    }
}

#[test]
fn gaussian_splat_ply_becomes_splats_not_points() {
    let d = dir("splat-synth");
    let p = d.join("g.ply");
    std::fs::write(&p, splat_ply(3, 9)).unwrap();
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(s.points.is_empty() && s.meshes.is_empty(), "no point cloud for a 3DGS file");
    assert_eq!(s.splats.len(), 1);
    assert_eq!(s.instances.len(), 1);
    assert_eq!(s.instances[0].geometry, Geometry::Splats(0));
    let sp = &s.splats[0];
    assert_eq!(sp.len(), 3);
    // Positions are relative to the bounding-box centre origin, which is kept in f64.
    assert!((sp.origin[0] - 1001.0).abs() < 1e-9 && (sp.origin[1] - -1998.0).abs() < 1e-9, "{:?}", sp.origin);
    assert!((sp.positions[0][0] - -1.0).abs() < 1e-6 && (sp.positions[2][1] - 2.0).abs() < 1e-6);
    // scale = exp(log value); opacity = sigmoid(0) = 0.5; rotation normalised (2,0,0,0) -> identity.
    assert!(sp.scales[1][0] == 1.0 && (sp.scales[1][1] - 1.0).abs() < 1e-6 && (sp.scales[1][2] - 2.0).abs() < 1e-6);
    assert!((sp.opacities[0] - 0.5).abs() < 1e-6);
    assert_eq!(sp.rotations[0], [1.0, 0.0, 0.0, 0.0]);
    // colour = 0.5 + C0 * f_dc
    let c0 = 0.282_094_79f32;
    assert!(
        (sp.colors[0][0] - (0.5 + c0)).abs() < 1e-6
            && (sp.colors[0][1] - 0.5).abs() < 1e-6
            && (sp.colors[0][2] - (0.5 - c0)).abs() < 1e-6
    );
    // degree 1: 3 coefficients; file order is R0 R1 R2 G0 G1 G2 B0 B1 B2 -> per-coefficient RGB triples.
    assert_eq!(sp.sh_degree, 1);
    assert_eq!(sp.sh_rest.len(), 3 * 3 * 3);
    let i = 2usize;
    let base = 100.0 * i as f32;
    let expect: Vec<f32> = (0..3).flat_map(|j| (0..3).map(move |ch| base + (ch * 3 + j) as f32)).collect();
    assert_eq!(&sp.sh_rest[i * 9..i * 9 + 9], expect.as_slice());
    assert!(s.provenance.iter().any(|p| p.contains("3DGS PLY (3 splats")), "{:?}", s.provenance);
    let b = s.bounds();
    assert!(b.min[0] < 1000.0 && b.max[0] > 1002.0, "bounds include the 3-sigma padding");
}

#[test]
fn gaussian_splat_ply_degrees() {
    let d = dir("splat-degrees");
    for (rest, degree) in [(0usize, 0u32), (9, 1), (24, 2), (45, 3)] {
        let p = d.join(format!("g{rest}.ply"));
        std::fs::write(&p, splat_ply(4, rest)).unwrap();
        let s = ConverterLoader::new().load(&p).unwrap();
        let sp = &s.splats[0];
        assert_eq!(sp.sh_degree, degree, "{rest} f_rest columns");
        assert_eq!(sp.sh_rest.len(), 4 * rest);
    }
}

#[test]
fn plain_point_ply_stays_a_point_cloud() {
    let d = dir("splat-negative");
    let mut doc = Document::new(CoordinateFrame::UNITLESS_Z_UP);
    let mut cloud = PointCloud::from_points(vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0)]).with_name("scan");
    cloud.attributes.set("opacity", igc_geom::Domain::Vertex, igc_geom::AttributeData::Scalar(vec![0.1, 0.2]));
    let id = doc.add_cloud(cloud);
    let mut node = Node::new("scan");
    node.geometry.push(GeometryRef::PointCloud(id));
    doc.scene.add(node, None).unwrap();
    let p = d.join("scan.ply");
    write_doc(&doc, Format::PlyBinary, &p);
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(s.splats.is_empty());
}

/// F3D's real 3DGS file: 2655 splats, SH degree 3.
#[test]
fn bonsai_small_ply_loads_as_splats() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data/bonsai_small.ply");
    if !p.exists() {
        eprintln!("SKIP: {} not present", p.display());
        return;
    }
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(s.points.is_empty());
    assert_eq!(s.splats.len(), 1);
    let sp = &s.splats[0];
    assert_eq!(sp.len(), 2655);
    assert_eq!(sp.sh_degree, 3);
    assert_eq!(sp.sh_rest.len(), 2655 * 15 * 3);
    assert!(sp.opacities.iter().all(|o| (0.0..=1.0).contains(o)));
    assert!(sp.scales.iter().all(|s| s.iter().all(|v| *v > 0.0 && v.is_finite())));
    assert!(
        sp.rotations
            .iter()
            .all(|q| ((q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt() - 1.0).abs() < 1e-4)
    );
    // SH degree-0 colours are display colours centred on 0.5: almost all inside a generous range.
    let inside = sp.colors.iter().filter(|c| c.iter().all(|v| (-0.5..=1.5).contains(v))).count();
    assert!(inside * 100 >= sp.len() * 99, "{inside} of {} colours in range", sp.len());
    let b = s.bounds();
    let ext = [b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]];
    assert!(ext.iter().all(|e| e.is_finite() && *e > 0.01 && *e < 1.0e4), "{ext:?}");
    eprintln!("bonsai_small: bounds {:?} .. {:?}", b.min, b.max);
}

#[test]
fn dot_splat_file_becomes_splats() {
    let d = dir("splat-dotsplat");
    let p = d.join("two.splat");
    let mut bytes = Vec::new();
    for (pos, rgba) in [([1.0f32, 2.0, 3.0], [255u8, 0, 0, 255]), ([-1.0, 0.0, 5.0], [0, 255, 0, 128])] {
        for v in pos.iter().chain(&[0.1f32, 0.2, 0.3]) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&rgba);
        bytes.extend_from_slice(&[255, 128, 128, 128]);
    }
    std::fs::write(&p, bytes).unwrap();
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(s.points.is_empty());
    assert_eq!(s.splats.len(), 1);
    let sp = &s.splats[0];
    assert_eq!(sp.positions.len(), 2);
    assert!((sp.colors[0][0] - 1.0).abs() < 1e-5 && sp.colors[0][1].abs() < 1e-5);
    assert!((sp.opacities[1] - 128.0 / 255.0).abs() < 1e-4);
    assert!((sp.scales[0][2] - 0.3).abs() < 1e-5);
}

#[test]
fn embedded_glb_textures_are_attached() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data/WaterBottle.glb");
    if !p.exists() {
        return;
    }
    let scene = ConverterLoader::new().load(&p).unwrap();
    assert!(scene.textures.len() >= 4, "{} textures", scene.textures.len());
    let m = &scene.materials[0];
    assert!(m.base_color_texture.is_some());
    assert!(m.normal_texture.is_some());
    assert!(m.metallic_roughness_texture.is_some());
    assert!(m.emissive_texture.is_some());
    assert!(scene.textures.iter().all(|t| t.width > 0 && t.rgba8.len() == (t.width * t.height * 4) as usize));
}

#[test]
fn f3d_glb_is_unlit() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data/f3d.glb");
    if !p.exists() {
        return;
    }
    let scene = ConverterLoader::new().load(&p).unwrap();
    assert!(scene.materials.iter().any(|m| m.unlit));
}

/// A STEP file with one square face, coloured sRGB (1, 0.5, 0) by a `STYLED_ITEM`.
const COLOURED_SQUARE: &str = "ISO-10303-21;
HEADER;
ENDSEC;
DATA;
    #1 = CARTESIAN_POINT('',(0.,0.,0.));
#2 = CARTESIAN_POINT('',(1.,0.,0.));
    #3 = CARTESIAN_POINT('',(1.,1.,0.));
#4 = CARTESIAN_POINT('',(0.,1.,0.));
    #5 = DIRECTION('',(0.,0.,1.));
#6 = AXIS2_PLACEMENT_3D('',#1,#5,$);
#7 = PLANE('',#6);
    #11 = VERTEX_POINT('',#1);
#12 = VERTEX_POINT('',#2);
#13 = VERTEX_POINT('',#3);
#14 = VERTEX_POINT('',#4);
    #20 = EDGE_CURVE('',#11,#12,#7,.T.);
#21 = EDGE_CURVE('',#12,#13,#7,.T.);
    #22 = EDGE_CURVE('',#13,#14,#7,.T.);
#23 = EDGE_CURVE('',#14,#11,#7,.T.);
    #30 = ORIENTED_EDGE('',*,*,#20,.T.);
#31 = ORIENTED_EDGE('',*,*,#21,.T.);
    #32 = ORIENTED_EDGE('',*,*,#22,.T.);
#33 = ORIENTED_EDGE('',*,*,#23,.T.);
    #40 = EDGE_LOOP('',(#30,#31,#32,#33));
#41 = FACE_OUTER_BOUND('',#40,.T.);
    #50 = ADVANCED_FACE('',(#41),#7,.T.);
#60 = CLOSED_SHELL('',(#50));
    #70 = COLOUR_RGB('',1.,0.5,0.);
#71 = FILL_AREA_STYLE_COLOUR('',#70);
    #72 = FILL_AREA_STYLE('',(#71));
#73 = SURFACE_STYLE_FILL_AREA(#72);
    #74 = SURFACE_SIDE_STYLE('',(#73));
#75 = SURFACE_STYLE_USAGE(.BOTH.,#74);
    #76 = PRESENTATION_STYLE_ASSIGNMENT((#75));
#77 = STYLED_ITEM('color',(#76),#50);
    ENDSEC;
END-ISO-10303-21;
";

#[test]
fn step_face_colours_become_the_instance_material() {
    let d = dir("step-colour");
    let path = d.join("square.stp");
    std::fs::write(&path, COLOURED_SQUARE).unwrap();
    let scene = ConverterLoader::new().load(&path).unwrap();
    let coloured: Vec<_> = scene
        .instances
        .iter()
        .filter(|i| matches!(i.geometry, Geometry::Mesh(m) if scene.meshes[m].triangle_count() > 0))
        .collect();
    assert!(!coloured.is_empty());
    for i in coloured {
        let m = &scene.materials[i.material.expect("face material reaches the instance")];
        let c = m.base_color;
        assert!(
            (c[0] - 1.0).abs() < 1e-6 && (c[1] - 0.21404).abs() < 1e-4 && c[2].abs() < 1e-6 && c[3] == 1.0,
            "{c:?}"
        );
    }
}

/// The distinct linear base colours of a scene's face-bearing instances.
fn face_colours(scene: &Scene) -> Vec<[f32; 4]> {
    let mut out: Vec<[f32; 4]> = Vec::new();
    for i in &scene.instances {
        let Geometry::Mesh(m) = i.geometry else { continue };
        if scene.meshes[m].triangle_count() == 0 {
            continue;
        }
        if let Some(mi) = i.material {
            let c = scene.materials[mi].base_color;
            if !out.iter().any(|o| o.iter().zip(&c).all(|(a, b)| (a - b).abs() < 1e-3)) {
                out.push(c);
            }
        }
    }
    out
}

#[test]
fn f3d_cheese_stp_is_yellow() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data/cheese.stp");
    if !p.exists() {
        return;
    }
    let colours = face_colours(&ConverterLoader::new().load(&p).unwrap());
    assert!(colours.iter().any(|c| c[0] > 0.5 && c[1] > 0.4 && c[2] < 0.2), "{colours:?}");
}

/// The STEP and XBF files hold the same parts, so the drawn length of edges in each colour is the same.
#[test]
fn f3d_xcaf_colors_stp_edges_match_the_xbf() {
    let (Some(stp), Some(xbf)) = (f3d_data("xcaf-colors.stp"), f3d_data("xcaf-colors.xbf")) else { return };
    let lengths = |p: &Path| {
        let s = ConverterLoader::new().load(p).unwrap();
        let mut out = std::collections::BTreeMap::<[u8; 3], f64>::new();
        for inst in &s.instances {
            let Geometry::Mesh(m) = inst.geometry else { continue };
            let (m, w) = (&s.meshes[m], inst.matrix());
            let Some(c) = m.line_color else { continue };
            let at = |i: u32| w.transform_point3(glam::Vec3::from(m.positions[i as usize]).as_dvec3());
            let len: f64 = m.lines.as_chunks::<2>().0.iter().map(|l| at(l[0]).distance(at(l[1]))).sum();
            *out.entry(c.map(|v| (v * 255.0).round() as u8)).or_default() += len;
        }
        out
    };
    let (a, b) = (lengths(&stp), lengths(&xbf));
    assert_eq!(a.len(), 4, "black, red, green and blue edges: {a:?}");
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (k, v) in &a {
        assert!((v / b[k] - 1.0).abs() < 1e-3, "{k:?}: STEP {v}, XBF {}", b[k]);
    }
}

#[test]
fn f3d_xcaf_colors_stp_has_red_green_blue_white() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data/xcaf-colors.stp");
    if !p.exists() {
        return;
    }
    let scene = ConverterLoader::new().load(&p).unwrap();
    let colours = face_colours(&scene);
    let has = |f: &dyn Fn(&[f32; 4]) -> bool| colours.iter().any(f);
    assert!(has(&|c| c[0] > 0.7 && c[1] < 0.3 && c[2] < 0.3), "red: {colours:?}");
    assert!(has(&|c| c[1] > 0.7 && c[0] < 0.3 && c[2] < 0.3), "green: {colours:?}");
    assert!(has(&|c| c[2] > 0.7 && c[0] < 0.3 && c[1] < 0.3), "blue: {colours:?}");
    // Faces without a colour of their own are white, as F3D's CAD settings draw them.
    assert!(has(&|c| *c == [1.0; 4]), "white: {colours:?}");
    assert_eq!(colours.len(), 4, "{colours:?}");
}

#[test]
fn obj_with_two_usemtl_groups_gets_two_materials() {
    let d = dir("obj-two-mtl");
    std::fs::write(
        d.join("m.obj"),
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0\n\
         usemtl red\nf 1 2 3 4\nusemtl blue\nf 2 5 6 3\n",
    )
    .unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\nd 0.5\n").unwrap();
    let s = ConverterLoader::new().load(&d.join("m.obj")).unwrap();
    assert_eq!(s.materials.len(), 2);
    let faces: Vec<_> = s.instances.iter().filter(|i| matches!(i.geometry, Geometry::Mesh(_))).collect();
    assert_eq!(faces.len(), 2, "one instance per material: {:?}", s.instances);
    let mut used: Vec<usize> = faces.iter().filter_map(|i| i.material).collect();
    used.sort_unstable();
    assert_eq!(used, vec![0, 1]);
    for i in faces {
        let Geometry::Mesh(m) = i.geometry else { unreachable!() };
        let m = &s.meshes[m];
        assert_eq!(m.triangle_count(), 2, "a quad each");
        assert_eq!(m.positions.len(), 4, "vertices re-indexed to those the part uses");
        assert!(m.indices.iter().all(|&x| (x as usize) < m.positions.len()));
    }
    assert_eq!(s.materials[1].alpha_mode, AlphaMode::Blend, "alpha survives the split");
}

#[test]
fn face_without_a_material_falls_back_to_the_node_material() {
    use igc_geom::{AttributeData, Domain, attribute::names};
    let d = dir("face-fallback");
    let mut doc = Document::new(CoordinateFrame::UNITLESS_Z_UP);
    let red = doc.add_material(Material { base_color: [1.0, 0.0, 0.0, 1.0], ..Default::default() });
    doc.add_material(Material { base_color: [0.0, 0.0, 1.0, 1.0], ..Default::default() });
    let mut m = primitives::box_mesh::<f64>(Vec3::new(1.0, 1.0, 1.0)).with_name("box");
    let faces = m.num_faces();
    // Face 0 is blue, face 1 names a material that does not exist, the rest are -1.
    let per_face: Vec<i64> = (0..faces as i64)
        .map(|f| {
            if f == 0 {
                1
            } else if f == 1 {
                7
            } else {
                -1
            }
        })
        .collect();
    m.attributes.set(names::MATERIAL, Domain::Face, AttributeData::Int(per_face));
    let id = doc.add_mesh(m);
    let mut node = Node::new("box");
    node.geometry.push(GeometryRef::Mesh(id));
    node.material = Some(red);
    doc.scene.add(node, None).unwrap();
    let s = convert_document(doc, &d, &d.join("box.igx"));
    assert_eq!(s.instances.len(), 2, "{:?}", s.instances);
    let tris: usize = s
        .instances
        .iter()
        .map(|i| match i.geometry {
            Geometry::Mesh(m) => s.meshes[m].triangle_count(),
            _ => 0,
        })
        .sum();
    assert_eq!(tris, 12);
    let blue_inst = s.instances.iter().find(|i| i.material == Some(1)).expect("blue part");
    let Geometry::Mesh(bm) = blue_inst.geometry else { panic!() };
    assert_eq!(s.meshes[bm].triangle_count(), 1, "one face");
    let rest = s.instances.iter().find(|i| i.material == Some(0)).expect("node material for -1 / out of range");
    let Geometry::Mesh(rm) = rest.geometry else { panic!() };
    assert_eq!(s.meshes[rm].triangle_count(), 11);
}

#[test]
fn split_keeps_cell_and_point_scalars_aligned() {
    use igv_scene::{MeshData, ScalarArray, ScalarLocation};
    let md = MeshData {
        name: "m".into(),
        positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]],
        indices: vec![0, 1, 2, 3, 4, 5],
        scalars: vec![
            ScalarArray {
                name: "material".into(),
                location: ScalarLocation::Cell,
                components: 1,
                values: vec![0.0, 1.0],
                units: None,
            },
            ScalarArray {
                name: "p".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                units: None,
            },
        ],
        ..Default::default()
    };
    let parts = mesh::split_by_material(md, 2);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[1].1, Some(1));
    assert_eq!(parts[1].0.positions[0], [5.0, 0.0, 0.0]);
    assert_eq!(parts[1].0.scalars[1].values, vec![3.0, 4.0, 5.0]);
    assert_eq!(parts[1].0.scalars[0].values, vec![1.0]);
}

#[test]
fn iges_is_never_gated_on_native_cad() {
    assert!(native_cad_unavailable(Format::Iges).is_none());
    assert!(native_cad_unavailable(Format::StlBinary).is_none());
}

fn f3d_data(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data").join(name);
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("SKIPPED: reference data {name} not found at {}", p.display());
        None
    }
}

fn triangles(s: &Scene) -> usize {
    s.meshes.iter().map(|m| m.triangle_count()).sum()
}

#[test]
fn collada_duck_resolves_tga_texture() {
    let Some(p) = f3d_data("duck.dae") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 4212);
    assert_eq!(s.textures.len(), 1, "duckCM.tga resolved relative to the .dae");
    assert_eq!((s.textures[0].width, s.textures[0].height), (512, 512));
    assert!(s.materials[0].base_color_texture.is_some());
    assert!(s.meshes[0].uvs.is_some());
}

#[test]
fn fbx_duck_resolves_tga_texture() {
    let Some(p) = f3d_data("duck.fbx") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 4212);
    assert_eq!(s.textures.len(), 1);
}

#[test]
fn threeds_flamingo_meshes_and_materials() {
    let Some(p) = f3d_data("iflamigm.3ds") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(s.meshes.len(), 33);
    assert_eq!(s.materials.len(), 4);
    assert!(s.meshes.iter().all(|m| m.normals.is_some()), "smoothing groups give normals");
    // Raw diffuse (255,39,39) is display-referred: 39/255 decoded as sRGB is about 0.02, not 0.153.
    let red = s.materials.iter().find(|m| m.base_color[0] > 0.9 && m.base_color[1] < 0.1).expect("red material");
    assert!(red.base_color[1] < 0.05, "{:?}", red.base_color);
}

#[test]
fn obj_unlit_comes_from_converter_extra() {
    let d = dir("obj_unlit");
    std::fs::write(d.join("a.mtl"), "newmtl flat\nKd 0 0.6 0\nillum 0\nnewmtl lit\nKd 1 1 1\nillum 2\n").unwrap();
    std::fs::write(
        d.join("a.obj"),
        "mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nusemtl flat\nf 1 2 3\nusemtl lit\nf 2 4 3\n",
    )
    .unwrap();
    let s = ConverterLoader::new().load(&d.join("a.obj")).unwrap();
    let flat = s.materials.iter().find(|m| m.unlit).expect("an unlit material");
    assert!((flat.base_color[1] - 0.8).abs() < 0.02, "pre-encoded Kd: {:?}", flat.base_color);
    assert_eq!(s.materials.iter().filter(|m| m.unlit).count(), 1);
}

#[test]
fn flip_uv_v_mirrors_v() {
    let mut s = Scene::new("t");
    let m = igv_scene::MeshData { uvs: Some(vec![[0.25, 0.1]]), ..Default::default() };
    s.meshes.push(m.into());
    flip_uv_v(&mut s);
    assert_eq!(s.meshes[0].uvs.as_ref().unwrap()[0], [0.25, 0.9]);
}

#[test]
fn vtu_dragon_lzma_loads() {
    let Some(p) = f3d_data("dragon.vtu") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 26532);
}

#[test]
fn vtp_cow_has_5804_triangles() {
    let Some(p) = f3d_data("cow.vtp") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 5804);
}

#[test]
fn vtp_unicode_filename_loads() {
    let Some(p) = f3d_data("(ノಠ益ಠ )ノ.vtp") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(triangles(&s) > 0 || s.points.iter().any(|p| !p.positions.is_empty()));
}

#[test]
fn vtp_points_cloud_loads_as_points() {
    let Some(p) = f3d_data("pointsCloud.vtp") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(s.points.iter().map(|p| p.positions.len()).sum::<usize>() > 0, "vertices become points");
    assert_eq!(triangles(&s), 0);
}

#[test]
fn iges_cheese_loads_all_surfaces() {
    let Some(p) = f3d_data("cheese.igs") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(triangles(&s) > 0);
    assert!(!s.metadata.contains_key("brep_skipped_faces"), "{:?}", s.metadata.get("brep_skipped_faces"));
}

#[test]
fn usdz_binary_loads_with_triangles() {
    let Some(p) = f3d_data("RiggedSimple.usdz") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 188);
    assert_eq!(s.metadata.get("format").map(String::as_str), Some("usdc"));
    assert!(native_cad_unavailable(Format::UsdBinary).is_none());
}

#[test]
fn usdc_loads_in_stage_units() {
    let Some(p) = f3d_data("purpose.usdc") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 14300);
}

#[test]
fn usd_z_up_stage_reports_its_up_axis() {
    let Some(p) = f3d_data("suzanne.usd") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 968);
    assert_eq!(s.metadata.get("up").map(String::as_str), Some("+z"));
}

#[test]
fn animated_cube_usdz_has_material_and_package_texture() {
    let Some(p) = f3d_data("AnimatedCube.usdz") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert_eq!(triangles(&s), 12);
    assert_eq!(s.materials.len(), 1);
    let t = s.materials[0].base_color_texture.expect("base colour texture from the package");
    assert_eq!((s.textures[t].width, s.textures[t].height), (512, 512));
}

#[test]
fn occt_brep_loads_and_matches_stp() {
    let (Some(brep), Some(stp)) = (f3d_data("cheese.brep"), f3d_data("cheese.stp")) else { return };
    let b = ConverterLoader::new().load(&brep).unwrap();
    let s = ConverterLoader::new().load(&stp).unwrap();
    eprintln!("cheese.brep {} triangles, cheese.stp {}", triangles(&b), triangles(&s));
    assert_eq!(triangles(&b), triangles(&s), "cheese.brep and cheese.stp tessellate alike");
    assert!(native_cad_unavailable(Format::OcctBrep).is_none());
    assert!(native_cad_unavailable(Format::FreeCad).is_none());
}

#[test]
fn occt_brep_f3d_samples_load() {
    for n in ["f3d.brep", "f3d.bin.brep"] {
        let Some(p) = f3d_data(n) else { continue };
        let s = ConverterLoader::new().load(&p).unwrap_or_else(|e| panic!("{n}: {e:?}"));
        assert!(triangles(&s) > 0, "{n}");
    }
}

#[test]
fn usdz_texture_v_is_flipped_for_top_down_sampling() {
    let Some(p) = f3d_data("small.usdz") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    // Authored `st` has V in {-1, 0} (bottom-up); after the flip V is {2, 1}.
    let uvs = s.meshes[0].uvs.as_ref().unwrap();
    assert!(uvs.iter().all(|uv| uv[1] >= 1.0), "{uvs:?}");
}

#[test]
fn usd_materials_are_double_sided_like_f3d() {
    let Some(p) = f3d_data("small.usdz") else { return };
    let s = ConverterLoader::new().load(&p).unwrap();
    assert!(!s.materials.is_empty() && s.materials.iter().all(|m| m.double_sided));
}

#[test]
fn occt_options_accept_f3d_per_reader_names() {
    let map = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    };
    let p = LoadParams::from_map(&map(&[("XBF.angular_deflection", "1"), ("STEP.read_wire", "false")]));
    assert!((p.tess.angle_tolerance - 1.0).abs() < 1e-12);
    assert!(!p.read_wire);
    // `OCCT.*` still wins over a per-reader name.
    let p = LoadParams::from_map(&map(&[("OCCT.read_wire", "true"), ("IGES.read_wire", "false")]));
    assert!(p.read_wire);
}

/// F3D's OCCT `Colors` cell array: a triangle takes its own material (the converter's per-triangle `material` index),
/// else the instance's, else white; colours are sRGB bytes.
#[test]
fn occt_face_colors_follow_triangle_then_instance_materials() {
    let mut scene = Scene::new("occt");
    scene.materials.push(igv_scene::PbrMaterial { base_color: [1.0, 0.0, 0.0, 1.0], ..Default::default() });
    scene.materials.push(igv_scene::PbrMaterial { base_color: [0.2, 0.2, 0.2, 1.0], ..Default::default() });
    let tri = |n: u32| MeshData {
        name: "m".into(),
        positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: (0..n).flat_map(|_| [0, 1, 2]).collect(),
        ..Default::default()
    };
    let mut mixed = tri(2);
    mixed.scalars.push(ScalarArray {
        name: igc_geom::attribute::names::MATERIAL.into(),
        location: ScalarLocation::Cell,
        components: 1,
        values: vec![0.0, -1.0],
        units: None,
    });
    let a = scene.add_mesh(mixed, Some(1));
    let b = scene.add_mesh(tri(1), None);
    add_occt_face_colors(&mut scene);
    let colors = |mi: usize| scene.meshes[mi].scalars.iter().find(|s| s.name == "Colors").unwrap().values.clone();
    // Triangle 0 is red; triangle 1 has no material of its own and takes the instance's grey (sRGB 124).
    assert_eq!(colors(a), vec![255.0, 0.0, 0.0, 124.0, 124.0, 124.0]);
    assert_eq!(colors(b), vec![255.0, 255.0, 255.0]);
}
