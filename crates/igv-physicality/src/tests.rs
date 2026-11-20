use super::*;
use igv_scene::{FrameMeta, Image, RenderBackend, RenderError, RenderOptions, RenderOutput};
use nalgebra::Vector3;
use physicality_cad::{Sdf2D, Sdf3D};
use physicality_core::{Mesh, MeshTopology};
use physicality_viz_core as pv;
use pv::{FieldMode, FieldSpec, FieldStatus, Object, Renderer};

struct Fake {
    fail: bool,
}

impl RenderBackend for Fake {
    fn name(&self) -> &str {
        "fake"
    }
    fn render(
        &mut self,
        _scene: &igv_scene::Scene,
        _c: &igv_scene::Camera,
        o: &RenderOptions,
    ) -> Result<RenderOutput, RenderError> {
        if self.fail {
            return Err(RenderError::NoAdapter("none".into()));
        }
        let mut image = Image::new(o.width, o.height);
        image.rgba8.iter_mut().for_each(|b| *b = 7);
        Ok(RenderOutput { image, meta: FrameMeta { backend: "fake".into(), samples: 1, ..Default::default() } })
    }
}

fn v(x: f64, y: f64, z: f64) -> Vector3<f64> {
    Vector3::new(x, y, z)
}

fn tri_mesh() -> Mesh {
    Mesh {
        topology: MeshTopology::Tri3,
        nodes: vec![v(10.0, 20.0, 30.0), v(11.0, 20.0, 30.0), v(10.0, 22.0, 31.0), v(11.0, 22.0, 33.0)],
        connectivity: vec![0, 1, 2, 1, 3, 2],
        regions: vec![0, 0],
    }
}

fn tet_mesh() -> Mesh {
    Mesh {
        topology: MeshTopology::Tet4,
        nodes: vec![v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0), v(1.0, 1.0, 1.0)],
        connectivity: vec![0, 1, 2, 3, 1, 2, 3, 4],
        regions: vec![0, 0],
    }
}

fn toolpath() -> pv::ToolpathView {
    let plan = serde_json::json!({"name":"p","steps":[{"program":{"Ir":[
        {"Rapid":{"to":[0.0,0.0,5.0]}},
        {"Feed":{"to":[10.0,0.0,0.0],"feed_mm_min":100.0}},
        {"Arc":{"to":[10.0,10.0,0.0],"center":[10.0,5.0],"cw":false,"feed_mm_min":100.0}},
        {"Marker":"x"}]}}]});
    pv::ToolpathView { plan_json: plan, t_max: 1.0, palette: "default".into() }
}

fn everything() -> pv::Scene {
    let spec = FieldSpec::new("stress", "Pa", "dgk:test", FieldStatus::MeshDependent);
    pv::SceneBuilder::new("all")
        .object(Object::Mesh { mesh: tri_mesh(), color: pv::Color::rgb(1.0, 0.0, 0.0) })
        .object(Object::Mesh { mesh: tet_mesh(), color: pv::Color { r: 0.0, g: 1.0, b: 0.0, a: 0.5 } })
        .object(Object::ScalarField {
            mesh: tri_mesh(),
            values: vec![1.0, 2.0, 3.0, 4.0],
            colormap: "magma".into(),
            range: Some([0.0, 5.0]),
            spec: Some(spec),
        })
        .object(Object::ScalarField {
            mesh: tri_mesh(),
            values: vec![1.0, 2.0],
            colormap: "viridis".into(),
            range: None,
            spec: None,
        })
        .object(Object::VectorField {
            mesh: tri_mesh(),
            vectors: vec![0.0; 12],
            mode: FieldMode::VectorGlyph,
            glyph_scale: 1.0,
            colormap: "viridis".into(),
        })
        .object(Object::Toolpath(toolpath()))
        .add_sdf2d(Sdf2D::circle(0.5, 0.5, 0.3), 32, 32, 1.0, 1.0)
        .add_sdf3d(Sdf3D::sphere(0.0, 0.0, 0.0, 1.0))
        .build()
}

#[test]
fn every_object_variant_converts() {
    let pscene = everything();
    let (s, _, o) = to_igv_scene(&pscene);
    assert!(o.axes, "Scene::empty includes Axes");
    // Objects: 0 axes, 1 tri, 2 tet, 3 and 4 scalar fields, 5 vector, 6 toolpath, 7 sdf2d, 8 sdf3d.
    assert_eq!(s.meshes.len(), 8);
    assert_eq!(s.instances.len(), 8);
    // Two tets sharing one face: 8 - 2 = 6 boundary faces.
    let tet = s.meshes.iter().find(|m| m.name == "mesh2").unwrap();
    assert_eq!(tet.triangle_count(), 6);
    assert!(s.meshes.iter().any(|m| m.name == "sdf3d8" && m.triangle_count() > 100));
    assert!(s.meshes.iter().any(|m| m.name == "toolpath6" && !m.lines.is_empty()));
    assert!(s.meshes.iter().any(|m| m.name == "sdf2d7" && !m.lines.is_empty()));
    assert!(s.provenance.iter().all(|p| p.starts_with("physicality: ") && p.ends_with(" not representable")));
    assert!(s.provenance.iter().any(|p| p.contains("ambient light")));
}

#[test]
fn sdf3d_sphere_is_round_and_outward() {
    let sc = pv::SceneBuilder::new("s").add_sdf3d(Sdf3D::sphere(1.0, 2.0, 3.0, 0.5)).build();
    let (s, _, _) = to_igv_scene(&sc);
    let m = s.meshes.last().unwrap();
    let n = m.normals.as_ref().unwrap();
    for (p, nrm) in m.positions.iter().zip(n) {
        let r = [
            m.origin[0] + f64::from(p[0]) - 1.0,
            m.origin[1] + f64::from(p[1]) - 2.0,
            m.origin[2] + f64::from(p[2]) - 3.0,
        ];
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        assert!((d - 0.5).abs() < 0.02, "radius {d}");
        assert!(r[0] * f64::from(nrm[0]) + r[1] * f64::from(nrm[1]) + r[2] * f64::from(nrm[2]) > 0.0, "inward normal");
    }
}

#[test]
fn camera_round_trips() {
    let sc = pv::Scene::empty("c");
    let (_, cam, o) = to_igv_scene(&sc);
    assert_eq!(cam.eye, sc.camera.eye);
    assert_eq!(cam.target, sc.camera.target);
    assert_eq!(cam.up, sc.camera.up);
    assert_eq!(o.up, igv_scene::UpAxis::PosZ);
    match cam.projection {
        igv_scene::Projection::Perspective { fov_y_deg } => {
            assert!((fov_y_deg.to_radians() - sc.camera.fov_y).abs() < 1e-12)
        }
        _ => panic!("expected perspective"),
    }
}

#[test]
fn mesh_bounds_preserved_and_round_trip() {
    let m = tri_mesh();
    let sc = pv::SceneBuilder::new("m")
        .object(Object::Mesh { mesh: m.clone(), color: pv::Color::rgb(1.0, 1.0, 1.0) })
        .build();
    let (s, _, _) = to_igv_scene(&sc);
    let b = s.meshes[0].bounds();
    assert_eq!(s.meshes[0].origin, [10.5, 21.0, 31.5]);
    for (i, (lo, hi)) in [(10.0, 11.0), (20.0, 22.0), (30.0, 33.0)].into_iter().enumerate() {
        assert!((b.min[i] - lo).abs() < 1e-6 && (b.max[i] - hi).abs() < 1e-6);
    }
    let Object::Mesh { mesh, color } = from_igv_mesh(&s.meshes[0], [0.1, 0.2, 0.3, 1.0]) else { panic!() };
    assert_eq!(mesh.connectivity, m.connectivity);
    assert_eq!(color.g, 0.2);
    for (a, b) in mesh.nodes.iter().zip(&m.nodes) {
        assert!((a - b).norm() < 1e-5);
    }
}

#[test]
fn field_units_and_status_carried() {
    let (s, _, o) = to_igv_scene(&everything());
    let sa = s.meshes.iter().flat_map(|m| &m.scalars).find(|a| a.name == "stress").expect("stress array");
    assert_eq!(sa.units.as_deref(), Some("Pa"));
    assert_eq!(sa.location, igv_scene::ScalarLocation::Point);
    assert_eq!(o.scalar_coloring.as_deref(), Some("stress"));
    assert_eq!(o.colormap, "magma");
    assert_eq!(o.scalar_range, Some([0.0, 5.0]));
    assert_eq!(s.metadata["field.stress.status"], "mesh_dependent");
    assert_eq!(s.metadata["field.stress.units"], "Pa");
    assert!(s.metadata["field.stress.caveat"].starts_with("MESH-DEPENDENT"));
    // Per-cell values on Tri3; a field without a spec is flagged.
    assert_eq!(s.metadata["field.scalar4.status"], "no_provenance");
    let cell = s.meshes.iter().flat_map(|m| &m.scalars).find(|a| a.name == "scalar4").unwrap();
    assert_eq!(cell.location, igv_scene::ScalarLocation::Cell);
    assert!(cell.units.is_none());
}

#[test]
fn snapshot_has_rgba_bytes() {
    let mut r = PhysicalityRenderer::new(Fake { fail: false });
    assert_eq!(r.backend_name(), "igv-fake");
    let snap = r.snapshot(&everything(), 64, 48).unwrap();
    assert_eq!(snap.pixels.len(), 64 * 48 * 4);
    assert_eq!((snap.width, snap.height), (64, 48));
    assert_eq!(snap.backend, "igv-fake");
    assert!(r.snapshot(&everything(), 0, 10).is_err());
}

#[test]
fn backend_errors_map() {
    let mut r = PhysicalityRenderer::new(Fake { fail: true });
    assert!(matches!(r.snapshot(&pv::Scene::empty("e"), 8, 8), Err(pv::RendererError::NoAdapter)));
}
