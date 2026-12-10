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

fn sample_findings() -> Vec<pv::Finding> {
    vec![
        pv::Finding {
            id: "f_point".into(),
            title: "Peak stress".into(),
            value: 245.5,
            units: "MPa".into(),
            bound_kind: pv::BoundKind::UpperBound,
            status: FieldStatus::MeshDependent,
            location: Some(pv::FindingLocation::Point([10.5, 21.0, 31.5])),
            caveat: Some("MESH-DEPENDENT: refine fillet".into()),
        },
        pv::Finding {
            id: "f_node".into(),
            title: "Corner node".into(),
            value: 1.25,
            units: "mm".into(),
            bound_kind: pv::BoundKind::Exact,
            status: FieldStatus::Certified,
            location: Some(pv::FindingLocation::Node { node: 0 }),
            caveat: None,
        },
        pv::Finding {
            id: "f_witness".into(),
            title: "Min clearance".into(),
            value: 0.42,
            units: "mm".into(),
            bound_kind: pv::BoundKind::LowerBound,
            status: FieldStatus::Certified,
            location: Some(pv::FindingLocation::WitnessPair { a: [10.0, 20.0, 30.0], b: [11.0, 20.0, 30.0] }),
            caveat: None,
        },
        pv::Finding {
            id: "f_tag".into(),
            title: "Thin wall".into(),
            value: 0.8,
            units: "mm".into(),
            bound_kind: pv::BoundKind::Exact,
            status: FieldStatus::Predicted,
            location: Some(pv::FindingLocation::Tag("face:fillet_3".into())),
            caveat: None,
        },
        pv::Finding {
            id: "f_time".into(),
            title: "Peak temp time".into(),
            value: 412.0,
            units: "K".into(),
            bound_kind: pv::BoundKind::Exact,
            status: FieldStatus::Sampled,
            location: Some(pv::FindingLocation::Time(1.5)),
            caveat: None,
        },
    ]
}

#[test]
fn findings_place_markers_annotations_and_caveat_banners() {
    let pscene = everything();
    let (mut s, _, _) = to_igv_scene(&pscene);
    // `everything()` has a MeshDependent stress field and an unspec'd scalar field -> banners populated automatically.
    assert!(s.banners.iter().any(|b| b.starts_with("MESH-DEPENDENT")));
    assert!(s.banners.iter().any(|b| b.starts_with("NO PROVENANCE")));

    let meshes_before = s.meshes.len();
    add_findings_to_scene(&mut s, &sample_findings(), Some(&tri_mesh()));
    // Spatial findings (Point, Node, WitnessPair) create a line marker mesh + 3 annotations.
    assert_eq!(s.meshes.len(), meshes_before + 1);
    let markers = s.meshes.last().unwrap();
    assert_eq!(markers.name, "findings_markers");
    assert!(!markers.lines.is_empty());
    assert_eq!(s.annotations.len(), 3);
    assert_eq!(s.annotations[0].position, [10.5, 21.0, 31.5]);
    assert_eq!(s.annotations[1].position, [10.0, 20.0, 30.0]);
    assert_eq!(s.annotations[2].position, [10.5, 20.0, 30.0]);
    // Non-spatial findings (Tag, Time) and non-certified caveats appear in banners + metadata.
    assert!(s.banners.iter().any(|b| b.contains("MESH-DEPENDENT: refine fillet")));
    assert!(s.banners.iter().any(|b| b.contains("[tag:face:fillet_3]")));
    assert!(s.banners.iter().any(|b| b.contains("[t=1.500s]")));
    assert_eq!(s.metadata["finding.f_point.status"], "mesh_dependent");
    assert_eq!(s.metadata["finding.f_witness.units"], "mm");
}

#[test]
fn viz_tool_bridge_exposes_unified_schema_and_forwards_calls() {
    let specs = VizToolBridge::tool_specs();
    for expected in [
        "viz.load_scene",
        "viz.add_findings",
        "viz.snapshot",
        "viz.render",
        "viz.stats",
        "viz.set_camera",
        "viz.set_options",
        "viz.slice",
    ] {
        assert!(specs.iter().any(|s| s.name == expected), "missing tool spec {expected}");
    }
    let mut session = igv_command::Session::new(std::sync::Arc::new(igv_load::ConverterLoader::new()));
    session.add_backend("fake", Box::new(Fake { fail: false }));
    let mut bridge = VizToolBridge::new(session);

    let loaded = bridge
        .call(
            "viz.load_scene",
            serde_json::json!({
                "scene": everything(),
                "findings": sample_findings(),
            }),
        )
        .expect("viz.load_scene");
    assert_eq!(loaded["annotations"], 3);
    assert!(loaded["banners"].as_array().unwrap().len() >= 3);

    // Forwarding standard igv-command verbs under `viz.*`.
    let stats = bridge.call("viz.stats", serde_json::json!({})).expect("viz.stats");
    assert!(stats["meshes"].as_u64().unwrap() >= 8);
    bridge.call("viz.set_options", serde_json::json!({"options": {"edges": true}})).expect("viz.set_options");
    assert!(bridge.session().options.edges);

    let snap = bridge
        .call("viz.snapshot", serde_json::json!({"width": 32, "height": 24, "backend": "fake"}))
        .expect("viz.snapshot");
    assert_eq!(snap["width"], 32);
    assert_eq!(snap["height"], 24);
}

#[test]
fn interchange_vtu_and_gltf_preserve_physicality_provenance() {
    use igv_scene::Loader;

    let mesh = tri_mesh();
    let stress_spec = FieldSpec::new("stress", "MPa", "dgk:fea_solve", FieldStatus::MeshDependent);
    let stress_obj = Object::ScalarField {
        mesh: mesh.clone(),
        values: vec![10.0, 20.0, 30.0, 40.0],
        colormap: "plasma".into(),
        range: Some([0.0, 50.0]),
        spec: Some(stress_spec),
    };
    let cert_spec = FieldSpec::new("mass_density", "kg/m^3", "dgk:exact", FieldStatus::Certified);
    let cert_obj = Object::ScalarField {
        mesh: mesh.clone(),
        values: vec![7850.0, 7850.0],
        colormap: "viridis".into(),
        range: None,
        spec: Some(cert_spec),
    };

    let vtu_xml = pv::export_vtu(&mesh, &[&stress_obj, &cert_obj]).expect("export_vtu");
    let gltf_json = pv::export_gltf(&mesh, &stress_obj).expect("export_gltf");

    let dir = std::env::temp_dir().join(format!("igv-phys-interchange-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vtu_path = dir.join("result.vtu");
    let gltf_path = dir.join("result.gltf");
    std::fs::write(&vtu_path, vtu_xml).unwrap();
    std::fs::write(&gltf_path, gltf_json).unwrap();

    let loader = igv_load::ConverterLoader::new();

    // 1. VTU interchange: geometry, arrays, units, status, source, caveat banner.
    let vtu_scene = loader.load(&vtu_path).expect("load exported vtu");
    assert_eq!(vtu_scene.meshes.len(), 1);
    assert_eq!(vtu_scene.meshes[0].triangle_count(), 2);
    assert_eq!(vtu_scene.metadata["source"], "physicality-viz-core");
    assert_eq!(vtu_scene.metadata["field.stress.status"], "mesh_dependent");
    assert_eq!(vtu_scene.metadata["field.stress.units"], "MPa");
    assert_eq!(vtu_scene.metadata["field.stress.source"], "dgk:fea_solve");
    assert!(vtu_scene.metadata["field.stress.caveat"].starts_with("MESH-DEPENDENT"));
    assert_eq!(vtu_scene.metadata["field.mass_density.status"], "certified");
    assert_eq!(vtu_scene.metadata["field.mass_density.units"], "kg/m^3");
    assert_eq!(vtu_scene.banners.len(), 1, "only the non-certified stress field produces a caveat banner");
    let stress_arr = vtu_scene.meshes[0].scalars.iter().find(|a| a.name == "stress").expect("stress scalar array");
    assert_eq!(stress_arr.units.as_deref(), Some("MPa"));

    // 2. glTF interchange: geometry, vertex colours, extras.physicality provenance + caveat banner.
    let gltf_scene = loader.load(&gltf_path).expect("load exported gltf");
    assert_eq!(gltf_scene.meshes.len(), 1);
    assert_eq!(gltf_scene.meshes[0].triangle_count(), 2);
    assert_eq!(gltf_scene.metadata["source"], "physicality-viz-core");
    assert_eq!(gltf_scene.metadata["field.stress.status"], "mesh_dependent");
    assert_eq!(gltf_scene.metadata["field.stress.units"], "MPa");
    assert_eq!(gltf_scene.metadata["field.stress.source"], "dgk:fea_solve");
    assert!(gltf_scene.metadata["field.stress.caveat"].starts_with("MESH-DEPENDENT"));
    assert_eq!(gltf_scene.banners.len(), 1);
    assert!(gltf_scene.provenance.iter().any(|p| p.contains("physicality field 'stress'")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "wgpu")]
#[test]
fn shared_wgpu_device_renders_snapshot_view_and_hatches_uncertified_field() {
    use std::sync::Arc;

    // Acquire an external wgpu Device/Queue just as physicality-gui does.
    let mut found = None;
    for backends in igv_render_wgpu::backend_preference() {
        let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends, ..Default::default() });
        if let Some(a) = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })) {
            found = Some(a);
            break;
        }
    }
    let Some(adapter) = found else {
        eprintln!("SKIP shared_wgpu_device test: no wgpu adapter");
        return;
    };
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("physicality-gui-shared"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("request shared wgpu device");
    let device = Arc::new(device);
    let queue = Arc::new(queue);

    let mut renderer = PhysicalityRenderer::from_wgpu_device(device.clone(), queue.clone(), info);

    let quad = Mesh {
        topology: MeshTopology::Tri3,
        nodes: vec![v(-1.0, -1.0, 0.0), v(1.0, -1.0, 0.0), v(1.0, 1.0, 0.0), v(-1.0, 1.0, 0.0)],
        connectivity: vec![0, 1, 2, 0, 2, 3],
        regions: vec![0, 0],
    };
    let make_scene = |status: FieldStatus| {
        let mut sc = pv::SceneBuilder::new("field_status")
            .camera(pv::Camera {
                eye: [0.0, 0.0, 3.5],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y: 40.0f64.to_radians(),
                near: 0.01,
                far: 100.0,
            })
            .background(pv::Background::SolidColor(pv::Color::rgb(0.1, 0.1, 0.12)))
            .object(Object::ScalarField {
                mesh: quad.clone(),
                values: vec![0.0, 1.0, 2.0, 3.0],
                colormap: "plasma".into(),
                range: Some([0.0, 3.0]),
                spec: Some(FieldSpec::new("stress", "MPa", "dgk:solve", status)),
            })
            .build();
        sc.objects.retain(|o| !matches!(o, Object::Axes { .. }));
        sc
    };

    let cert_sc = make_scene(FieldStatus::Certified);
    let pred_sc = make_scene(FieldStatus::Predicted);

    let snap_cert = renderer.snapshot(&cert_sc, 160, 120).expect("certified snapshot");
    let finding = pv::Finding {
        id: "peak".into(),
        title: "Peak".into(),
        value: 3.0,
        units: "MPa".into(),
        bound_kind: pv::BoundKind::Exact,
        status: FieldStatus::Predicted,
        location: Some(pv::FindingLocation::Point([0.0, 0.0, 0.0])),
        caveat: None,
    };
    let snap_pred = renderer
        .snapshot_with_findings(&pred_sc, std::slice::from_ref(&finding), 160, 120)
        .expect("predicted snapshot");
    assert_eq!(snap_cert.pixels.len(), 160 * 120 * 4);
    assert_ne!(snap_cert.pixels, snap_pred.pixels, "predicted field must hatch/dim and stamp banner/finding");

    // Render directly into an externally owned TextureView on the shared device (zero-readback GUI embedding path).
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shared-gui-viewport"),
        size: wgpu::Extent3d { width: 128, height: 96, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let meta = renderer
        .render_to_wgpu_view(&pred_sc, &[finding], &view, wgpu::TextureFormat::Bgra8UnormSrgb, 128, 96)
        .expect("render_to_wgpu_view");
    assert!(meta.approximations.iter().any(|a| a.contains("hatched and dimmed")));
}
