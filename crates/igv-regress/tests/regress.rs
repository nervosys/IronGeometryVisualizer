//! Golden-image regression suites for the wgpu and rtx backends. Set `IGV_BLESS=1` to (re)write the goldens.

use igv_command::Session;
use igv_regress::golden::{self, Outcome, Threshold};
use igv_regress::models::{self, Models};
use igv_scene::{Camera, RenderBackend, RenderOptions, ScalarArray, ScalarLocation};
use serde_json::{Value, json};
use std::sync::Arc;

type Setup = Box<dyn Fn(&mut Session, &Models) -> Result<(), String>>;

struct Case {
    name: &'static str,
    size: (u32, u32),
    threshold: Threshold,
    setup: Setup,
}

fn ex(s: &mut Session, name: &str, params: Value) -> Result<(), String> {
    s.execute(name, params).map(|_| ()).map_err(|e| format!("{name}: {} ({})", e.message, e.code))
}

fn open(s: &mut Session, path: &std::path::Path, append: bool) -> Result<(), String> {
    ex(s, "open", json!({"path": path.to_string_lossy(), "append": append}))
}

fn new_session() -> Session {
    Session::new(Arc::new(igv_load::ConverterLoader::new()))
}

/// Tight: same GPU and driver should reproduce a frame almost exactly.
const RASTER: Threshold = Threshold::new(0.5, 4.0);
/// Looser for passes with more driver-dependent maths (AO, shadows, IBL).
const RASTER_FX: Threshold = Threshold::new(1.0, 8.0);
/// Path tracing: fixed seed and spp, but float atomics / driver differences perturb noise.
const RTX: Threshold = Threshold::new(3.0, 20.0);

fn wgpu_cases() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |name, threshold, setup: Setup| v.push(Case { name, size: (320, 200), threshold, setup });

    add("default_sphere", RASTER, Box::new(|s, m| open(s, &m.sphere_stl, false)));
    add(
        "edges_cube",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.cube_obj, false)?;
            ex(s, "set_options", json!({"options": {"edges": true}}))
        }),
    );
    add(
        "grid_axes",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            ex(s, "set_options", json!({"options": {"grid": true, "axes": true}}))
        }),
    );
    add(
        "orthographic_cube",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.cube_obj, false)?;
            ex(s, "set_camera", json!({"orthographic": true}))?;
            ex(s, "fit", json!({}))
        }),
    );
    add(
        "scalar_colormap",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            for mesh in &mut s.scene.meshes {
                let mesh = std::sync::Arc::make_mut(mesh);
                let values = mesh.positions.iter().map(|p| p[1]).collect();
                mesh.scalars.push(ScalarArray {
                    name: "height".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values,
                    units: None,
                });
            }
            s.scene.touch();
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "height", "colormap": "turbo", "scalar_bar": true, "anti_aliasing": "none"}}),
            )
        }),
    );
    add(
        "points_cloud",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.cloud_ply, false)?;
            ex(s, "set_options", json!({"options": {"point_size": 4.0}}))
        }),
    );
    add(
        "points_mode_sphere",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            ex(s, "set_options", json!({"options": {"points_mode": true, "point_size": 3.0}}))
        }),
    );
    add(
        "ssaa_sphere",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            ex(s, "set_options", json!({"options": {"anti_aliasing": "ssaa", "edges": true}}))
        }),
    );
    add(
        "shadows_ssao",
        RASTER_FX,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            open(s, &m.floor_obj, true)?;
            ex(s, "reset_camera", json!({}))?;
            ex(s, "set_options", json!({"options": {"shadows": true, "ambient_occlusion": true}}))
        }),
    );
    add(
        "hdri_skybox",
        RASTER_FX,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            let hdr = m.sky_hdr.to_string_lossy().into_owned();
            ex(s, "set_options", json!({"options": {"hdri_file": hdr, "hdri_skybox": true}}))
        }),
    );
    add(
        "translucent",
        RASTER_FX,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            open(s, &m.cube_obj, true)?;
            ex(s, "reset_camera", json!({}))?;
            ex(s, "set_options", json!({"options": {"opacity": 0.5}}))
        }),
    );

    add(
        "unlit_sphere",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            s.scene.materials.push(igv_scene::PbrMaterial {
                base_color: [0.9, 0.4, 0.1, 1.0],
                unlit: true,
                ..Default::default()
            });
            let mi = s.scene.materials.len() - 1;
            for inst in &mut s.scene.instances {
                inst.material = Some(mi);
            }
            s.scene.touch();
            Ok(())
        }),
    );
    add(
        "splats",
        RASTER_FX,
        Box::new(|s, _| {
            let n = 60;
            let mut sp = igv_scene::SplatData { name: "splats".into(), ..Default::default() };
            for i in 0..n {
                let t = i as f32 / n as f32;
                let a = t * std::f32::consts::TAU * 3.0;
                sp.positions.push([a.cos() * (0.3 + t), (t - 0.5) * 1.5, a.sin() * (0.3 + t)]);
                sp.scales.push([0.12, 0.08, 0.05]);
                sp.rotations.push([1.0, 0.0, 0.0, 0.0]);
                sp.opacities.push(0.8);
                sp.colors.push([t, 1.0 - t, 0.5]);
            }
            s.scene = igv_scene::Scene::new("splats");
            s.scene.add_splats(sp);
            ex(s, "reset_camera", json!({}))
        }),
    );

    // F3D test models, only when reference/ is present (it is gitignored, so CI skips them).
    for (name, file, th) in [
        ("f3d_checkerboard_colorful", "checkerboard_colorful.obj", RASTER),
        ("f3d_glb", "f3d.glb", RASTER),
        ("f3d_pink_egg_dxf", "PinkEggFromLW.dxf", RASTER),
        ("f3d_cheese_stp", "cheese.stp", RASTER),
    ] {
        add(
            name,
            th,
            Box::new(move |s, _| {
                let Some(dir) = igv_regress::f3d_data_dir() else { return Err("SKIP".into()) };
                let p = dir.join(file);
                if !p.exists() {
                    return Err("SKIP".into());
                }
                open(s, &p, false)
            }),
        );
    }
    v
}

fn rtx_opts() -> Value {
    json!({"raytracing": true, "raytracing_samples": 64, "deterministic": true, "seed": 7, "raytracing_denoise": false, "max_bounces": 6})
}

fn rtx_cases() -> Vec<Case> {
    let mut v: Vec<Case> = Vec::new();
    let mut add = |name, setup: Setup| v.push(Case { name, size: (160, 100), threshold: RTX, setup });
    let load = |s: &mut Session, m: &Models, scene: igv_scene::Scene, cam: Camera| -> Result<(), String> {
        s.scene = scene;
        s.camera = cam;
        let hdr = m.sky_hdr.to_string_lossy().into_owned();
        let mut o = rtx_opts();
        o["hdri_file"] = json!(hdr);
        o["hdri_skybox"] = json!(true);
        ex(s, "set_options", json!({"options": o}))
    };
    add("rtx_sphere", Box::new(move |s, m| load(s, m, models::sphere_on_floor(false), models::sphere_camera())));
    add("rtx_glass", Box::new(move |s, m| load(s, m, models::sphere_on_floor(true), models::sphere_camera())));
    add(
        "rtx_cornell",
        Box::new(|s, _| {
            s.scene = models::cornell_box();
            s.camera = models::cornell_camera();
            ex(s, "set_options", json!({"options": rtx_opts()}))
        }),
    );
    v
}

fn run_suite(set: &str, backend: &str, cases: Vec<Case>, session: &mut Session, models: &Models) {
    let mut failures = Vec::new();
    let (mut passed, mut skipped, mut blessed) = (0, 0, 0);
    for case in cases {
        session.options =
            RenderOptions { width: case.size.0, height: case.size.1, deterministic: true, ..Default::default() };
        session.scene = igv_scene::Scene::new("empty");
        session.files.clear();
        if let Err(e) = (case.setup)(session, models) {
            if e == "SKIP" {
                println!("SKIP {set}/{}: model not available", case.name);
                skipped += 1;
            } else {
                failures.push(format!("{}: setup failed: {e}", case.name));
            }
            continue;
        }
        session.options.deterministic = true;
        session.options.width = case.size.0;
        session.options.height = case.size.1;
        let frame = match session.render_frame(Some(backend)) {
            Ok(f) => f,
            Err(e) => {
                failures.push(format!("{}: render failed: {} ({})", case.name, e.message, e.code));
                continue;
            }
        };
        let adapter = frame.meta.adapter.clone();
        match golden::check(set, &adapter, case.name, &frame.image, case.threshold) {
            Ok(Outcome::Pass(sc)) => {
                println!(
                    "PASS {set}/{}: mean dE {:.3} (<= {}), p99 {:.3} (<= {})",
                    case.name, sc.mean, case.threshold.mean, sc.p99, case.threshold.p99
                );
                passed += 1;
            }
            Ok(Outcome::Blessed) => blessed += 1,
            Ok(Outcome::Advisory(m)) => println!("WARN {set}/{} (software adapter, advisory): {m}", case.name),
            Err(e) => failures.push(format!("{}: {e}", case.name)),
        }
    }
    println!("{set}: {passed} passed, {blessed} blessed, {skipped} skipped, {} failed", failures.len());
    assert!(failures.is_empty(), "{set} regressions:\n  {}", failures.join("\n  "));
}

#[test]
fn wgpu_golden_suite() {
    let _gpu = igv_regress::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let renderer = match igv_render_wgpu::WgpuRenderer::new_headless() {
        Ok(r) => r,
        Err(e) => {
            println!("SKIP: no usable wgpu adapter ({e})");
            return;
        }
    };
    let models = models::generate().expect("generate models");
    let mut session = new_session();
    session.add_backend("wgpu", Box::new(renderer) as Box<dyn RenderBackend>);
    run_suite("wgpu", "wgpu", wgpu_cases(), &mut session, &models);
}

#[test]
fn rtx_golden_suite() {
    let _gpu = igv_regress::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let renderer = match igv_render_rtx::RtxRenderer::new() {
        Ok(r) => r,
        Err(e) => {
            println!("SKIP: RTX renderer unavailable ({e})");
            return;
        }
    };
    let models = models::generate().expect("generate models");
    let mut session = new_session();
    session.add_backend("rtx", Box::new(renderer) as Box<dyn RenderBackend>);
    run_suite("rtx", "rtx", rtx_cases(), &mut session, &models);
}
