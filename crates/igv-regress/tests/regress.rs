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

    cfd_cases(&mut add);
    vtk_cases(&mut add);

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
    add(
        "display_depth",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            open(s, &m.cube_obj, true)?;
            ex(s, "reset_camera", json!({}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"display_depth": true, "scalar_coloring": "", "colormap": "viridis", "anti_aliasing": "none"}}),
            )
        }),
    );
    add(
        "blur_background",
        RASTER_FX,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            ex(
                s,
                "set_camera",
                json!({"eye": [0.0, -1.6, 4.2], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "fov_y_deg": 55.0}),
            )?;
            let hdr = m.sky_hdr.to_string_lossy().into_owned();
            ex(
                s,
                "set_options",
                json!({"options": {"hdri_file": hdr, "hdri_skybox": true, "hdri_rotation": 20.0, "blur_background": true, "blur_coc": 20.0}}),
            )
        }),
    );
    add(
        "blending_stochastic",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            open(s, &m.cube_obj, true)?;
            ex(s, "reset_camera", json!({}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"opacity": 0.5, "blending": "stochastic", "deterministic": true, "seed": 1, "anti_aliasing": "none"}}),
            )
        }),
    );
    add(
        "taa_stochastic",
        RASTER,
        Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            open(s, &m.cube_obj, true)?;
            ex(s, "reset_camera", json!({}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"opacity": 0.5, "blending": "stochastic", "deterministic": true, "seed": 1, "anti_aliasing": "taa"}}),
            )
        }),
    );
    // Larger, so the tick values along the receding edges have room.
    v.push(Case {
        name: "axes_grid_labels",
        size: (480, 300),
        threshold: RASTER,
        setup: Box::new(|s, m| {
            open(s, &m.sphere_stl, false)?;
            ex(
                s,
                "set_camera",
                json!({"eye": [5.0, 2.6, 6.6], "target": [0.0, -0.35, 0.0], "up": [0.0, 1.0, 0.0], "fov_y_deg": 30.0}),
            )?;
            ex(s, "set_options", json!({"options": {"axes_grid": true, "anti_aliasing": "none"}}))
        }),
    });
    v
}

// ---------------------------------------------------------------------------------------------------------------
// 4D / CFD cases on the procedural slab fixtures (models::write_cfd_series, models::write_cfd_field).

/// Open a CFD fixture, hide what the file itself shows (the slab's boundary surface, which would cover the flow from
/// above) and look straight down the z axis. Returns how many instances the file brought, to hide again after a
/// snapshot step (the loaded instances come first, the pipeline's results after them).
fn open_cfd(s: &mut Session, path: &std::path::Path) -> Result<usize, String> {
    open(s, path, false)?;
    let n = s.scene.instances.len();
    hide_loaded(s, n)?;
    ex(
        s,
        "set_camera",
        json!({"eye": [0.0, 0.0, 4.6], "target": [0.0, 0.0, 0.15], "up": [0.0, 1.0, 0.0], "orthographic": false, "fov_y_deg": 30.0}),
    )?;
    Ok(n)
}

fn hide_loaded(s: &mut Session, n: usize) -> Result<(), String> {
    ex(s, "set_visibility", json!({"instances": (0..n).collect::<Vec<_>>(), "visible": false}))
}

/// Mid-depth horizontal cut of the slab (between grid planes, so no triangle is degenerate).
fn mid_slice(s: &mut Session) -> Result<(), String> {
    ex(s, "slice", json!({"origin": [0.0, 0.0, 0.1], "normal": [0.0, 0.0, 1.0], "name": "mid"}))
}

/// Playback over the vortex series with a vorticity slice and a union colouring range scanned over every snapshot,
/// then shown at `time`: the frames at different times share one colour scale.
fn cfd_playback(s: &mut Session, m: &Models, time: f64) -> Result<(), String> {
    let n = open_cfd(s, &m.cfd_series)?;
    ex(s, "calculate", json!({"expression": "dot(curl(U), vec(0, 0, 1))", "result_name": "vorticity"}))?;
    mid_slice(s)?;
    ex(
        s,
        "set_options",
        json!({"options": {"scalar_coloring": "vorticity", "colormap": "viridis", "scalar_bar": true, "override_roughness": 1.0}}),
    )?;
    ex(s, "coloring_range", json!({"mode": "union", "scan": true}))?;
    let scanned = s.options.scalar_range;
    ex(s, "seek_time", json!({"time": time}))?;
    if scanned.is_none() || s.options.scalar_range != scanned {
        return Err(format!("union range {scanned:?} changed to {:?} on seeking", s.options.scalar_range));
    }
    hide_loaded(s, n)
}

/// Volume rendering of the vortex's speed, seen obliquely. `inverse` flips the opacity ramp; without it the colouring
/// range is the union over the snapshots (it includes the volume's own range) and the view steps to t = 2, so the
/// resampled grid must follow the snapshot.
fn cfd_volume(s: &mut Session, m: &Models, inverse: bool) -> Result<(), String> {
    let n = open_cfd(s, &m.cfd_series)?;
    ex(
        s,
        "set_camera",
        json!({"eye": [0.0, -2.6, 3.4], "target": [0.0, 0.0, 0.15], "up": [0.0, 0.0, 1.0], "orthographic": false, "fov_y_deg": 30.0}),
    )?;
    ex(
        s,
        "set_options",
        json!({"options": {"volume": true, "volume_inverse": inverse, "scalar_coloring": "U", "colormap": "viridis", "scalar_bar": true, "volume_resolution": 96}}),
    )?;
    if !inverse {
        ex(s, "coloring_range", json!({"mode": "union", "scan": true}))?;
        ex(s, "seek_time", json!({"time": 2.0}))?;
        hide_loaded(s, n)?;
    }
    Ok(())
}

fn cfd_cases(add: &mut impl FnMut(&'static str, Threshold, Setup)) {
    add("cfd_volume", RASTER, Box::new(|s, m| cfd_volume(s, m, false)));
    add("cfd_volume_inverse", RASTER, Box::new(|s, m| cfd_volume(s, m, true)));
    add(
        "cfd_pathlines",
        RASTER,
        Box::new(|s, m| {
            open_cfd(s, &m.cfd_series)?;
            ex(
                s,
                "pathlines",
                json!({"field": "U", "seeds": {"type": "line", "a": [-0.8, -0.8, 0.1], "b": [0.8, 0.8, 0.1], "count": 15}}),
            )?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "particle time", "colormap": "turbo", "line_width": 2.0}}),
            )
        }),
    );
    add(
        "cfd_field_lines",
        RASTER,
        Box::new(|s, m| {
            open_cfd(s, &m.cfd_field)?;
            ex(
                s,
                "field_lines",
                json!({"field": "B", "seeds": {"type": "line", "a": [-0.95, 0.0, 0.12], "b": [0.95, 0.0, 0.12], "count": 16}}),
            )?;
            ex(s, "set_options", json!({"options": {"scalar_coloring": "B", "colormap": "plasma", "line_width": 2.0}}))
        }),
    );
    add("cfd_playback_t0", RASTER, Box::new(|s, m| cfd_playback(s, m, 0.0)));
    add("cfd_playback_t2", RASTER, Box::new(|s, m| cfd_playback(s, m, 2.0)));
    add(
        "cfd_glyphs_slice",
        RASTER,
        Box::new(|s, m| {
            open_cfd(s, &m.cfd_series)?;
            mid_slice(s)?;
            ex(s, "glyphs", json!({"mesh": "mid", "field": "U", "count": 120, "seed": 3, "relative_scale": 2.0}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "p", "colormap": "coolwarm", "override_roughness": 1.0}}),
            )
        }),
    );
    add(
        "cfd_flow_dashes",
        RASTER,
        Box::new(|s, m| {
            open_cfd(s, &m.cfd_series)?;
            ex(
                s,
                "streamlines",
                json!({"field": "U", "max_length": 4.0, "seeds": {"type": "line", "a": [-0.95, -0.9, 0.1], "b": [-0.95, 0.9, 0.1], "count": 18}}),
            )?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "U", "colormap": "viridis", "line_width": 2.0, "flow_animation": true, "flow_spacing": 0.4, "flow_time": 0.6}}),
            )
        }),
    );
    add(
        "cfd_lic",
        RASTER,
        Box::new(|s, m| {
            open_cfd(s, &m.cfd_series)?;
            mid_slice(s)?;
            ex(s, "lic", json!({"mesh": "mid", "field": "U", "resolution": 256, "kernel_length": 20, "seed": 1}))?;
            ex(s, "set_options", json!({"options": {"scalar_coloring": "U", "colormap": "viridis"}}))
        }),
    );
}

// ---------------------------------------------------------------------------------------------------------------
// VTK volume filters (slice, clip, iso-surface, contours) on the procedural gyroid cube (models::write_gyroid_volume).

/// Open the gyroid cube, hide its boundary surface (the filters' results are added after it) and look at it
/// obliquely from the +x +y +z octant.
fn open_gyroid(s: &mut Session, m: &Models) -> Result<(), String> {
    open(s, &m.gyroid_vtk, false)?;
    if s.scene.volumes.is_empty() {
        return Err("the gyroid file brought no volume cells".into());
    }
    let n = s.scene.instances.len();
    hide_loaded(s, n)?;
    ex(
        s,
        "set_camera",
        json!({"eye": [3.9, 2.9, 5.0], "target": [0.0, -0.05, 0.0], "up": [0.0, 1.0, 0.0], "orthographic": false, "fov_y_deg": 30.0}),
    )
}

fn vtk_cases(add: &mut impl FnMut(&'static str, Threshold, Setup)) {
    add(
        "vtk_slice",
        RASTER,
        Box::new(|s, m| {
            open_gyroid(s, m)?;
            ex(s, "slice", json!({"origin": [0.0, 0.0237, 0.0], "normal": [0.35, 1.0, 0.5], "name": "oblique"}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "g", "colormap": "coolwarm", "scalar_bar": true, "override_roughness": 1.0}}),
            )
        }),
    );
    add(
        "vtk_clip",
        RASTER,
        Box::new(|s, m| {
            open_gyroid(s, m)?;
            ex(s, "clip", json!({"origin": [0.1, 0.0, 0.0], "normal": [1.0, 0.0, 0.6], "keep": "negative"}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "g", "colormap": "viridis", "scalar_bar": true, "override_roughness": 1.0}}),
            )
        }),
    );
    add(
        "vtk_iso_surface",
        RASTER,
        Box::new(|s, m| {
            open_gyroid(s, m)?;
            ex(s, "iso_surface", json!({"field": "g", "value": 0.05, "name": "gyroid"}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "r", "colormap": "plasma", "scalar_bar": true, "override_roughness": 1.0}}),
            )
        }),
    );
    add(
        "vtk_contours",
        RASTER,
        Box::new(|s, m| {
            open_gyroid(s, m)?;
            ex(s, "contour", json!({"field": "g", "values": [-0.9, 0.9], "name": "levels"}))?;
            ex(
                s,
                "set_options",
                json!({"options": {"scalar_coloring": "level", "colormap": "coolwarm", "scalar_bar": true, "override_roughness": 1.0}}),
            )
        }),
    );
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
        "rtx_rough_glass",
        Box::new(move |s, m| {
            let mut scene = models::sphere_on_floor(true);
            scene.materials[0].roughness = 0.30;
            scene.materials[0].attenuation_color = [0.15, 0.90, 0.25];
            scene.materials[0].attenuation_distance = 1.2;
            scene.materials[0].thickness = 1.6;
            scene.touch();
            load(s, m, scene, models::sphere_camera())
        }),
    );
    add(
        "rtx_cornell",
        Box::new(|s, _| {
            s.scene = models::cornell_box();
            s.camera = models::cornell_camera();
            ex(s, "set_options", json!({"options": rtx_opts()}))
        }),
    );
    add(
        "rtx_splat_mirror",
        Box::new(move |s, m| load(s, m, models::splats_on_mirror(), models::splats_mirror_camera())),
    );
    v
}

fn run_suite(set: &str, backend: &str, cases: Vec<Case>, session: &mut Session, models: &Models) {
    let mut failures = Vec::new();
    let (mut passed, mut skipped, mut blessed) = (0, 0, 0);
    // `IGV_REGRESS_ONLY=cfd_,splats` runs (and blesses) only the cases whose names start with one of the prefixes.
    let only: Vec<String> = std::env::var("IGV_REGRESS_ONLY")
        .map(|v| v.split(',').map(str::trim).filter(|p| !p.is_empty()).map(String::from).collect())
        .unwrap_or_default();
    for case in cases {
        if !only.is_empty() && !only.iter().any(|p| case.name.starts_with(p.as_str())) {
            continue;
        }
        // Session state a case may leave behind: the filter pipeline and a union colouring range.
        let _ = session.execute("clear_filters", json!({"rebuild": false}));
        let _ = session.execute("coloring_range", json!({"mode": "per_snapshot"}));
        session.options =
            RenderOptions { width: case.size.0, height: case.size.1, deterministic: true, ..Default::default() };
        session.scene = igv_scene::Scene::new("empty");
        session.files.clear();
        // The camera too: a projection or field of view set by one case (orthographic_cube, the CFD views) must not
        // carry into the next.
        session.camera = Camera::default();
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
