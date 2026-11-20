//! Report-only comparison against F3D (never gating; renderers legitimately differ).
//!
//! Run: `cargo test -p igv-regress --test vs_f3d -- --ignored --nocapture`
//! Writes `vs_f3d.md` and side-by-side PNGs (F3D | igv | diff heat-map) to the regress output directory.
//! `F3D_EXE` overrides `C:/Program Files/F3D/bin/f3d-console.exe`.

use igv_command::Session;
use igv_regress::golden::{load_png, save_png};
use igv_regress::{metric, models};
use igv_scene::{Image, RenderBackend, RenderOptions};
use serde_json::json;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

const RES: (u32, u32) = (320, 200);

fn side_by_side(imgs: &[&Image]) -> Image {
    let h = imgs.iter().map(|i| i.height).max().unwrap_or(0);
    let w: u32 = imgs.iter().map(|i| i.width).sum();
    let mut rgba8 = vec![0u8; (w * h * 4) as usize];
    let mut x0 = 0;
    for img in imgs {
        for y in 0..img.height {
            let src = (y * img.width * 4) as usize;
            let dst = ((y * w + x0) * 4) as usize;
            rgba8[dst..dst + (img.width * 4) as usize].copy_from_slice(&img.rgba8[src..src + (img.width * 4) as usize]);
        }
        x0 += img.width;
    }
    Image { width: w, height: h, rgba8 }
}

/// A UV sphere with stated normals and no material: isolates lighting from flat/smooth shading differences.
fn write_smooth_sphere(path: &std::path::Path) {
    let (nu, nv) = (96usize, 48usize);
    let mut s = String::new();
    for j in 0..=nv {
        let th = std::f64::consts::PI * j as f64 / nv as f64;
        for i in 0..=nu {
            let ph = 2.0 * std::f64::consts::PI * i as f64 / nu as f64;
            let (x, y, z) = (th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
            s += &format!(
                "v {x} {y} {z}
vn {x} {y} {z}
"
            );
        }
    }
    let idx = |i: usize, j: usize| j * (nu + 1) + i + 1;
    for j in 0..nv {
        for i in 0..nu {
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            s += &format!(
                "f {a}//{a} {d}//{d} {c}//{c}
f {a}//{a} {c}//{c} {b}//{b}
"
            );
        }
    }
    std::fs::write(path, s).unwrap();
}

#[test]
#[ignore = "report-only comparison against an installed F3D"]
fn compare_with_f3d() {
    let f3d = std::env::var("F3D_EXE").unwrap_or_else(|_| "C:/Program Files/F3D/bin/f3d-console.exe".into());
    if !std::path::Path::new(&f3d).exists() {
        println!("SKIP: F3D not found at {f3d} (set F3D_EXE)");
        return;
    }
    let _gpu = igv_regress::GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let renderer = match igv_render_wgpu::WgpuRenderer::new_headless() {
        Ok(r) => r,
        Err(e) => {
            println!("SKIP: no wgpu adapter ({e})");
            return;
        }
    };
    let m = models::generate().expect("models");
    let mut session = Session::new(Arc::new(igv_load::ConverterLoader::new()));
    session.add_backend("wgpu", Box::new(renderer) as Box<dyn RenderBackend>);
    let out = igv_regress::out_dir().join("vs_f3d");
    std::fs::create_dir_all(&out).unwrap();

    let mut models: Vec<(String, PathBuf)> = vec![
        ("sphere.stl".into(), m.sphere_stl.clone()),
        ("cube.obj".into(), m.cube_obj.clone()),
        ("cloud.ply".into(), m.cloud_ply.clone()),
    ];
    let smooth = m.cube_obj.with_file_name("sphere_smooth.obj");
    write_smooth_sphere(&smooth);
    models.insert(1, ("sphere_smooth.obj".into(), smooth));
    if let Some(dir) = igv_regress::f3d_data_dir() {
        for f in [
            "checkerboard_colorful.obj",
            "f3d.glb",
            "PinkEggFromLW.dxf",
            "cheese.stp",
            "cheese.igs",
            "cheese.brep",
            "f3d.brep",
            "f3d.bin.brep",
            "duck.dae",
            "animatedLights.dae",
            "iflamigm.3ds",
            "duck.fbx",
            "AnimatedCube.usdz",
            "RiggedSimple.usdz",
            "small.usdz",
            "suzanne.usd",
            "purpose.usdc",
            "Teapot.usd",
            "cow.vtk",
            "cow.vtp",
            "(ノಠ益ಠ )ノ.vtp",
            "cowlow.vtp",
            "bluntfin_t.vtu",
            "from_abq.vtu",
            "dragon.vtu",
            "pointsCloud.vtp",
        ] {
            models.push((f.into(), dir.join(f)));
        }
    }
    let version = Command::new(&f3d)
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").to_string());
    let mut md = format!(
        "# igv (wgpu) vs F3D\n\nF3D: `{}` ({})\n\nBoth rendered at {}x{}, up +Y, no filename/grid/axis/AA. F3D runs with `--no-config` plus the pixel-affecting options of its shipped `05_all.json` (`--camera-direction=-1,-0.5,-1`, `--tone-mapping`, `--hdri-ambient`); igv uses its defaults (Khronos tone mapping, default HDRI ambient, same camera direction). Report only: renderers differ by design.\nMetric: CIE76 delta-E (mean / p99). 0 = identical, ~2.3 = just noticeable, 100 = black vs white.\n\n| Model | mean dE | p99 dE | max dE | image |\n|---|---|---|---|---|\n",
        f3d,
        version.unwrap_or_default().trim(),
        RES.0,
        RES.1
    );
    for (name, path) in models {
        if !path.exists() {
            md += &format!("| {name} | missing | | | |\n");
            continue;
        }
        let stem = name.replace('.', "_");
        let f3d_png = out.join(format!("{stem}.f3d.png"));
        let _ = std::fs::remove_file(&f3d_png);
        // The shipped `10_occt.json` colours CAD files from their per-face colours; `--no-config` would
        // render them white.
        let cad = matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("stp" | "step" | "igs" | "iges" | "brep" | "fcstd")
        );
        let mut cmd = Command::new(&f3d);
        if cad {
            cmd.arg("--coloring-mode=direct").arg("--coloring-field=cells");
        }
        // The shipped `10_native.json` renders `*.ply` with direct (per-point RGB) colouring.
        if path.extension().and_then(|e| e.to_str()) == Some("ply") {
            cmd.arg("--coloring-mode=direct");
        }
        // The shipped `10_native.json` renders `*.3ds` Z-up from a different direction (as for `*.stl`).
        // The shipped `10_native.json` colours `*.vtp` and `*.vtu` by their active scalars (`scivis`).
        let scivis = matches!(path.extension().and_then(|e| e.to_str()), Some("vtp" | "vtu"));
        if scivis {
            cmd.arg("--coloring-mode=scivis");
        }
        let is_3ds = path.extension().and_then(|e| e.to_str()) == Some("3ds");
        let (up, dir) = if is_3ds { ("+Z", "-1,1,-0.5") } else { ("+Y", "-1,-0.5,-1") };
        // `*.dae` and `*.fbx` load through F3D's assimp plugin (`10_assimp.json`).
        if matches!(path.extension().and_then(|e| e.to_str()), Some("dae" | "fbx")) {
            cmd.arg("--load-plugins=assimp");
        }
        let status = cmd
            .arg(&path)
            .arg("--no-config")
            .arg("--verbose=quiet")
            .arg(format!("--output={}", f3d_png.display()))
            .arg(format!("--resolution={},{}", RES.0, RES.1))
            .arg(format!("--up={up}"))
            .arg("--filename=false")
            .arg("--grid=false")
            .arg("--axis=false")
            .arg("--anti-aliasing=none")
            // Mirror the shipped `05_all.json` defaults that affect pixels (the rest are overlays).
            .arg(format!("--camera-direction={dir}"))
            .arg("--tone-mapping=true")
            .arg("--hdri-ambient=true")
            .status();
        let Ok(f3d_img) = status.map_err(|e| e.to_string()).and_then(|_| load_png(&f3d_png)) else {
            md += &format!("| {name} | F3D failed | | | |\n");
            continue;
        };
        session.options = RenderOptions {
            width: RES.0,
            height: RES.1,
            deterministic: true,
            tone_mapping: igv_scene::ToneMapping::Khronos,
            ..Default::default()
        };
        session.scene = igv_scene::Scene::new("empty");
        session.files.clear();
        let opened = session.execute("open", json!({"path": path.to_string_lossy()}));
        if let Err(e) = opened {
            md += &format!("| {name} | igv failed to load: {} | | | |\n", e.message);
            continue;
        }
        session.options.anti_aliasing = igv_scene::AntiAliasing::None;
        // F3D's USD reader turns a Z-up stage upright itself; igv keeps the coordinates and uses the stage's up axis.
        let usd_z_up = matches!(path.extension().and_then(|e| e.to_str()), Some("usd" | "usda" | "usdc" | "usdz"))
            && session.scene.metadata.get("up").map(String::as_str) == Some("+z");
        if is_3ds || usd_z_up {
            session.options.up = igv_scene::UpAxis::PosZ;
            let _ = session.execute("reset_camera", json!({}));
        }
        if scivis {
            session.options.scalar_coloring = Some(String::new());
        }
        let Ok(frame) = session.render_frame(Some("wgpu")) else {
            md += &format!("| {name} | igv render failed | | | |\n");
            continue;
        };
        let igv_img = frame.image.clone();
        if (igv_img.width, igv_img.height) != (f3d_img.width, f3d_img.height) {
            md += &format!(
                "| {name} | size mismatch {}x{} vs {}x{} | | | |\n",
                igv_img.width, igv_img.height, f3d_img.width, f3d_img.height
            );
            continue;
        }
        let map = metric::delta_e_map(&igv_img, &f3d_img);
        let s = metric::score_map(&map);
        let heat = metric::heatmap(igv_img.width, igv_img.height, &map);
        let sbs = side_by_side(&[&f3d_img, &igv_img, &heat]);
        let sbs_name = format!("{stem}.sbs.png");
        save_png(&out.join(&sbs_name), &sbs).unwrap();
        println!("{name}: mean dE {:.2}, p99 {:.2}, max {:.1}", s.mean, s.p99, s.max);
        md += &format!(
            "| {name} | {:.2} | {:.2} | {:.1} | ![F3D / igv / diff](vs_f3d/{sbs_name}) |\n",
            s.mean, s.p99, s.max
        );
    }
    md += "\nColumns in each image: F3D | igv | delta-E heat-map (red = 10, yellow = 20+).\n";
    let report = igv_regress::out_dir().join("vs_f3d.md");
    std::fs::write(&report, md).unwrap();
    println!("wrote {}", report.display());
}
