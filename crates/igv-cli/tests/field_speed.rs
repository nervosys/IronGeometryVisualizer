//! How long a radiance field takes to draw. A report, not a check:
//!
//! `IGV_FIELD_SCENE=<file> cargo test -p igv-cli --no-default-features --features window,rtx --release --test field_speed -- --ignored --nocapture`

use igv_scene::{Loader, RenderBackend, RenderOptions};
use std::time::Instant;

#[test]
#[ignore = "needs a snapshot in IGV_FIELD_SCENE"]
fn field_frame_times() {
    let path = std::env::var("IGV_FIELD_SCENE").expect("IGV_FIELD_SCENE names an .ingp file");
    let t = Instant::now();
    let scene = igv_load::ConverterLoader::default().load(path.as_ref()).unwrap();
    println!("load {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut r = igv_render_wgpu::WgpuRenderer::new_headless().unwrap();
    let options = RenderOptions { width: 1920, height: 1080, ..Default::default() };
    let bounds = scene.bounds();
    // `IGV_FIELD_VIEWS` picks from the snapshot's cameras.
    let views = std::env::var("IGV_FIELD_VIEWS").unwrap_or_else(|_| "0,1,40,90".into());
    for view in views.split(',').filter_map(|v| v.trim().parse::<usize>().ok()) {
        let Some(camera) = scene.cameras.get(view).map(|c| c.to_camera(&bounds)) else { continue };
        let times: Vec<f64> = (0..5)
            .map(|_| {
                let t = Instant::now();
                r.render(&scene, &camera, &options).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        let best = times.iter().copied().fold(f64::INFINITY, f64::min);
        // `IGV_FIELD_IMAGES` names a folder for the pictures.
        if let Ok(dir) = std::env::var("IGV_FIELD_IMAGES") {
            let image = r.render(&scene, &camera, &options).unwrap().image;
            igv_command::write_png(&std::path::Path::new(&dir).join(format!("{view}.png")), &image).unwrap();
        }
        println!("view {view}: first {:.0} ms, best {best:.1} ms", times[0]);
    }
}
