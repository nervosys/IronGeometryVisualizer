//! Frame time of a large Gaussian splat scene with a moving camera. A report, not a check:
//!
//! `IGV_SPLAT_SCENE=<file> cargo test -p igv-cli --no-default-features --features window,rtx --release --test splat_speed -- --ignored --nocapture`

use igv_scene::{Camera, Loader as _, RenderBackend as _, RenderOptions};
use std::time::Instant;

fn numbers<const N: usize>(var: &str) -> Option<[f64; N]> {
    let v: Vec<f64> = std::env::var(var).ok()?.split(',').filter_map(|t| t.trim().parse().ok()).collect();
    v.try_into().ok()
}

#[test]
#[ignore = "needs IGV_SPLAT_SCENE and a GPU"]
fn splat_frame_time() {
    let Ok(path) = std::env::var("IGV_SPLAT_SCENE") else { panic!("set IGV_SPLAT_SCENE to a splat file") };
    let t = Instant::now();
    let scene = igv_load::ConverterLoader::new().load(path.as_ref()).unwrap();
    println!(
        "load {:.0} ms, {} splats",
        t.elapsed().as_secs_f64() * 1e3,
        scene.splats.iter().map(|s| s.len()).sum::<usize>()
    );
    let mut r = igv_render_wgpu::WgpuRenderer::new_headless().unwrap();
    // `IGV_SPLAT_HEIGHT` sets the picture height (16:9).
    let height = numbers::<1>("IGV_SPLAT_HEIGHT").map_or(1080, |h| h[0] as u32);
    let width = height * 16 / 9;
    let options = RenderOptions { width, height, ..Default::default() };
    // `IGV_SPLAT_EYE` and `IGV_SPLAT_TO` place the camera (x,y,z); `IGV_SPLAT_UP` is its up vector.
    let eye = numbers::<3>("IGV_SPLAT_EYE").unwrap_or([0.0; 3]);
    let to = numbers::<3>("IGV_SPLAT_TO").unwrap_or([0.0, 0.0, 1.0]);
    let up = numbers::<3>("IGV_SPLAT_UP").unwrap_or([0.0, -1.0, 0.0]);
    let camera = |k: f64| Camera {
        eye: std::array::from_fn(|i| eye[i] + k * (to[i] - eye[i])),
        target: std::array::from_fn(|i| to[i] + k * (to[i] - eye[i])),
        up,
        projection: igv_scene::Projection::Perspective { fov_y_deg: 50.0 },
    };
    let t = Instant::now();
    let first = r.render(&scene, &camera(0.0), &options).unwrap();
    println!("first frame {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    if let Ok(out) = std::env::var("IGV_SPLAT_IMAGE") {
        igv_command::write_png(out.as_ref(), &first.image).unwrap();
    }
    // The depth sort on its own, over every splat in front of the camera.
    let (e, t) = (glam::DVec3::from(eye), glam::DVec3::from(to));
    let z = -(t - e).normalize();
    let zrow = [z.x as f32, z.y as f32, z.z as f32, -z.dot(e) as f32];
    if let Some((order, ms)) = r.__gpu_splat_order(&scene.splats[0], zrow, false, 40) {
        println!("sort alone {ms:.1} ms, {} splats in front of the camera", order.len());
    }
    let mut ms: Vec<f64> = (1..=60)
        .map(|i| {
            let t = Instant::now();
            r.render(&scene, &camera(f64::from(i) * 0.005), &options).unwrap();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    println!(
        "frame: median {:.1} ms, best {:.1}, worst {:.1} ({width}x{height}, image read back)",
        ms[30], ms[0], ms[59]
    );
}
