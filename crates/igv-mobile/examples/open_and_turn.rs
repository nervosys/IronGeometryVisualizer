//! Opens a file, then turns the camera around it, and prints how long each step took as JSON. The counterpart of
//! `bench/open3d/open_and_turn.py`: `open_and_turn FILE [WIDTH HEIGHT FRAMES PNG POINT_SIZE]`.
//!
//! `frame_ms` ends with the pixels in main memory, `draw_ms` when the graphics card has drawn them (no copy).

use igv_command::Session;
use igv_load::ConverterLoader;
use igv_render_wgpu::WgpuRenderer;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let file = args.first().ok_or("give a file")?;
    let number = |i: usize, or: u32| args.get(i).map_or(Ok(or), |s| s.parse());
    let (width, height, frames) = (number(1, 1600)?, number(2, 1000)?, number(3, 120)?.max(1));
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

    let start = Instant::now();
    let mut session = Session::new(Arc::new(ConverterLoader::new()));
    session.add_backend_factory("wgpu", Box::new(|| WgpuRenderer::new_headless().map(|r| Box::new(r) as _)));
    (session.options.width, session.options.height) = (width, height);
    session.options.point_size = number(5, 5)? as f32; // 5 is what Open3D uses
    let t = Instant::now();
    session.open(file.as_ref(), false).map_err(|e| e.message)?;
    let load = ms(t);
    session.render_frame(Some("wgpu")).map_err(|e| e.message)?;
    let first = ms(start);

    let mut turn = Vec::new();
    for _ in 0..frames {
        let t = Instant::now();
        session.camera.orbit(360.0 / f64::from(frames), 0.0);
        session.render_frame(Some("wgpu")).map_err(|e| e.message)?;
        turn.push(ms(t));
    }
    turn.sort_by(f64::total_cmp);
    let draw = draw_only(&session, width, height, frames)?;
    if let (Some(path), Some(frame)) = (args.get(4), &session.last_frame) {
        igv_command::write_png(path.as_ref(), &frame.image).map_err(|e| e.message)?;
    }
    println!(
        r#"{{"load_ms":{load:.1},"first_ms":{first:.1},"frame_ms":{:.2},"draw_ms":{draw:.2}}}"#,
        turn[turn.len() / 2]
    );
    Ok(())
}

/// The median time to draw a frame into a texture and wait for the graphics card, as the app does for its screen.
fn draw_only(session: &Session, width: u32, height: u32, frames: u32) -> Result<f64, Box<dyn std::error::Error>> {
    let mut renderer = WgpuRenderer::new_headless()?;
    let device = renderer.device().clone();
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut camera = session.camera;
    let mut times = Vec::new();
    // The first frames upload the scene and compile pipelines.
    for i in 0..frames + 3 {
        let t = Instant::now();
        camera.orbit(360.0 / f64::from(frames), 0.0);
        renderer.render_to_view(&session.scene, &camera, &session.options, &view, format, width, height)?;
        device.poll(wgpu::Maintain::Wait);
        if i >= 3 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}
