//! Frame-time measurement: `cargo run --release -p igv-render-wgpu --example bench -- [triangles] [width] [height]`.
//! Renders a UV sphere with the default options, then with shadows + AO + edges, and prints milliseconds.

use igv_render_wgpu::WgpuRenderer;
use igv_scene::{Camera, MeshData, RenderBackend, RenderOptions, Scene};
use std::time::Instant;

fn uv_sphere(n_lat: u32, n_lon: u32) -> MeshData {
    let mut positions = Vec::with_capacity(((n_lat + 1) * (n_lon + 1)) as usize);
    let mut normals = Vec::with_capacity(positions.capacity());
    for i in 0..=n_lat {
        let theta = i as f32 / n_lat as f32 * std::f32::consts::PI;
        for j in 0..=n_lon {
            let phi = j as f32 / n_lon as f32 * std::f32::consts::TAU;
            let n = [theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin()];
            positions.push(n);
            normals.push(n);
        }
    }
    let mut indices = Vec::with_capacity((n_lat * n_lon * 6) as usize);
    for i in 0..n_lat {
        for j in 0..n_lon {
            let a = i * (n_lon + 1) + j;
            let b = a + n_lon + 1;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    MeshData { name: "sphere".into(), positions, normals: Some(normals), indices, ..Default::default() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tris: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
    let width: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1920);
    let height: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1080);
    let n_lat = ((tris as f64 / 4.0).sqrt() as u32).max(2);
    let n_lon = n_lat * 2;
    let t = Instant::now();
    let mut scene = Scene::new("bench");
    scene.add_mesh(uv_sphere(n_lat, n_lon), None);
    println!("built {} triangles in {:.0} ms", scene.meshes[0].triangle_count(), t.elapsed().as_secs_f64() * 1e3);

    let t = Instant::now();
    let mut r = match WgpuRenderer::new_headless() {
        Ok(r) => r,
        Err(e) => {
            println!("no GPU: {e}");
            return;
        }
    };
    println!("device creation {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let cam = Camera { eye: [0.0, 0.0, 4.0], target: [0.0; 3], ..Default::default() };
    let configs: [(&str, RenderOptions); 3] = [
        ("default (FXAA)", RenderOptions { width, height, ..Default::default() }),
        (
            "shadows + AO + edges + grid",
            RenderOptions {
                width,
                height,
                shadows: true,
                ambient_occlusion: true,
                edges: true,
                grid: true,
                ..Default::default()
            },
        ),
        (
            "SSAA 2x",
            RenderOptions { width, height, anti_aliasing: igv_scene::AntiAliasing::Ssaa, ..Default::default() },
        ),
    ];
    for (name, o) in configs {
        let t = Instant::now();
        let first = r.render(&scene, &cam, &o).expect("render");
        let first_ms = t.elapsed().as_secs_f64() * 1e3;
        let n = 20;
        let t = Instant::now();
        for _ in 0..n {
            r.render(&scene, &cam, &o).expect("render");
        }
        let avg = t.elapsed().as_secs_f64() * 1e3 / f64::from(n);
        println!(
            "{name:<30} first {first_ms:7.1} ms (includes upload/pipelines), steady {avg:6.2} ms/frame at {width}x{height} on {}",
            first.meta.adapter
        );
    }
}
