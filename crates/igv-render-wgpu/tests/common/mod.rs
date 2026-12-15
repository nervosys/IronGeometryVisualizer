//! Shared helpers: procedural scenes, a shared headless renderer, image statistics and PNG output.
#![allow(dead_code)]

use igv_render_wgpu::WgpuRenderer;
use igv_scene::{Camera, Image, MeshData, PbrMaterial, PointData, RenderBackend, RenderOptions, RenderOutput, Scene};
use std::sync::{Mutex, OnceLock};

/// Test output directory: `$IGV_TMP/wgpu-test-out`, else `<temp dir>/igv-tmp/wgpu-test-out`.
pub fn out_dir() -> String {
    let base = std::env::var_os("IGV_TMP")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("igv-tmp"));
    base.join("wgpu-test-out").to_string_lossy().into_owned()
}

static RENDERER: OnceLock<Mutex<Option<WgpuRenderer>>> = OnceLock::new();

/// Run `f` with the shared headless renderer, or print a skip message and pass when no GPU is available.
pub fn with_renderer<F: FnOnce(&mut WgpuRenderer)>(f: F) {
    let cell = RENDERER.get_or_init(|| match WgpuRenderer::new_headless() {
        Ok(r) => Mutex::new(Some(r)),
        Err(e) => {
            eprintln!("SKIP: no usable GPU adapter ({e})");
            Mutex::new(None)
        }
    });
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_mut() {
        Some(r) => f(r),
        None => eprintln!("SKIP: test not run (no GPU adapter)"),
    }
}

pub fn uv_sphere(radius: f32, n_lat: u32, n_lon: u32, origin: [f64; 3]) -> MeshData {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();
    for i in 0..=n_lat {
        let v = i as f32 / n_lat as f32;
        let theta = v * std::f32::consts::PI;
        for j in 0..=n_lon {
            let u = j as f32 / n_lon as f32;
            let phi = u * std::f32::consts::TAU;
            let n = [theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin()];
            positions.push([n[0] * radius, n[1] * radius, n[2] * radius]);
            normals.push(n);
            uvs.push([u, v]);
            tangents.push([-phi.sin(), 0.0, phi.cos(), 1.0]);
        }
    }
    let mut indices = Vec::new();
    for i in 0..n_lat {
        for j in 0..n_lon {
            let a = i * (n_lon + 1) + j;
            let b = a + n_lon + 1;
            for tri in [[a, a + 1, b], [a + 1, b + 1, b]] {
                // Make the winding counter-clockwise seen from outside.
                let p = |k: u32| glam::Vec3::from(positions[k as usize]);
                let n = (p(tri[1]) - p(tri[0])).cross(p(tri[2]) - p(tri[0]));
                let centre = (p(tri[0]) + p(tri[1]) + p(tri[2])) / 3.0;
                if n.length_squared() < 1e-20 {
                    continue; // degenerate at the poles
                }
                if n.dot(centre) >= 0.0 {
                    indices.extend_from_slice(&tri);
                } else {
                    indices.extend_from_slice(&[tri[0], tri[2], tri[1]]);
                }
            }
        }
    }
    MeshData {
        name: "sphere".into(),
        origin,
        positions,
        normals: Some(normals),
        uvs: Some(uvs),
        tangents: Some(tangents),
        indices,
        ..Default::default()
    }
}

/// Unit cube centred at the origin with flat normals.
pub fn cube(size: f32) -> MeshData {
    let h = size * 0.5;
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let mut m = MeshData { name: "cube".into(), ..Default::default() };
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    for (n, u, v) in faces {
        let base = m.positions.len() as u32;
        for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            m.positions.push([
                (n[0] + u[0] * su + v[0] * sv) * h,
                (n[1] + u[1] * su + v[1] * sv) * h,
                (n[2] + u[2] * su + v[2] * sv) * h,
            ]);
            normals.push(n);
            uvs.push([su * 0.5 + 0.5, sv * 0.5 + 0.5]);
        }
        let p = |k: u32| glam::Vec3::from(m.positions[(base + k) as usize]);
        let c = (p(1) - p(0)).cross(p(2) - p(0));
        let outward = c.dot(glam::Vec3::from(n)) > 0.0;
        if outward {
            m.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            m.indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    m.normals = Some(normals);
    m.uvs = Some(uvs);
    m
}

/// Horizontal (XZ) plane at height `y`, facing +Y.
pub fn plane(half: f32, y: f32) -> MeshData {
    MeshData {
        name: "plane".into(),
        positions: vec![[-half, y, -half], [half, y, -half], [half, y, half], [-half, y, half]],
        normals: Some(vec![[0.0, 1.0, 0.0]; 4]),
        uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        indices: vec![0, 3, 2, 0, 2, 1],
        ..Default::default()
    }
}

pub fn point_grid(n: u32, spacing: f32) -> PointData {
    let mut positions = Vec::new();
    let mut colors = Vec::new();
    for i in 0..n {
        for j in 0..n {
            positions.push([(i as f32 - n as f32 * 0.5) * spacing, (j as f32 - n as f32 * 0.5) * spacing, 0.0]);
            colors.push([i as f32 / n as f32, j as f32 / n as f32, 0.5, 1.0]);
        }
    }
    PointData { name: "grid".into(), positions, colors: Some(colors), ..Default::default() }
}

pub fn sphere_scene(radius: f32, origin: [f64; 3]) -> Scene {
    let mut s = Scene::new("sphere");
    s.add_mesh(uv_sphere(radius, 32, 64, origin), None);
    s
}

pub fn camera_at(target: [f64; 3], distance: f64) -> Camera {
    Camera { eye: [target[0], target[1], target[2] + distance], target, up: [0.0, 1.0, 0.0], ..Default::default() }
}

pub fn opts(w: u32, h: u32) -> RenderOptions {
    RenderOptions { width: w, height: h, background: [0.0, 0.0, 0.0, 1.0], ..Default::default() }
}

pub fn render(r: &mut WgpuRenderer, scene: &Scene, cam: &Camera, o: &RenderOptions) -> RenderOutput {
    r.render(scene, cam, o).expect("render failed")
}

/// Pixels that differ from the background colour (`bg` is the encoded RGB of the background).
pub fn coverage(img: &Image, bg: [u8; 3]) -> usize {
    img.rgba8.as_chunks::<4>().0.iter().filter(|p| p[0] != bg[0] || p[1] != bg[1] || p[2] != bg[2]).count()
}

pub fn diff_pixels(a: &Image, b: &Image) -> usize {
    assert_eq!((a.width, a.height), (b.width, b.height));
    a.rgba8.as_chunks::<4>().0.iter().zip(b.rgba8.as_chunks::<4>().0).filter(|(p, q)| p != q).count()
}

pub fn mean_luma(img: &Image) -> f32 {
    let n = (img.rgba8.len() / 4) as f32;
    img.rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| 0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2]))
        .sum::<f32>()
        / n
}

pub fn pixel(img: &Image, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [img.rgba8[i], img.rgba8[i + 1], img.rgba8[i + 2], img.rgba8[i + 3]]
}

pub fn save_png(name: &str, img: &Image) {
    let _ = std::fs::create_dir_all(out_dir());
    let path = format!("{}/{name}.png", out_dir());
    if let Err(e) = image::save_buffer(&path, &img.rgba8, img.width, img.height, image::ColorType::Rgba8) {
        eprintln!("could not write {path}: {e}");
    }
}

pub fn matte(color: [f32; 4]) -> PbrMaterial {
    PbrMaterial { base_color: color, metallic: 0.0, roughness: 0.6, ..Default::default() }
}
