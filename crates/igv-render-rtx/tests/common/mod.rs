#![allow(dead_code)]
//! Shared helpers for the RTX integration tests.

use igv_render_rtx::RtxRenderer;
use igv_scene::{Image, Light, LightKind, MeshData, PbrMaterial, RenderError, Scene};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

static GPU_LOCK: Mutex<()> = Mutex::new(());

pub fn out_dir() -> PathBuf {
    let p = std::env::var_os("IGV_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("igv-tmp"))
        .join("rtx-test-out");
    let _ = std::fs::create_dir_all(&p);
    p
}

/// Serialise GPU tests and create a renderer. `None` (after printing why) when no RTX GPU is available.
pub fn renderer() -> Option<(MutexGuard<'static, ()>, RtxRenderer)> {
    let guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    igv_render_rtx::clear_validation_errors();
    match RtxRenderer::new() {
        Ok(r) => {
            println!("RTX renderer on {} (validation: {})", r.device_name(), r.validation_enabled());
            Some((guard, r))
        }
        Err(RenderError::Unavailable(why)) => {
            println!("SKIPPED: RTX unavailable: {why}");
            None
        }
        Err(e) => panic!("unexpected error creating the RTX renderer: {e}"),
    }
}

/// Fail the test if the validation layer reported anything.
pub fn assert_no_validation_errors() {
    let errs = igv_render_rtx::validation_errors();
    assert!(errs.is_empty(), "Vulkan validation errors:\n{}", errs.join("\n---\n"));
}

pub fn save_png(name: &str, img: &Image) {
    let path = out_dir().join(name);
    image::save_buffer(&path, &img.rgba8, img.width, img.height, image::ColorType::Rgba8).expect("write png");
    println!("wrote {}", path.display());
}

fn srgb_to_linear(v: u8) -> f64 {
    let c = f64::from(v) / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// RMSE of the sRGB-encoded RGB channels, in 0..1 units.
pub fn rmse(a: &Image, b: &Image) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let mut s = 0.0;
    let mut n = 0.0;
    for (pa, pb) in a.rgba8.as_chunks::<4>().0.iter().zip(b.rgba8.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = (f64::from(pa[c]) - f64::from(pb[c])) / 255.0;
            s += d * d;
            n += 1.0;
        }
    }
    (s / n).sqrt()
}

pub fn max_abs_diff(a: &Image, b: &Image) -> u8 {
    a.rgba8.iter().zip(&b.rgba8).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
}

/// Mean linear luminance-ish value (average of R, G, B) over pixels within `radius` pixels of the centre.
pub fn mean_linear_disc(img: &Image, radius: f64) -> (f64, f64, f64) {
    let (cx, cy) = (f64::from(img.width) / 2.0, f64::from(img.height) / 2.0);
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    let mut n = 0.0;
    for y in 0..img.height {
        for x in 0..img.width {
            let (dx, dy) = (f64::from(x) + 0.5 - cx, f64::from(y) + 0.5 - cy);
            if dx * dx + dy * dy <= radius * radius {
                let p = &img.rgba8[((y * img.width + x) * 4) as usize..];
                let v = (srgb_to_linear(p[0]) + srgb_to_linear(p[1]) + srgb_to_linear(p[2])) / 3.0;
                sum += v;
                sum2 += v * v;
                n += 1.0;
            }
        }
    }
    let mean = sum / n;
    (mean, (sum2 / n - mean * mean).max(0.0).sqrt(), n)
}

pub fn mean_luma(img: &Image) -> f64 {
    let mut s = 0.0;
    for p in img.rgba8.as_chunks::<4>().0 {
        s += (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0 / 255.0;
    }
    s / (img.rgba8.len() / 4) as f64
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry

pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> MeshData {
    let mut m = MeshData { name: "sphere".into(), ..Default::default() };
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut uvs = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let th = v * std::f32::consts::PI;
        for s in 0..=segments {
            let u = s as f32 / segments as f32;
            let ph = u * 2.0 * std::f32::consts::PI;
            let n = [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()];
            pos.push([n[0] * radius, n[1] * radius, n[2] * radius]);
            nrm.push(n);
            uvs.push([u, v]);
        }
    }
    let stride = segments + 1;
    let mut idx = Vec::new();
    for r in 0..rings {
        for s in 0..segments {
            let a = r * stride + s;
            let b = a + stride;
            idx.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    m.positions = pos;
    m.normals = Some(nrm);
    m.uvs = Some(uvs);
    m.indices = idx;
    m
}

/// An axis-aligned box with flat normals (24 vertices), outward facing.
pub fn box_mesh(center: [f32; 3], half: [f32; 3]) -> MeshData {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut idx = Vec::new();
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    for (n, u, v) in faces {
        let base = pos.len() as u32;
        for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let mut p = [0.0f32; 3];
            for k in 0..3 {
                p[k] = center[k] + half[k] * (n[k] + su * u[k] + sv * v[k]);
            }
            pos.push(p);
            nrm.push(n);
        }
        // Counter-clockwise when seen from outside (u x v == n for the cyclic faces above).
        let cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let dot = cross[0] * n[0] + cross[1] * n[1] + cross[2] * n[2];
        if dot > 0.0 {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    MeshData { name: "box".into(), positions: pos, normals: Some(nrm), indices: idx, ..Default::default() }
}

/// A quad in the plane given by two edge vectors from a corner, facing `n`.
pub fn quad(corner: [f32; 3], e1: [f32; 3], e2: [f32; 3]) -> MeshData {
    let p = |a: f32, b: f32| {
        [corner[0] + e1[0] * a + e2[0] * b, corner[1] + e1[1] * a + e2[1] * b, corner[2] + e1[2] * a + e2[2] * b]
    };
    let n = {
        let c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        [c[0] / l, c[1] / l, c[2] / l]
    };
    MeshData {
        name: "quad".into(),
        positions: vec![p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
        normals: Some(vec![n; 4]),
        uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

pub fn mat(color: [f32; 3], roughness: f32, metallic: f32) -> PbrMaterial {
    PbrMaterial { base_color: [color[0], color[1], color[2], 1.0], roughness, metallic, ..Default::default() }
}

/// A Cornell-box-like room spanning [-1,1]^3 open towards +z (the camera looks down -z), with an emissive ceiling quad.
pub fn cornell_box() -> Scene {
    let mut s = Scene::new("cornell");
    let white = mat([0.73, 0.73, 0.73], 1.0, 0.0);
    let red = mat([0.65, 0.05, 0.05], 1.0, 0.0);
    let green = mat([0.12, 0.45, 0.15], 1.0, 0.0);
    let light = PbrMaterial { emissive: [18.0, 15.0, 10.0], base_color: [0.0, 0.0, 0.0, 1.0], ..Default::default() };
    s.materials = vec![white, red, green, light];
    // floor, ceiling, back wall, left (red), right (green)
    s.add_mesh(quad([-1.0, -1.0, 1.0], [2.0, 0.0, 0.0], [0.0, 0.0, -2.0]), Some(0)); // floor, normal +y
    s.add_mesh(quad([-1.0, 1.0, -1.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]), Some(0)); // ceiling, normal -y
    s.add_mesh(quad([-1.0, -1.0, -1.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]), Some(0)); // back, normal +z
    s.add_mesh(quad([-1.0, -1.0, -1.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]), Some(1)); // left, normal +x, red
    s.add_mesh(quad([1.0, -1.0, 1.0], [0.0, 2.0, 0.0], [0.0, 0.0, -2.0]), Some(2)); // right, normal -x, green
    s.add_mesh(box_mesh([-0.4, -0.55, -0.3], [0.35, 0.45, 0.35]), Some(0));
    s.add_mesh(box_mesh([0.45, -0.75, 0.25], [0.25, 0.25, 0.25]), Some(0));
    // emissive quad just below the ceiling, facing down
    s.add_mesh(quad([-0.3, 0.995, -0.3], [0.6, 0.0, 0.0], [0.0, 0.0, 0.6]).tap_flip(), Some(3));
    s
}

trait TapFlip {
    fn tap_flip(self) -> Self;
}

impl TapFlip for MeshData {
    fn tap_flip(mut self) -> Self {
        for t in self.indices.as_chunks_mut::<3>().0 {
            t.swap(1, 2);
        }
        if let Some(n) = &mut self.normals {
            for v in n {
                *v = [-v[0], -v[1], -v[2]];
            }
        }
        self
    }
}

pub fn cornell_camera() -> igv_scene::Camera {
    igv_scene::Camera {
        eye: [0.0, 0.0, 4.2],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        projection: igv_scene::Projection::Perspective { fov_y_deg: 40.0 },
    }
}

/// A heightfield with approximately `target_tris` triangles.
pub fn grid_mesh(target_tris: usize) -> MeshData {
    let n = ((target_tris / 2) as f64).sqrt().ceil() as usize;
    let mut pos = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            let x = i as f32 / n as f32 * 2.0 - 1.0;
            let z = j as f32 / n as f32 * 2.0 - 1.0;
            let y = 0.12 * (x * 9.0).sin() * (z * 7.0).cos() + 0.05 * (x * 31.0 + z * 17.0).sin();
            pos.push([x, y, z]);
        }
    }
    let mut idx = Vec::with_capacity(n * n * 6);
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let b = a + 1;
            let c = a + (n + 1) as u32;
            let d = c + 1;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    let mut m = MeshData { name: "grid".into(), positions: pos, indices: idx, ..Default::default() };
    m.compute_normals();
    m
}

pub fn point_light(pos: [f64; 3], intensity: f32) -> Light {
    Light {
        kind: LightKind::Point,
        color: [1.0, 1.0, 1.0],
        intensity,
        position: pos,
        direction: [0.0, -1.0, 0.0],
        cone: 0.0,
    }
}
