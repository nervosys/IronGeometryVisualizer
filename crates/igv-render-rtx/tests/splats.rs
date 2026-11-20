mod common;

use common::*;
use igv_scene::{Camera, Image, Projection, RenderBackend, RenderOptions, Scene, SplatData, ToneMapping};

fn opts(w: u32, h: u32) -> RenderOptions {
    RenderOptions {
        width: w,
        height: h,
        raytracing: true,
        raytracing_samples: 16,
        deterministic: true,
        seed: 3,
        tone_mapping: ToneMapping::None,
        background: [0.0, 0.0, 0.0, 1.0],
        ..Default::default()
    }
}

fn cam(d: f64) -> Camera {
    Camera {
        eye: [0.0, 0.0, d],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 30.0 },
    }
}

fn one(pos: [f32; 3], sigma: f32, color: [f32; 3]) -> SplatData {
    SplatData {
        name: "s".into(),
        positions: vec![pos],
        scales: vec![[sigma; 3]],
        rotations: vec![[1.0, 0.0, 0.0, 0.0]],
        opacities: vec![0.99],
        colors: vec![color],
        ..Default::default()
    }
}

fn lin(b: u8) -> f32 {
    let c = f32::from(b) / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn px(img: &Image, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * img.width + x) * 4) as usize;
    [img.rgba8[i], img.rgba8[i + 1], img.rgba8[i + 2], img.rgba8[i + 3]]
}

fn lum(img: &Image, x: u32, y: u32) -> f32 {
    let p = px(img, x, y);
    (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0
}

#[test]
fn splat_is_a_round_gaussian_at_the_projected_position() {
    let Some((_g, mut r)) = renderer() else { return };
    let (w, h, d) = (256u32, 256u32, 5.0);
    let sigma = 0.2f32;
    let mut scene = Scene::new("splat");
    scene.add_splats(one([0.5, -0.3, 0.0], sigma, [1.0, 1.0, 1.0]));
    let out = r.render(&scene, &cam(d), &opts(w, h)).expect("render");
    save_png("splat_isotropic.png", &out.image);
    let k = (f64::from(h) * 0.5 / (d * 15.0f64.to_radians().tan())) as f32;
    let (mut sw, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..h {
        for x in 0..w {
            let v = f64::from(lum(&out.image, x, y));
            sw += v;
            sx += v * (f64::from(x) + 0.5);
            sy += v * (f64::from(y) + 0.5);
        }
    }
    let (cx, cy) = (sx / sw, sy / sw);
    let (ex, ey) = (128.0 + f64::from(0.5 * k), 128.0 + f64::from(0.3 * k));
    assert!((cx - ex).abs() < 0.8 && (cy - ey).abs() < 0.8, "centroid ({cx}, {cy}), expected ({ex}, {ey})");
    let (pxx, pyy) = (ex.round() as u32, ey.round() as u32);
    let peak = lum(&out.image, pxx, pyy);
    assert!(peak > 0.9, "peak {peak}");
    let dx = (sigma * k).round() as u32;
    let want = (-0.5f32).exp();
    let v = lum(&out.image, pxx + dx, pyy) / peak;
    assert!((v - want).abs() < 0.05, "falloff at 1 sigma: {v} vs {want}");
    assert!(lum(&out.image, pxx + (3.4 * sigma * k) as u32, pyy) < 0.003);
    assert!(out.meta.approximations.iter().any(|a| a.contains("gaussian splats are composited")));
    assert_no_validation_errors();
}

#[test]
fn splats_are_depth_tested_against_path_traced_geometry() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut base = Scene::new("mesh");
    base.materials.push(mat([0.8, 0.8, 0.8], 0.6, 0.0));
    base.add_mesh(uv_sphere(1.0, 64, 32), Some(0));
    let c = cam(6.0);
    let o = opts(128, 128);
    let only_mesh = r.render(&base, &c, &o).expect("render").image;
    let mut with = |z: f32| {
        let mut sc = base.clone();
        sc.add_splats(one([0.0, 0.0, z], 0.3, [1.0, 0.0, 0.0]));
        r.render(&sc, &c, &o).expect("render").image
    };
    let behind = with(-2.0);
    assert_eq!(px(&behind, 64, 64), px(&only_mesh, 64, 64), "splat behind the sphere is hidden");
    let front = with(2.0);
    let (p, q) = (px(&front, 64, 64), px(&only_mesh, 64, 64));
    assert!(p[0] > q[0] + 40 && p[1] < q[1], "splat in front is visible: {p:?} vs {q:?}");
    save_png("splat_with_mesh.png", &front);
    assert_no_validation_errors();
}

#[test]
fn orthographic_splat_matches_the_projected_position() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut c = cam(5.0);
    c.projection = Projection::Orthographic { height: 4.0 };
    let mut scene = Scene::new("ortho");
    scene.add_splats(one([0.4, 0.0, 0.0], 0.25, [1.0; 3]));
    let out = r.render(&scene, &c, &opts(200, 200)).expect("render");
    let (mut sw, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..200 {
        for x in 0..200 {
            let v = f64::from(lum(&out.image, x, y));
            sw += v;
            sx += v * (f64::from(x) + 0.5);
            sy += v * (f64::from(y) + 0.5);
        }
    }
    let (cx, cy) = (sx / sw, sy / sw);
    assert!((cx - (100.0 + 0.4 * 50.0)).abs() < 0.8 && (cy - 100.0).abs() < 0.8, "({cx}, {cy})");
    assert_no_validation_errors();
}
