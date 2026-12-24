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
    // Splats blend in sRGB values, so the falloff is Gaussian in those.
    let v = f32::from(px(&out.image, pxx + dx, pyy)[0]) / f32::from(px(&out.image, pxx, pyy)[0]);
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

#[test]
fn splats_appear_in_reflections_refractions_and_cast_shadows() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut o = opts(128, 128);
    o.raytracing_samples = 64;
    o.max_bounces = 6;

    // 1. Mirror reflection: bright red splat above a smooth mirror floor; reflection appears on the floor below.
    let mirror_cam = Camera {
        eye: [0.0, 1.2, 4.5],
        target: [0.0, -0.2, 0.0],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    };
    let mut mirror_base = Scene::new("mirror");
    mirror_base.materials.push(mat([1.0, 1.0, 1.0], 0.02, 1.0));
    mirror_base.add_mesh(quad([-3.0, -0.6, 3.0], [6.0, 0.0, 0.0], [0.0, 0.0, -6.0]), Some(0));
    let mut mirror_with_splat = mirror_base.clone();
    mirror_with_splat.add_splats(one([0.0, 0.45, 0.0], 0.30, [2.0, 0.05, 0.05]));
    let m0 = r.render(&mirror_base, &mirror_cam, &o).expect("mirror base").image;
    let m1 = r.render(&mirror_with_splat, &mirror_cam, &o).expect("mirror + splat");
    save_png("splat_mirror.png", &m1.image);
    // Sample lower floor region (y = 82..112, x = 48..80) where the mirror reflects the hovering red splat.
    let red_excess = |img: &Image| -> f64 {
        let mut sum = 0.0;
        for y in 82..112 {
            for x in 48..80 {
                let p = px(img, x, y);
                sum += f64::from(p[0]) - f64::from(p[1]);
            }
        }
        sum / (30.0 * 32.0)
    };
    assert!(
        red_excess(&m1.image) > red_excess(&m0) + 25.0,
        "red splat reflection missing on mirror floor: {} vs {}",
        red_excess(&m1.image),
        red_excess(&m0)
    );
    assert!(m1.meta.approximations.iter().any(|a| a.contains("secondary rays")));

    // 2. Shadow casting: opaque splat between an overhead directional light and a white diffuse floor darkens the floor.
    let shadow_cam = Camera {
        eye: [0.0, 2.2, 4.0],
        target: [0.0, -0.5, 0.0],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 35.0 },
    };
    let mut shadow_base = Scene::new("shadow");
    shadow_base.materials.push(mat([0.9, 0.9, 0.9], 1.0, 0.0));
    shadow_base.add_mesh(quad([-3.0, -0.8, 3.0], [6.0, 0.0, 0.0], [0.0, 0.0, -6.0]), Some(0));
    shadow_base.lights.push(igv_scene::Light {
        kind: igv_scene::LightKind::Directional,
        color: [1.0; 3],
        intensity: 3.0,
        position: [0.0; 3],
        direction: [0.0, -1.0, 0.0],
        cone: 0.0,
    });
    let mut shadow_with_splat = shadow_base.clone();
    // Place the splat well above the camera's centre ray to the floor so direct EWA doesn't cover the shadow pixel.
    shadow_with_splat.add_splats(one([0.0, 1.2, 0.0], 0.45, [0.2, 0.2, 0.2]));
    let s0 = r.render(&shadow_base, &shadow_cam, &o).expect("shadow base").image;
    let s1 = r.render(&shadow_with_splat, &shadow_cam, &o).expect("shadow + splat").image;
    save_png("splat_shadow.png", &s1);
    let floor_luma = |img: &Image| -> f32 {
        let mut s = 0.0;
        for y in 74..92 {
            for x in 56..72 {
                s += lum(img, x, y);
            }
        }
        s / (18.0 * 16.0)
    };
    assert!(
        floor_luma(&s1) < floor_luma(&s0) * 0.75,
        "splat should cast a soft shadow on the floor: {} vs {}",
        floor_luma(&s1),
        floor_luma(&s0)
    );

    // 3. Refraction: bright green splat behind a clear glass sphere is visible refracted through the glass.
    let mut glass_base = Scene::new("glass_splat");
    glass_base.materials.push(igv_scene::PbrMaterial {
        base_color: [1.0; 4],
        transmission: 1.0,
        roughness: 0.0,
        ior: 1.5,
        ..Default::default()
    });
    glass_base.add_mesh(uv_sphere(0.9, 64, 32), Some(0));
    let mut glass_with_splat = glass_base.clone();
    glass_with_splat.add_splats(one([0.0, 0.0, -2.2], 0.55, [0.05, 2.0, 0.05]));
    let g0 = r.render(&glass_base, &cam(4.5), &o).expect("glass base").image;
    let g1 = r.render(&glass_with_splat, &cam(4.5), &o).expect("glass + splat").image;
    save_png("splat_refract.png", &g1);
    let green_center = |img: &Image| -> f64 {
        let mut sum = 0.0;
        for y in 52..76 {
            for x in 52..76 {
                let p = px(img, x, y);
                sum += f64::from(p[1]) - f64::from(p[0]);
            }
        }
        sum / (24.0 * 24.0)
    };
    assert!(
        green_center(&g1) > green_center(&g0) + 40.0,
        "green splat behind glass should refract through the sphere: {} vs {}",
        green_center(&g1),
        green_center(&g0)
    );
    assert_no_validation_errors();
}
