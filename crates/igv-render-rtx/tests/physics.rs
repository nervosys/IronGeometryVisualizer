//! Physical-correctness and robustness checks for the RTX path tracer.

mod common;

use common::*;
use igv_scene::{
    AlphaMode, Camera, Light, LightKind, MeshData, PbrMaterial, Projection, RenderBackend, RenderError, RenderOptions,
    Scene, Texture, ToneMapping, UpAxis,
};

fn opts(w: u32, h: u32, spp: u32) -> RenderOptions {
    RenderOptions {
        width: w,
        height: h,
        raytracing: true,
        raytracing_samples: spp,
        deterministic: true,
        seed: 7,
        ..Default::default()
    }
}

fn exact_opts(w: u32, h: u32, spp: u32) -> RenderOptions {
    let mut o = opts(w, h, spp);
    o.tone_mapping = ToneMapping::None;
    o.background = [0.0, 0.0, 0.0, 1.0];
    o
}

fn write_const_hdr(name: &str, value: f32) -> String {
    let path = out_dir().join(name);
    let img = image::Rgb32FImage::from_pixel(64, 32, image::Rgb([value, value, value]));
    image::DynamicImage::ImageRgb32F(img).save_with_format(&path, image::ImageFormat::Hdr).expect("write hdr");
    path.to_string_lossy().into_owned()
}

fn ortho_down(height: f64) -> Camera {
    Camera {
        eye: [0.0, 5.0, 0.0],
        target: [0.0; 3],
        up: [0.0, 0.0, -1.0],
        projection: Projection::Orthographic { height },
    }
}

fn big_floor() -> Scene {
    let mut s = Scene::new("floor");
    s.materials.push(mat([1.0, 1.0, 1.0], 1.0, 0.0));
    s.add_mesh(quad([-5.0, 0.0, 5.0], [10.0, 0.0, 0.0], [0.0, 0.0, -10.0]), Some(0));
    s
}

#[test]
fn punctual_light_units_and_directions() {
    let Some((_g, mut r)) = renderer() else { return };
    let cam = ortho_down(2.0);
    let target = 0.5; // linear radiance expected from a white Lambertian floor
    let pi = std::f32::consts::PI;
    let cases: Vec<(&str, Light)> = vec![
        // E = intensity (lux) for a directional light; radiance = albedo / pi * E.
        (
            "directional",
            Light {
                kind: LightKind::Directional,
                color: [1.0; 3],
                intensity: pi * 0.5,
                position: [0.0; 3],
                direction: [0.0, -1.0, 0.0],
                cone: 0.0,
            },
        ),
        // E = I / d^2 at d = 2.
        (
            "point",
            Light {
                kind: LightKind::Point,
                color: [1.0; 3],
                intensity: 4.0 * pi * 0.5,
                position: [0.0, 2.0, 0.0],
                direction: [0.0, -1.0, 0.0],
                cone: 0.0,
            },
        ),
        (
            "spot",
            Light {
                kind: LightKind::Spot,
                color: [1.0; 3],
                intensity: 4.0 * pi * 0.5,
                position: [0.0, 2.0, 0.0],
                direction: [0.0, -1.0, 0.0],
                cone: 0.6,
            },
        ),
    ];
    for (name, light) in cases {
        let mut s = big_floor();
        s.lights.push(light);
        let out = r.render(&s, &cam, &exact_opts(64, 64, 16)).expect("render");
        let (mean, _, _) = mean_linear_disc(&out.image, 4.0);
        println!("{name} light on a white floor: centre radiance {mean:.4} (expected about {target})");
        assert!((mean - target).abs() < 0.04, "{name}: {mean}");
        if name == "directional" {
            save_png("light_directional.png", &out.image);
        }
    }
    // A light shining the other way leaves the floor black.
    let mut s = big_floor();
    s.lights.push(Light {
        kind: LightKind::Directional,
        color: [1.0; 3],
        intensity: 3.0,
        position: [0.0; 3],
        direction: [0.0, 1.0, 0.0],
        cone: 0.0,
    });
    let out = r.render(&s, &cam, &exact_opts(32, 32, 4)).expect("render");
    assert!(mean_luma(&out.image) < 0.01);
    drop(r);
    assert_no_validation_errors();
}

/// Writes an HDRI with a bright sun and returns its path and the analytic Lambertian radiance of a white +Y floor.
fn hdri_with_sun(name: &str) -> (String, f64) {
    let path = out_dir().join(name);
    let (w, h) = (256u32, 128u32);
    let mut img = image::Rgb32FImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = (y as f32 + 0.5) / h as f32;
            let u = (x as f32 + 0.5) / w as f32;
            let sun = (-(((u - 0.3) * 20.0).powi(2) + ((v - 0.25) * 20.0).powi(2))).exp() * 80.0;
            let sky = if v < 0.5 {
                [0.3 + 0.4 * (1.0 - v * 2.0), 0.4 + 0.3 * (1.0 - v * 2.0), 0.8]
            } else {
                [0.2, 0.18, 0.15]
            };
            img.put_pixel(x, y, image::Rgb([(sky[0] + sun) * 0.25, (sky[1] + sun) * 0.25, (sky[2] + sun) * 0.25]));
        }
    }
    image::DynamicImage::ImageRgb32F(img).save_with_format(&path, image::ImageFormat::Hdr).unwrap();
    let loaded = image::open(&path).unwrap().into_rgb32f();
    let (w, h) = (loaded.width() as usize, loaded.height() as usize);
    let mut e = 0.0f64;
    for y in 0..h {
        let theta = std::f64::consts::PI * (y as f64 + 0.5) / h as f64;
        if theta >= std::f64::consts::FRAC_PI_2 {
            break;
        }
        let d_omega = (2.0 * std::f64::consts::PI / w as f64) * (std::f64::consts::PI / h as f64) * theta.sin();
        for x in 0..w {
            let p = loaded.get_pixel(x as u32, y as u32);
            let l = (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0;
            e += l * theta.cos() * d_omega;
        }
    }
    (path.to_string_lossy().into_owned(), e / std::f64::consts::PI)
}

#[test]
fn hdri_importance_sampling_matches_analytic_irradiance_and_up_axis() {
    let Some((_g, mut r)) = renderer() else { return };
    let (path, expected) = hdri_with_sun("hdri_sun_test.hdr");
    println!("analytic floor radiance under the HDRI: {expected:.4}");
    let s = big_floor();
    let mut o = exact_opts(64, 64, 512);
    o.hdri_file = Some(path);
    let out = r.render(&s, &ortho_down(2.0), &o).expect("render +y up");
    let (mean_y, _, _) = mean_linear_disc(&out.image, 4.0);
    println!("+Y up: rendered {mean_y:.4} vs analytic {expected:.4}");
    assert!((mean_y - expected).abs() / expected < 0.06, "+Y up: {mean_y} vs {expected}");
    // The same floor facing +Z with options.up = +Z must see the same environment.
    let mut sz = Scene::new("floor_z");
    sz.materials.push(mat([1.0; 3], 1.0, 0.0));
    sz.add_mesh(quad([-5.0, -5.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]), Some(0));
    let cam_z = Camera {
        eye: [0.0, 0.0, 5.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Orthographic { height: 2.0 },
    };
    let mut oz = o.clone();
    oz.up = UpAxis::PosZ;
    let outz = r.render(&sz, &cam_z, &oz).expect("render +z up");
    let (mean_z, _, _) = mean_linear_disc(&outz.image, 4.0);
    println!("+Z up: rendered {mean_z:.4}");
    assert!((mean_z - expected).abs() / expected < 0.06, "+Z up: {mean_z} vs {expected}");
    // With -Y up the floor sees the dark half of the map instead.
    let mut on = o.clone();
    on.up = UpAxis::NegY;
    let outn = r.render(&s, &ortho_down(2.0), &on).expect("render -y up");
    let (mean_n, _, _) = mean_linear_disc(&outn.image, 4.0);
    println!("-Y up: rendered {mean_n:.4}");
    assert!(mean_n < expected * 0.8);
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn glass_and_metal_furnace() {
    let Some((_g, mut r)) = renderer() else { return };
    let cam = Camera {
        eye: [0.0, 0.0, 4.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    };
    let mut o = opts(128, 128, 512);
    o.tone_mapping = ToneMapping::None;
    o.hdri_file = Some(write_const_hdr("furnace_0.5.hdr", 0.5));
    o.hdri_skybox = true;
    o.max_bounces = 8;
    let glass = PbrMaterial { base_color: [1.0; 4], transmission: 1.0, roughness: 0.0, ior: 1.5, ..Default::default() };
    let metal = mat([1.0, 1.0, 1.0], 0.5, 1.0);
    for (name, m, tol) in [("glass", glass, 0.015), ("white_metal_r0.5", metal, 0.05)] {
        let mut s = Scene::new("furnace2");
        s.materials.push(m);
        s.add_mesh(uv_sphere(1.0, 96, 48), Some(0));
        let out = r.render(&s, &cam, &o).expect("render");
        let (mean, std, _) = mean_linear_disc(&out.image, 36.0);
        println!("{name} furnace: mean {mean:.4} std {std:.4}");
        save_png(&format!("furnace_{name}.png"), &out.image);
        assert!((mean - 0.5).abs() < tol, "{name}: mean {mean}");
    }
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn texture_and_alpha_mask() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut s = Scene::new("textured");
    s.textures.push(Texture {
        name: "quad".into(),
        width: 2,
        height: 2,
        srgb: true,
        rgba8: vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 0],
    });
    s.materials.push(PbrMaterial {
        base_color_texture: Some(0),
        alpha_mode: AlphaMode::Mask,
        alpha_cutoff: 0.5,
        roughness: 1.0,
        ..Default::default()
    });
    s.add_mesh(quad([-1.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]), Some(0));
    let cam = Camera {
        eye: [0.0, 0.0, 4.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Orthographic { height: 2.4 },
    };
    let mut o = opts(96, 96, 32);
    o.background = [0.0, 0.0, 0.5, 1.0];
    let out = r.render(&s, &cam, &o).expect("render");
    save_png("texture_alpha_mask.png", &out.image);
    let px = |fx: f64, fy: f64| {
        let (x, y) = ((fx * 96.0) as u32, (fy * 96.0) as u32);
        let i = ((y * 96 + x) * 4) as usize;
        [out.image.rgba8[i], out.image.rgba8[i + 1], out.image.rgba8[i + 2]]
    };
    let (lo, hi) = (0.5 - 0.5 / 2.4, 0.5 + 0.5 / 2.4);
    let bl = px(lo, hi); // v = 0, u < 0.5: texel (0, 0), red
    let br = px(hi, hi); // green
    let tl = px(lo, lo); // blue
    let tr = px(hi, lo); // alpha 0 texel: the background shows through
    println!("quadrants bl {bl:?} br {br:?} tl {tl:?} tr {tr:?}");
    assert!(bl[0] > bl[1].saturating_add(40) && bl[0] > bl[2].saturating_add(40), "bottom-left should be red {bl:?}");
    assert!(
        br[1] > br[0].saturating_add(40) && br[1] > br[2].saturating_add(40),
        "bottom-right should be green {br:?}"
    );
    assert!(tl[2] > tl[0].saturating_add(40) && tl[2] > tl[1].saturating_add(40), "top-left should be blue {tl:?}");
    assert!(tr[0] < 40 && tr[1] < 40 && tr[2] > 100, "alpha-masked texel should show the blue background {tr:?}");
    drop(r);
    assert_no_validation_errors();
}

struct IdentityDenoiser;

impl igv_render_rtx::ExternalDenoiser for IdentityDenoiser {
    fn name(&self) -> &str {
        "identity test denoiser"
    }
    fn denoise(&mut self, w: u32, h: u32, color: &[f32], albedo: &[f32], normal: &[f32]) -> Result<Vec<f32>, String> {
        assert_eq!(color.len(), (w * h * 3) as usize);
        assert_eq!(albedo.len(), color.len());
        assert_eq!(normal.len(), color.len());
        assert!(albedo.iter().all(|v| (0.0..=1.0001).contains(v)));
        Ok(color.to_vec())
    }
}

#[test]
fn external_denoiser_seam() {
    let Some((_g, mut r)) = renderer() else { return };
    let scene = cornell_box();
    let cam = cornell_camera();
    let mut o = opts(64, 64, 8);
    let plain = r.render(&scene, &cam, &o).expect("plain");
    r.set_external_denoiser(Some(Box::new(IdentityDenoiser)));
    o.raytracing_denoise = true;
    let ext = r.render(&scene, &cam, &o).expect("external");
    assert!(ext.meta.denoised);
    assert!(ext.meta.approximations.iter().any(|a| a.contains("identity test denoiser")));
    assert!(!ext.meta.approximations.iter().any(|a| a.contains("à-trous")));
    assert!(rmse(&plain.image, &ext.image) < 0.003);
    r.set_external_denoiser(None);
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let Some((_g, mut r)) = renderer() else { return };
    let scene = cornell_box();
    let cam = cornell_camera();
    let mut o = opts(0, 64, 4);
    assert!(matches!(r.render(&scene, &cam, &o), Err(RenderError::Unsupported(_))));
    o.width = 64;
    let mut bad_cam = cam;
    bad_cam.eye = bad_cam.target;
    assert!(matches!(r.render(&scene, &bad_cam, &o), Err(RenderError::Unsupported(_))));
    o.hdri_file = Some(out_dir().join("definitely-missing.hdr").to_string_lossy().into_owned());
    assert!(matches!(r.render(&scene, &cam, &o), Err(RenderError::Unsupported(_))));
    o.hdri_file = None;
    // Out-of-range indices, an empty mesh and a non-finite transform: repaired or skipped, and reported.
    let mut s = Scene::new("bad");
    let mut m = quad([-1.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]);
    m.indices.extend_from_slice(&[0, 1, 99]);
    s.add_mesh(m, None);
    s.add_mesh(MeshData::default(), None);
    s.instances[0].transform[0] = f64::NAN;
    let out = r.render(&s, &cam, &o).expect("must not fail");
    println!("approximations: {:?}", out.meta.approximations);
    assert!(out.meta.approximations.iter().any(|a| a.contains("non-finite")));
    s.instances[0].transform[0] = 1.0;
    s.touch();
    let out = r.render(&s, &cam, &o).expect("must not fail");
    assert!(out.meta.approximations.iter().any(|a| a.contains("out-of-range")));
    // Empty scene: just the background.
    let empty = Scene::new("empty");
    let out = r.render(&empty, &cam, &o).expect("empty scene");
    assert_eq!(out.image.rgba8.len(), 64 * 64 * 4);
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn light_intensity_scales_default_lighting() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut s = Scene::new("sphere");
    s.materials.push(mat([0.8, 0.8, 0.8], 0.6, 0.0));
    s.add_mesh(uv_sphere(1.0, 48, 24), Some(0));
    let cam = Camera { eye: [0.0, 0.0, 5.0], ..Default::default() };
    let mut o = exact_opts(96, 96, 32);
    let base = r.render(&s, &cam, &o).expect("render").image;
    o.light_intensity = 1.0;
    let same = r.render(&s, &cam, &o).expect("render").image;
    assert_eq!(base.hash(), same.hash(), "1.0 is the default");
    o.light_intensity = 2.0;
    let bright = r.render(&s, &cam, &o).expect("render").image;
    // Luma is sRGB encoded, so doubling linear light gives about 1.25x.
    let (a, b) = (mean_luma(&base), mean_luma(&bright));
    println!("rtx mean luma 1.0 -> {a:.4}, 2.0 -> {b:.4}");
    assert!(b > a * 1.15, "{a} vs {b}");
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn rough_transmission_and_volume_absorption() {
    let Some((_g, mut r)) = renderer() else { return };
    let cam = Camera {
        eye: [0.0, 0.0, 4.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    };

    // 1. White furnace for rough dielectric glass (roughness 0.35): energy-conserving (~0.5).
    let mut o_furn = opts(96, 96, 256);
    o_furn.tone_mapping = ToneMapping::None;
    o_furn.hdri_file = Some(write_const_hdr("furnace_rough_0.5.hdr", 0.5));
    o_furn.hdri_skybox = true;
    o_furn.max_bounces = 8;
    let mut s_rough = Scene::new("rough_furnace");
    s_rough.materials.push(PbrMaterial {
        base_color: [1.0; 4],
        transmission: 1.0,
        roughness: 0.35,
        ior: 1.5,
        ..Default::default()
    });
    s_rough.add_mesh(uv_sphere(1.0, 64, 32), Some(0));
    let out_furn = r.render(&s_rough, &cam, &o_furn).expect("rough glass furnace");
    let (mean_f, _, _) = mean_linear_disc(&out_furn.image, 26.0);
    println!("rough glass (r=0.35) furnace: mean {mean_f:.4}");
    assert!((mean_f - 0.5).abs() < 0.03, "rough glass furnace energy conservation: {mean_f}");
    assert!(out_furn.meta.approximations.iter().any(|a| a.contains("Beer-Lambert")));

    // 2. Rough glass blurs a high-contrast background differently from smooth glass.
    let mut o_bg = opts(96, 96, 64);
    o_bg.tone_mapping = ToneMapping::None;
    o_bg.background = [0.0, 0.0, 0.0, 1.0];
    let mk_backdrop = |roughness: f32, atten_color: [f32; 3], atten_dist: f32| {
        let mut s = Scene::new("backdrop");
        s.materials.push(PbrMaterial {
            base_color: [1.0; 4],
            transmission: 1.0,
            roughness,
            ior: 1.5,
            attenuation_color: atten_color,
            attenuation_distance: atten_dist,
            thickness: 2.0,
            ..Default::default()
        });
        // Bright white emissive half-wall behind the glass sphere.
        s.materials.push(PbrMaterial {
            emissive: [2.0, 2.0, 2.0],
            base_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        });
        s.add_mesh(uv_sphere(0.9, 64, 32), Some(0));
        s.add_mesh(quad([0.0, -3.0, -2.5], [4.0, 0.0, 0.0], [0.0, 6.0, 0.0]), Some(1));
        s
    };
    let smooth = r.render(&mk_backdrop(0.0, [1.0; 3], f32::INFINITY), &cam, &o_bg).expect("smooth");
    let frosted = r.render(&mk_backdrop(0.45, [1.0; 3], f32::INFINITY), &cam, &o_bg).expect("frosted");
    let diffs = smooth
        .image
        .rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .zip(frosted.image.rgba8.as_chunks::<4>().0)
        .filter(|(a, b)| (i32::from(a[0]) - i32::from(b[0])).abs() > 12)
        .count();
    assert!(diffs > 200, "rough transmission should visually blur compared to smooth glass ({diffs} px)");

    // 3. Beer-Lambert volume absorption tints transmitted light by attenuation_color and deepens with shorter distance.
    let mut o_abs = opts(96, 96, 64);
    o_abs.tone_mapping = ToneMapping::None;
    o_abs.hdri_file = Some(write_const_hdr("furnace_abs_1.0.hdr", 0.8));
    o_abs.hdri_skybox = true;
    let avg_rgb = |img: &igv_scene::Image| -> [f64; 3] {
        let mut sum = [0.0; 3];
        let mut n = 0.0;
        let (cx, cy) = (img.width as f64 * 0.5, img.height as f64 * 0.5);
        for y in 0..img.height {
            for x in 0..img.width {
                let dx = x as f64 + 0.5 - cx;
                let dy = y as f64 + 0.5 - cy;
                if dx * dx + dy * dy <= 20.0 * 20.0 {
                    let i = ((y * img.width + x) * 4) as usize;
                    for c in 0..3 {
                        sum[c] += f64::from(img.rgba8[i + c]) / 255.0;
                    }
                    n += 1.0;
                }
            }
        }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    };
    let mk_sphere = |atten_dist: f32| {
        let mut s = Scene::new("abs");
        s.materials.push(PbrMaterial {
            base_color: [1.0; 4],
            transmission: 1.0,
            roughness: 0.0,
            ior: 1.5,
            attenuation_color: [0.05, 0.9, 0.05],
            attenuation_distance: atten_dist,
            thickness: 2.0,
            ..Default::default()
        });
        s.add_mesh(uv_sphere(1.0, 64, 32), Some(0));
        s
    };
    let mild = avg_rgb(&r.render(&mk_sphere(2.5), &cam, &o_abs).expect("mild").image);
    let deep = avg_rgb(&r.render(&mk_sphere(0.6), &cam, &o_abs).expect("deep").image);
    println!("Beer-Lambert mild RGB {mild:?}, deep RGB {deep:?}");
    assert!(deep[1] > deep[0] * 1.6 && deep[1] > deep[2] * 1.6, "green dominates absorbed glass: {deep:?}");
    assert!(deep[0] < mild[0] * 0.7, "shorter attenuation_distance absorbs more red: mild={mild:?} deep={deep:?}");

    drop(r);
    assert_no_validation_errors();
}
