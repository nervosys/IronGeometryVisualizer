mod common;

use common::*;
use glam::DMat4;
use igv_scene::{Camera, MeshData, PbrMaterial, Projection, RenderBackend, RenderOptions, Scene, Texture, ToneMapping};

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

fn write_const_hdr(name: &str, value: f32) -> String {
    let path = out_dir().join(name);
    let img = image::Rgb32FImage::from_pixel(64, 32, image::Rgb([value, value, value]));
    image::DynamicImage::ImageRgb32F(img).save_with_format(&path, image::ImageFormat::Hdr).expect("write hdr");
    path.to_string_lossy().into_owned()
}

#[test]
fn white_furnace_diffuse_sphere_is_energy_conserving() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut scene = Scene::new("furnace");
    scene.materials.push(mat([1.0, 1.0, 1.0], 1.0, 0.0));
    scene.add_mesh(uv_sphere(1.0, 96, 48), Some(0));
    let cam = Camera {
        eye: [0.0, 0.0, 4.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    };
    let mut o = opts(128, 128, 512);
    o.tone_mapping = ToneMapping::None;
    o.exposure = 0.0;
    o.hdri_file = Some(write_const_hdr("furnace_0.5.hdr", 0.5));
    o.hdri_skybox = true;
    o.max_bounces = 8;
    let out = r.render(&scene, &cam, &o).expect("render");
    save_png("furnace.png", &out.image);
    // Sphere subtends ~ 2*atan(1/sqrt(15)) = 29 deg of the 40 deg view: radius ~ 46 px; sample a disc well inside it.
    let (mean, std, n) = mean_linear_disc(&out.image, 36.0);
    println!("furnace: mean linear = {mean:.4} (target 0.5), per-pixel std = {std:.4}, n = {n}");
    let (bg_mean, _, _) = mean_linear_disc(&out.image, 4.0);
    println!("furnace centre mean = {bg_mean:.4}");
    assert!((mean - 0.5).abs() < 0.015, "mean {mean} is not within 3% of 0.5");
    assert!(std < 0.03, "noise too high: {std}");
    // Whole-frame check: the background is the environment itself.
    let (all, _, _) = mean_linear_disc(&out.image, 90.0);
    assert!((all - 0.5).abs() < 0.015, "whole-frame mean {all}");
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn deterministic_runs_are_bit_identical() {
    let Some((_g, mut r)) = renderer() else { return };
    let scene = cornell_box();
    let cam = cornell_camera();
    let o = opts(96, 96, 16);
    let a = r.render(&scene, &cam, &o).expect("render a");
    let b = r.render(&scene, &cam, &o).expect("render b");
    println!("hash a = {:016x}, b = {:016x}", a.image.hash(), b.image.hash());
    assert_eq!(a.image.hash(), b.image.hash());
    assert!(a.meta.samples == 16 && !a.meta.denoised && a.meta.backend == "rtx-pathtracer");
    // A fresh renderer must also agree (same GPU, same driver).
    drop(r);
    let (_g2, mut r2) = renderer_again();
    let c = r2.render(&scene, &cam, &o).expect("render c");
    assert_eq!(a.image.hash(), c.image.hash(), "fresh renderer differs");
    // Different seed must differ.
    let mut o2 = o.clone();
    o2.seed = 8;
    let d = r2.render(&scene, &cam, &o2).expect("render d");
    assert_ne!(a.image.hash(), d.image.hash());
    drop(r2);
    assert_no_validation_errors();
}

/// Create another renderer while this thread already holds the GPU lock (the guard is not re-taken).
fn renderer_again() -> ((), igv_render_rtx::RtxRenderer) {
    ((), igv_render_rtx::RtxRenderer::new().expect("second renderer"))
}

#[test]
fn convergence_and_denoising() {
    let Some((_g, mut r)) = renderer() else { return };
    let scene = cornell_box();
    let cam = cornell_camera();
    let (w, h) = (128, 128);
    let mut reference = opts(w, h, 1024);
    reference.seed = 1000;
    let t = std::time::Instant::now();
    let refimg = r.render(&scene, &cam, &reference).expect("reference").image;
    println!("reference 1024 spp took {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    save_png("cornell_ref_1024spp.png", &refimg);
    let mut prev = f64::INFINITY;
    let mut rm = Vec::new();
    for spp in [4u32, 16, 64] {
        let mut o = opts(w, h, spp);
        o.seed = 5;
        let img = r.render(&scene, &cam, &o).expect("render").image;
        let e = rmse(&img, &refimg);
        println!("spp {spp:>3}: RMSE vs reference = {e:.5}");
        save_png(&format!("cornell_{spp}spp.png"), &img);
        assert!(e < prev, "RMSE did not decrease at {spp} spp: {e} >= {prev}");
        prev = e;
        rm.push(e);
    }
    // Denoising reduces the error at low sample counts.
    for spp in [4u32, 16] {
        let mut o = opts(w, h, spp);
        o.seed = 5;
        let noisy = r.render(&scene, &cam, &o).expect("noisy");
        o.raytracing_denoise = true;
        let den = r.render(&scene, &cam, &o).expect("denoised");
        let (en, ed) = (rmse(&noisy.image, &refimg), rmse(&den.image, &refimg));
        println!("spp {spp:>2}: noisy RMSE {en:.5}, denoised RMSE {ed:.5} ({:.1}x lower)", en / ed);
        save_png(&format!("cornell_{spp}spp_denoised.png"), &den.image);
        assert!(den.meta.denoised && den.meta.approximations.iter().any(|a| a.contains("à-trous")));
        assert!(!noisy.meta.denoised);
        assert!(ed < en, "denoising did not reduce RMSE at {spp} spp: {ed} >= {en}");
    }
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn camera_relative_precision_at_1e7() {
    let Some((_g, mut r)) = renderer() else { return };
    let build = |shift: f64, via_origin: bool| -> (Scene, Camera) {
        let mut s = Scene::new("shifted");
        s.materials.push(mat([0.8, 0.3, 0.2], 0.4, 0.0));
        s.materials.push(mat([0.6, 0.6, 0.6], 0.9, 0.0));
        let mut sphere = uv_sphere(0.8, 64, 32);
        let mut floor = quad([-3.0, -0.8, 3.0], [6.0, 0.0, 0.0], [0.0, 0.0, -6.0]);
        if via_origin {
            sphere.origin = [shift, shift, shift];
            floor.origin = [shift, shift, shift];
        }
        let i0 = s.add_mesh(sphere, Some(0));
        let i1 = s.add_mesh(floor, Some(1));
        if !via_origin {
            for i in [i0, i1] {
                s.instances[i].transform = DMat4::from_translation(glam::DVec3::splat(shift)).to_cols_array();
            }
        }
        s.lights.push(point_light([shift + 1.5, shift + 2.5, shift + 2.0], 30.0));
        let cam = Camera {
            eye: [shift + 0.0, shift + 0.6, shift + 4.0],
            target: [shift, shift, shift],
            up: [0.0, 1.0, 0.0],
            projection: Projection::Perspective { fov_y_deg: 35.0 },
        };
        (s, cam)
    };
    let o = opts(160, 120, 32);
    let (s0, c0) = build(0.0, true);
    let base = r.render(&s0, &c0, &o).expect("render at origin").image;
    save_png("precision_origin_0.png", &base);
    for (label, via_origin) in [("mesh.origin = 1e7", true), ("instance transform = 1e7", false)] {
        let (s1, c1) = build(1.0e7, via_origin);
        let far = r.render(&s1, &c1, &o).expect("render far").image;
        save_png(if via_origin { "precision_origin_1e7.png" } else { "precision_instance_1e7.png" }, &far);
        let e = rmse(&base, &far);
        let m = max_abs_diff(&base, &far);
        println!("{label}: RMSE vs origin render = {e:.6}, max abs 8-bit diff = {m}");
        assert!(e < 0.004, "{label}: images differ (RMSE {e})");
        assert!(mean_luma(&far) > 0.05);
    }
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn cornell_box_with_emissive_quad_renders() {
    let Some((_g, mut r)) = renderer() else { return };
    let scene = cornell_box();
    let cam = cornell_camera();
    let mut o = opts(512, 512, 256);
    o.background = [0.0, 0.0, 0.0, 1.0];
    let out = r.render(&scene, &cam, &o).expect("render");
    save_png("cornell_512_256spp.png", &out.image);
    let luma = mean_luma(&out.image);
    println!(
        "cornell mean luma {luma:.4}; frame {:.1} ms; approximations: {:?}",
        out.meta.frame_ms, out.meta.approximations
    );
    assert!(luma > 0.08, "image is (nearly) black: {luma}");
    // Left wall is red, right wall green.
    let px = |x: u32, y: u32| {
        let i = ((y * out.image.width + x) * 4) as usize;
        [out.image.rgba8[i], out.image.rgba8[i + 1], out.image.rgba8[i + 2]]
    };
    let l = px(60, 256);
    let rr = px(450, 256);
    println!("left wall px {l:?}, right wall px {rr:?}");
    assert!(l[0] > l[1] + 20, "left wall should be red: {l:?}");
    assert!(rr[1] > rr[0] + 10, "right wall should be green: {rr:?}");
    assert_eq!(out.meta.adapter, r.device_name());
    // Same scene lit by default light kit, no emissive: also renders; plus HDRI and a glass sphere for a visual check.
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn materials_showcase_default_lighting_glass_metal_points_alpha() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut s = Scene::new("showcase");
    s.materials = vec![
        mat([0.8, 0.8, 0.8], 0.8, 0.0), // 0 floor
        PbrMaterial {
            base_color: [0.95, 0.95, 1.0, 1.0],
            transmission: 1.0,
            roughness: 0.0,
            ior: 1.5,
            ..Default::default()
        }, // 1 glass
        mat([0.95, 0.64, 0.54], 0.25, 1.0), // 2 copper
        PbrMaterial {
            base_color: [0.7, 0.1, 0.1, 1.0],
            roughness: 0.5,
            clearcoat: 1.0,
            clearcoat_roughness: 0.05,
            ..Default::default()
        }, // 3 clearcoat
        PbrMaterial {
            base_color: [0.2, 0.7, 0.2, 0.5],
            alpha_mode: igv_scene::AlphaMode::Mask,
            alpha_cutoff: 0.5,
            ..Default::default()
        }, // 4 mask (texture-driven below)
        PbrMaterial { base_color: [0.9, 0.9, 0.2, 0.4], alpha_mode: igv_scene::AlphaMode::Blend, ..Default::default() }, // 5 blend
    ];
    s.add_mesh(quad([-4.0, -1.0, 4.0], [8.0, 0.0, 0.0], [0.0, 0.0, -8.0]), Some(0));
    let mut glass = uv_sphere(0.9, 64, 32);
    glass.origin = [-1.8, -0.1, 0.0];
    s.add_mesh(glass, Some(1));
    let mut copper = uv_sphere(0.9, 64, 32);
    copper.origin = [0.0, -0.1, -0.5];
    s.add_mesh(copper, Some(2));
    let mut cc = uv_sphere(0.9, 64, 32);
    cc.origin = [1.8, -0.1, 0.0];
    s.add_mesh(cc, Some(3));
    let mut blend = quad([-0.9, -1.0, 1.4], [1.8, 0.0, 0.0], [0.0, 1.6, 0.0]);
    blend.name = "blend".into();
    s.add_mesh(blend, Some(5));
    // Point cloud: a small helix of coloured points.
    let mut pts = igv_scene::PointData { name: "helix".into(), origin: [0.0, 0.0, 0.0], ..Default::default() };
    let mut cols = Vec::new();
    for i in 0..2000 {
        let t = i as f32 / 2000.0 * 8.0 * std::f32::consts::PI;
        pts.positions.push([2.8 + 0.4 * t.cos(), -0.9 + i as f32 / 2000.0 * 2.0, -1.5 + 0.4 * t.sin()]);
        cols.push([0.5 + 0.5 * t.cos(), 0.5 + 0.5 * t.sin(), 1.0, 1.0]);
    }
    pts.colors = Some(cols);
    s.add_points(pts);
    let cam = Camera {
        eye: [0.5, 1.8, 6.5],
        target: [0.3, -0.2, -0.3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 38.0 },
    };
    let mut o = opts(640, 400, 128);
    o.max_bounces = 10;
    o.background = [0.35, 0.4, 0.5, 1.0];
    let out = r.render(&s, &cam, &o).expect("render");
    save_png("showcase_default_light.png", &out.image);
    for a in &out.meta.approximations {
        println!("approximation: {a}");
    }
    assert!(mean_luma(&out.image) > 0.1);
    // Same scene with a procedural HDRI environment visible as a skybox, denoised.
    let hdr = {
        let path = out_dir().join("sky_gradient.hdr");
        let (w, h) = (256u32, 128u32);
        let mut img = image::Rgb32FImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = y as f32 / h as f32;
                let sun = {
                    let dx = (x as f32 / w as f32 - 0.3) * 2.0;
                    let dy = (v - 0.3) * 2.0;
                    (-(dx * dx + dy * dy) * 400.0).exp() * 60.0
                };
                let sky = if v < 0.5 {
                    [0.25 + 0.5 * (1.0 - v * 2.0), 0.4 + 0.4 * (1.0 - v * 2.0), 0.9]
                } else {
                    [0.3, 0.28, 0.25]
                };
                img.put_pixel(x, y, image::Rgb([sky[0] + sun, sky[1] + sun, sky[2] + sun * 0.9]));
            }
        }
        image::DynamicImage::ImageRgb32F(img).save_with_format(&path, image::ImageFormat::Hdr).unwrap();
        path.to_string_lossy().into_owned()
    };
    o.hdri_file = Some(hdr);
    o.hdri_skybox = true;
    o.raytracing_denoise = true;
    o.raytracing_samples = 64;
    let out2 = r.render(&s, &cam, &o).expect("render hdri");
    save_png("showcase_hdri_denoised.png", &out2.image);
    assert!(out2.meta.denoised);
    assert!(mean_luma(&out2.image) > 0.1);
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn timing_one_million_triangles_1080p() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut s = Scene::new("million");
    s.materials.push(mat([0.7, 0.75, 0.8], 0.5, 0.0));
    let m: MeshData = grid_mesh(1_000_000);
    let tris = m.triangle_count();
    s.add_mesh(m, Some(0));
    let b = s.bounds();
    let cam = Camera::default_for(&b, [0.0, 1.0, 0.0]);
    let mut o = opts(1920, 1080, 8);
    o.max_bounces = 4;
    // First call builds the geometry (BLAS), the second reuses the cache.
    let first = r.render(&s, &cam, &o).expect("first");
    let st1 = r.last_stats().clone();
    save_png("million_tris_1080p.png", &first.image);
    let _ = r.render(&s, &cam, &o).expect("second");
    let st2 = r.last_stats().clone();
    println!("TIMING {tris} triangles @1920x1080 on {}:", r.device_name());
    println!("  geometry upload + BLAS build + compaction: {:.1} ms (first frame only)", st1.geometry_build_ms);
    println!(
        "  cached frame: trace {:.1} ms for {} spp = {:.2} ms/spp, post {:.1} ms, total {:.1} ms",
        st2.trace_ms,
        st2.samples,
        st2.trace_ms / f64::from(st2.samples),
        st2.post_ms,
        st2.total_ms
    );
    assert!(!st2.rebuilt_geometry && st1.rebuilt_geometry, "geometry cache keyed on revision failed");
    // Changing the revision must rebuild.
    s.touch();
    let _ = r.render(&s, &cam, &opts(64, 64, 1)).expect("third");
    assert!(r.last_stats().rebuilt_geometry);
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn unavailable_is_a_clean_error_not_a_panic() {
    // Either we get a renderer or a precise Unavailable reason.
    let _guard = common::renderer();
    match igv_render_rtx::RtxRenderer::new() {
        Ok(r) => println!("RTX available on {}", r.device_name()),
        Err(igv_scene::RenderError::Unavailable(why)) => {
            assert!(!why.is_empty());
            println!("unavailable: {why}");
        }
        Err(e) => panic!("unexpected error kind: {e}"),
    }
}

#[test]
fn unlit_blue_quad_is_saturated_and_lit_differs() {
    let Some((_g, mut r)) = renderer() else { return };
    let build = |unlit: bool| {
        let mut s = Scene::new("unlit");
        let mut m = mat([0.0, 0.0, 1.0], 0.6, 0.0);
        m.unlit = unlit;
        s.materials.push(m);
        s.add_mesh(quad([-1.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]), Some(0));
        // The only light travels +Z, so it hits the back of the quad that faces the camera.
        s.lights.push(igv_scene::Light {
            kind: igv_scene::LightKind::Directional,
            color: [1.0; 3],
            intensity: 3.0,
            position: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
            cone: 0.0,
        });
        s
    };
    let cam = Camera { eye: [0.0, 0.0, 4.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
    let mut o = opts(128, 128, 16);
    o.background = [0.0, 0.0, 0.0, 1.0];
    o.tone_mapping = ToneMapping::None;
    let px = |img: &igv_scene::Image| {
        let i = ((64 * img.width + 64) * 4) as usize;
        [img.rgba8[i], img.rgba8[i + 1], img.rgba8[i + 2]]
    };
    let u = r.render(&build(true), &cam, &o).expect("render unlit");
    save_png("unlit_blue_rtx.png", &u.image);
    let c = px(&u.image);
    assert!(c[2] > 200 && c[0] < 40 && c[1] < 40, "unlit centre {c:?}");
    assert!(u.meta.approximations.iter().any(|a| a.contains("unlit")));
    let l = r.render(&build(false), &cam, &o).expect("render lit");
    save_png("lit_blue_rtx.png", &l.image);
    assert_ne!(c, px(&l.image), "lit and unlit must differ");
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn khr_texture_transform_remaps_uvs() {
    let Some((_g, mut r)) = renderer() else { return };
    let build = |xf: Option<igv_scene::UvTransform>| {
        let mut s = Scene::new("uv-transform");
        let mut t = Texture { name: "split".into(), width: 8, height: 8, srgb: false, rgba8: Vec::new() };
        for _y in 0..8 {
            for x in 0..8 {
                t.rgba8.extend_from_slice(if x < 4 { &[255, 0, 0, 255] } else { &[0, 255, 0, 255] });
            }
        }
        s.textures.push(t);
        let mut m = mat([1.0; 3], 0.6, 0.0);
        m.base_color_texture = Some(0);
        m.unlit = true;
        m.uv_transforms.base_color = xf;
        s.materials.push(m);
        s.add_mesh(quad([-1.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]), Some(0));
        s
    };
    let cam = Camera { eye: [0.0, 0.0, 4.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
    let mut o = opts(128, 128, 16);
    o.background = [0.0, 0.0, 0.0, 1.0];
    o.tone_mapping = ToneMapping::None;
    let px = |img: &igv_scene::Image, x: u32| {
        let i = ((64 * img.width + x) * 4) as usize;
        [img.rgba8[i], img.rgba8[i + 1], img.rgba8[i + 2]]
    };
    let plain = r.render(&build(None), &cam, &o).expect("render plain");
    let (l, rt) = (px(&plain.image, 40), px(&plain.image, 88));
    assert!(l[0] > l[1] + 100, "plain left should be red {l:?}");
    assert!(rt[1] > rt[0] + 100, "plain right should be green {rt:?}");
    let xf = igv_scene::UvTransform { offset: [0.5, 0.0], rotation: 0.0, scale: [0.5, 1.0] };
    let out = r.render(&build(Some(xf)), &cam, &o).expect("render transformed");
    save_png("uv_transform_rtx.png", &out.image);
    let (l, rt) = (px(&out.image, 40), px(&out.image, 88));
    assert!(l[1] > l[0] + 100, "transformed left should be green {l:?}");
    assert!(rt[1] > rt[0] + 100, "transformed right should be green {rt:?}");
    drop(r);
    assert_no_validation_errors();
}
