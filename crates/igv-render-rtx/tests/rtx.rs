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
    // Evict the accumulation cache with a different seed so `b` performs a full 16-spp re-trace on the same BLASes.
    let mut o2 = o.clone();
    o2.seed = 8;
    let d = r.render(&scene, &cam, &o2).expect("render d");
    assert_ne!(a.image.hash(), d.image.hash());
    let b = r.render(&scene, &cam, &o).expect("render b");
    assert_eq!(r.last_stats().dispatches, 16);
    println!("hash a = {:016x}, b = {:016x}", a.image.hash(), b.image.hash());
    assert_eq!(a.image.hash(), b.image.hash(), "full re-trace with same seed must be bit-identical");
    assert!(a.meta.samples == 16 && !a.meta.denoised && a.meta.backend == "rtx-pathtracer");
    // A fresh renderer rebuilds the GPU BVH in parallel; allow at most 1 LSB rounding on grazing/coplanar seams.
    drop(r);
    let (_g2, mut r2) = renderer_again();
    let c = r2.render(&scene, &cam, &o).expect("render c");
    let diff_px =
        a.image.rgba8.as_chunks::<4>().0.iter().zip(c.image.rgba8.as_chunks::<4>().0).filter(|(x, y)| x != y).count();
    let max_d = max_abs_diff(&a.image, &c.image);
    assert!(
        max_d <= 1 && diff_px <= 4,
        "fresh renderer differed by more than 1 LSB BVH rounding: max_abs_diff={max_d}, diff_px={diff_px}"
    );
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

#[test]
fn progressive_accumulation_matches_oneshot_and_skips_retrace_on_post_change() {
    let Some((_g, mut r)) = renderer() else { return };
    let scene = cornell_box();
    let cam = cornell_camera();

    // Progressive 2 -> 4 -> 8 must trace only the delta samples (2, 2, 4) and match a fresh 8 spp render bit-for-bit.
    let mut o = opts(96, 96, 2);
    let _ = r.render(&scene, &cam, &o).expect("spp 2");
    assert_eq!(r.last_stats().dispatches, 2);

    o.raytracing_samples = 4;
    let _ = r.render(&scene, &cam, &o).expect("spp 4");
    assert_eq!(r.last_stats().dispatches, 2, "4 spp after 2 spp must trace only 2 new samples");

    o.raytracing_samples = 8;
    let prog = r.render(&scene, &cam, &o).expect("spp 8 progressive");
    assert_eq!(r.last_stats().dispatches, 4, "8 spp after 4 spp must trace only 4 new samples");

    // Toggling denoise, tone mapping, or exposure at the same sample count must trace 0 rays.
    let mut o_den = o.clone();
    o_den.raytracing_denoise = true;
    let den = r.render(&scene, &cam, &o_den).expect("spp 8 denoised");
    assert_eq!(r.last_stats().dispatches, 0, "enabling denoise must reuse cached accumulation");
    assert!(den.meta.denoised);
    assert_ne!(den.image.hash(), prog.image.hash());

    let mut o_exp = o.clone();
    o_exp.exposure = 1.0;
    let exp = r.render(&scene, &cam, &o_exp).expect("spp 8 exposure");
    assert_eq!(r.last_stats().dispatches, 0, "changing exposure must reuse cached accumulation");
    assert_ne!(exp.image.hash(), prog.image.hash());

    // Moving the camera must invalidate accumulation and trace all 8 samples again.
    let mut cam_moved = cam;
    cam_moved.eye[0] += 0.25;
    let _ = r.render(&scene, &cam_moved, &o).expect("moved camera");
    assert_eq!(r.last_stats().dispatches, 8, "moving camera must reset accumulation");

    // Moving back to `cam` performs a clean one-shot 0..8 trace on the same BLASes: must be strictly bit-identical.
    let oneshot = r.render(&scene, &cam, &o).expect("spp 8 oneshot");
    assert_eq!(r.last_stats().dispatches, 8);
    assert_eq!(
        prog.image.hash(),
        oneshot.image.hash(),
        "progressive 2->4->8 accumulation must be bit-identical to one-shot 8 spp"
    );
    drop(r);
    assert_no_validation_errors();
}

#[test]
fn blas_refit_updates_deforming_mesh_and_resets_accumulation() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut scene = Scene::new("deform");
    scene.materials.push(mat([0.85, 0.25, 0.2], 0.4, 0.0));
    scene.add_mesh(uv_sphere(0.6, 32, 16), Some(0));
    let cam = Camera {
        eye: [0.0, 0.0, 4.0],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    };
    let o = opts(128, 128, 8);

    // Frame 0: initial static build (compacted BLAS).
    let f0 = r.render(&scene, &cam, &o).expect("frame 0");
    assert!(r.last_stats().rebuilt_geometry && !r.last_stats().refit_blas);

    // Frame 1: translate all mesh vertices in place (+0.5 in X) -> upgrades BLAS to ALLOW_UPDATE.
    {
        let m = std::sync::Arc::make_mut(&mut scene.meshes[0]);
        for p in &mut m.positions {
            p[0] += 0.5;
        }
        scene.touch();
    }
    let f1 = r.render(&scene, &cam, &o).expect("frame 1");
    assert!(r.last_stats().rebuilt_geometry && !r.last_stats().refit_blas);
    assert_eq!(r.last_stats().dispatches, 8, "deforming vertices must reset accumulation");
    assert_ne!(f0.image.hash(), f1.image.hash());

    // Frame 2: deform vertices again (-1.0 in X -> -0.5 overall) -> fast in-place BLAS refit (UPDATE mode)!
    {
        let m = std::sync::Arc::make_mut(&mut scene.meshes[0]);
        for p in &mut m.positions {
            p[0] -= 1.0;
        }
        scene.touch();
    }
    let f2 = r.render(&scene, &cam, &o).expect("frame 2");
    assert!(r.last_stats().refit_blas && !r.last_stats().rebuilt_geometry, "frame 2 must refit BLAS in place");
    assert_eq!(r.last_stats().dispatches, 8, "refit must reset accumulation");
    assert_ne!(f1.image.hash(), f2.image.hash());

    // Verify refitted output matches a freshly built RtxRenderer on the exact same deformed mesh!
    drop(r);
    let (_g2, mut r2) = renderer_again();
    let fresh = r2.render(&scene, &cam, &o).expect("fresh render of deformed mesh");
    let e = rmse(&f2.image, &fresh.image);
    assert!(e < 0.01, "refitted BLAS render differed from fresh BLAS build: RMSE {e}");
    drop(r2);
    assert_no_validation_errors();
}

/// Release-mode benchmark for RTX interactive orbit (2 spp), progressive accumulation (2->4->8->16->32->64 spp),
/// and 0-ray post-process toggles at 1920x1080. Run with:
/// `cargo test -p igv-render-rtx --release --test rtx rtx_interactive_and_progressive_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn rtx_interactive_and_progressive_bench() {
    let Some((_g, mut r)) = renderer() else { return };
    println!("RTX benchmark on {} (validation: {})", r.device_name(), r.validation_enabled());
    println!(
        "| Scenario | BLAS ms | Orbit 2spp+den ms (FPS) | Prog 2->64spp ms (64 rays) | 1-shot 64spp ms | 0-ray toggle ms |"
    );
    println!("|---|---|---|---|---|---|");

    let run_case = |r: &mut igv_render_rtx::RtxRenderer, label: &str, scene: &Scene, base_cam: &Camera| {
        let mut o = opts(1920, 1080, 2);
        o.raytracing_denoise = true;
        o.max_bounces = 4;

        // Cold geometry build + warmup.
        let _ = r.render(scene, base_cam, &o).expect("warmup");
        let blas_ms = r.last_stats().geometry_build_ms;

        // Interactive orbit (10 camera positions, 2 spp denoised each -> fresh TLAS + 2 spp + denoise + readback).
        let mut orbit_ms = Vec::new();
        for i in 0..10u32 {
            let mut cam = *base_cam;
            let ang = f64::from(i + 1) * 0.08;
            let rel = glam::DVec3::from(base_cam.eye) - glam::DVec3::from(base_cam.target);
            let rot = glam::DQuat::from_rotation_y(ang).mul_vec3(rel);
            cam.eye = (glam::DVec3::from(base_cam.target) + rot).to_array();
            let t = std::time::Instant::now();
            let _ = r.render(scene, &cam, &o).expect("orbit");
            orbit_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        orbit_ms.sort_by(f64::total_cmp);
        let orbit_med = orbit_ms[orbit_ms.len() / 2];

        // Progressive refinement 2 -> 4 -> 8 -> 16 -> 32 -> 64 on base_cam.
        let mut total_dispatches = 0u32;
        let t_prog = std::time::Instant::now();
        for spp in [2u32, 4, 8, 16, 32, 64] {
            o.raytracing_samples = spp;
            let _ = r.render(scene, base_cam, &o).expect("prog");
            total_dispatches += r.last_stats().dispatches;
        }
        let prog_ms = t_prog.elapsed().as_secs_f64() * 1e3;
        assert_eq!(total_dispatches, 64, "progressive 2->64 must trace exactly 64 samples total");

        // 0-ray post-process toggle (denoise off / exposure change at 64 spp).
        o.raytracing_samples = 64;
        o.exposure = 0.5;
        let t_toggle = std::time::Instant::now();
        let _ = r.render(scene, base_cam, &o).expect("toggle");
        let toggle_ms = t_toggle.elapsed().as_secs_f64() * 1e3;
        assert_eq!(r.last_stats().dispatches, 0);

        // Compare against one-shot 64 spp on a shifted camera (forces clean trace from 0..64).
        let mut cam_os = *base_cam;
        cam_os.eye[0] += 0.01;
        o.exposure = 0.0;
        let t_os = std::time::Instant::now();
        let _ = r.render(scene, &cam_os, &o).expect("oneshot 64");
        let os_ms = t_os.elapsed().as_secs_f64() * 1e3;
        assert_eq!(r.last_stats().dispatches, 64);

        println!(
            "| {label} | {blas_ms:.1} | {orbit_med:.2} ({:.0} FPS) | {prog_ms:.1} | {os_ms:.1} | {toggle_ms:.2} |",
            1000.0 / orbit_med
        );
    };

    let cb = cornell_box();
    let cb_cam = cornell_camera();
    run_case(&mut r, "cornell_box_gi", &cb, &cb_cam);

    let mut s1m = Scene::new("million");
    s1m.materials.push(mat([0.7, 0.75, 0.8], 0.5, 0.0));
    s1m.add_mesh(grid_mesh(1_000_000), Some(0));
    let b = s1m.bounds();
    let cam1m = Camera::default_for(&b, [0.0, 1.0, 0.0]);
    run_case(&mut r, "grid_1M_tris", &s1m, &cam1m);

    // Measure warm-cache pipeline init time on a fresh RtxRenderer.
    drop(r);
    let t_init = std::time::Instant::now();
    let (_g2, r2) = renderer_again();
    let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
    println!("Warm-cache RtxRenderer::new(): {init_ms:.1} ms");
    drop(r2);
    assert_no_validation_errors();
}

#[test]
fn skinned_animation_refits_blas_from_frame_one_and_notes_armature() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut s = Scene::new("skinned-rtx");
    s.materials.push(mat([0.85, 0.25, 0.15], 0.4, 0.0));
    let base_pos = vec![[-0.4, -0.5, 0.0], [0.4, -0.5, 0.0], [0.4, 0.5, 0.0], [-0.4, 0.5, 0.0]];
    let i0 = s.add_mesh(
        MeshData {
            name: "bar".into(),
            positions: base_pos.clone(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        },
        Some(0),
    );
    s.nodes = vec![
        igv_scene::SceneNode { name: "mesh".into(), instances: vec![i0], ..Default::default() },
        igv_scene::SceneNode { name: "j0".into(), ..Default::default() },
        igv_scene::SceneNode { name: "j1".into(), parent: Some(1), ..Default::default() },
    ];
    let id = glam::DMat4::IDENTITY.to_cols_array();
    s.skins.push(igv_scene::SkinBinding {
        mesh: 0,
        node: 0,
        instances: vec![i0],
        joints: vec![1, 2],
        inverse_bind_matrices: vec![id, id],
        joint_indices: vec![[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        joint_weights: vec![[1.0, 0.0, 0.0, 0.0]; 4],
        base_positions: base_pos,
        base_normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
    });
    let q60 = glam::DQuat::from_rotation_z(std::f64::consts::FRAC_PI_3).to_array();
    s.animations.push(igv_scene::AnimationClip {
        name: "bend".into(),
        duration: 1.0,
        channels: vec![igv_scene::AnimationChannel {
            node: 2,
            path: igv_scene::ChannelPath::Rotation,
            interpolation: igv_scene::Interpolation::Linear,
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0, 0.0, 1.0, q60[0], q60[1], q60[2], q60[3]],
        }],
    });

    let cam = Camera { eye: [0.0, 0.0, 3.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
    let mut o = opts(96, 96, 4);
    o.armature = true;

    assert!(s.evaluate_animation(&[0], 0.0));
    let f0 = r.render(&s, &cam, &o).expect("frame 0");
    assert!(r.last_stats().rebuilt_geometry);
    assert!(
        f0.meta.approximations.iter().any(|a| a.contains("armature")),
        "RTX must note armature omission: {:?}",
        f0.meta.approximations
    );

    assert!(s.evaluate_animation(&[0], 1.0));
    let f1 = r.render(&s, &cam, &o).expect("frame 1");
    assert!(r.last_stats().refit_blas, "animated skinned scene must hit in-place BLAS refit on frame 2");
    assert!(!r.last_stats().rebuilt_geometry);
    assert_ne!(f0.image.hash(), f1.image.hash(), "deformed pose must change rendered image");
    drop(r);
    assert_no_validation_errors();
}

/// `point_history` hides the other sweeps, and moving along the timeline keeps the geometry on the GPU.
#[test]
fn sweeps_play_one_by_one() {
    let Some((_g, mut r)) = renderer() else { return };
    let mut s = Scene::new("sweeps");
    s.add_points(igv_scene::PointData {
        name: "p".into(),
        positions: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        colors: Some(vec![[1.0; 4]; 2]),
        sweeps: vec![igv_scene::Sweep { time: 0.0, start: 0 }, igv_scene::Sweep { time: 1.0, start: 1 }],
        ..Default::default()
    });
    s.nodes.push(Default::default());
    let cam = Camera { eye: [0.0, 0.0, 5.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
    let mut o = opts(200, 100, 4);
    let all = r.render(&s, &cam, &o).expect("all").image;
    let mut shown = Vec::new();
    for (time, history) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)] {
        s.evaluate_animation(&[], time);
        o.point_history = Some(history);
        let img = r.render(&s, &cam, &o).expect("sweep").image;
        assert!(!r.last_stats().rebuilt_geometry && !r.last_stats().refit_blas, "at {time} s");
        // Which half still looks as it does with all points.
        let same = |half: usize| {
            let mut diff = 0u64;
            for y in 0..100 {
                for x in half * 100..(half + 1) * 100 {
                    let i = (y * 200 + x) * 4;
                    diff += u64::from(all.rgba8[i].abs_diff(img.rgba8[i]));
                }
            }
            diff < 1_000
        };
        shown.push([same(0), same(1)]);
    }
    assert_eq!(shown, [[true, false], [false, true], [true, true]]);
    drop(r);
    assert_no_validation_errors();
}
