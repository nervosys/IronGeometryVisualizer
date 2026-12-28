mod common;

use common::*;
use igv_scene::{Camera, Image, Projection, Scene, SplatData};

/// One splat as plain numbers.
#[derive(Clone)]
struct S {
    pos: [f32; 3],
    scale: [f32; 3],
    rot: [f32; 4],
    opacity: f32,
    color: [f32; 3],
    sh: Vec<f32>,
}

impl S {
    fn new(pos: [f32; 3], sigma: f32, color: [f32; 3]) -> Self {
        Self { pos, scale: [sigma; 3], rot: [1.0, 0.0, 0.0, 0.0], opacity: 0.99, color, sh: Vec::new() }
    }
}

fn splat_data(list: &[S], degree: u32) -> SplatData {
    let coeffs = ((degree + 1) * (degree + 1) - 1) as usize;
    let mut sd = SplatData { name: "splats".into(), sh_degree: degree, ..Default::default() };
    for s in list {
        sd.positions.push(s.pos);
        sd.scales.push(s.scale);
        sd.rotations.push(s.rot);
        sd.opacities.push(s.opacity);
        sd.colors.push(s.color);
        let mut sh = s.sh.clone();
        sh.resize(coeffs * 3, 0.0);
        sd.sh_rest.extend(sh);
    }
    sd
}

fn scene_of(list: &[S], degree: u32) -> Scene {
    let mut sc = Scene::new("splats");
    sc.add_splats(splat_data(list, degree));
    sc
}

/// Linear value of an sRGB-encoded byte.
/// Mean display value, 0 to 1: splats blend in sRGB values, so that is where they are Gaussian.
fn lum(img: &Image, x: u32, y: u32) -> f32 {
    let p = pixel(img, x, y);
    p[..3].iter().map(|&v| f32::from(v)).sum::<f32>() / 765.0
}

/// Display-value centroid and second moments (xx, xy, yy) of the whole image.
fn moments(img: &Image) -> ([f32; 2], [f32; 3], f32) {
    let (mut sw, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..img.height {
        for x in 0..img.width {
            let w = f64::from(lum(img, x, y));
            sw += w;
            sx += w * (f64::from(x) + 0.5);
            sy += w * (f64::from(y) + 0.5);
        }
    }
    let (cx, cy) = (sx / sw, sy / sw);
    let (mut xx, mut xy, mut yy) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..img.height {
        for x in 0..img.width {
            let w = f64::from(lum(img, x, y));
            let (dx, dy) = (f64::from(x) + 0.5 - cx, f64::from(y) + 0.5 - cy);
            xx += w * dx * dx;
            xy += w * dx * dy;
            yy += w * dy * dy;
        }
    }
    ([cx as f32, cy as f32], [(xx / sw) as f32, (xy / sw) as f32, (yy / sw) as f32], sw as f32)
}

/// Pixels per world unit at the target plane for the default 30 degree camera and a square image.
fn px_per_unit(h: u32, distance: f64) -> f32 {
    (f64::from(h) * 0.5 / (distance * (15.0f64).to_radians().tan())) as f32
}

#[test]
fn isotropic_splat_is_a_round_gaussian_at_the_projected_position() {
    with_renderer(|r| {
        let (w, h, d) = (256u32, 256u32, 5.0);
        let sigma = 0.2f32;
        let scene = scene_of(&[S::new([0.5, -0.3, 0.0], sigma, [1.0, 1.0, 1.0])], 0);
        let out = render(r, &scene, &camera_at([0.0; 3], d), &opts(w, h));
        save_png("splat_isotropic", &out.image);
        let k = px_per_unit(h, d);
        let (c, m, _) = moments(&out.image);
        let (ex, ey) = (128.0 + 0.5 * k, 128.0 + 0.3 * k);
        assert!((c[0] - ex).abs() < 0.8 && (c[1] - ey).abs() < 0.8, "centroid {c:?}, expected ({ex}, {ey})");
        // Round: equal variances, no correlation. Gaussian: variance = sigma^2 (+ the 0.3 px^2 low-pass).
        let var = (sigma * k) * (sigma * k);
        assert!((m[0] / var - 1.0).abs() < 0.08 && (m[2] / var - 1.0).abs() < 0.08, "variances {m:?} vs {var}");
        assert!(m[1].abs() < 0.05 * var, "covariance {m:?}");
        // Gaussian falloff along both axes through the centre: value(r) / value(0) = exp(-r^2 / 2 sigma^2).
        let (px, py) = (ex.round() as u32, ey.round() as u32);
        let peak = lum(&out.image, px, py);
        assert!(peak > 0.9, "peak {peak}");
        for n_sigma in [1.0f32, 2.0] {
            let dx = (n_sigma * sigma * k).round() as u32;
            let want = (-0.5 * n_sigma * n_sigma).exp();
            for v in [
                lum(&out.image, px + dx, py),
                lum(&out.image, px - dx, py),
                lum(&out.image, px, py + dx),
                lum(&out.image, px, py - dx),
            ] {
                assert!((v / peak - want).abs() < 0.05, "falloff at {n_sigma} sigma: {} vs {want}", v / peak);
            }
        }
        // Nothing beyond 3 sigma + margin.
        assert!(lum(&out.image, px + (3.4 * sigma * k) as u32, py) < 0.003);
        assert!(
            out.meta.approximations.iter().any(|a| a.contains("sorted per frame on")),
            "{:?}",
            out.meta.approximations
        );
        assert!(out.meta.approximations.iter().any(|a| a.contains("SH evaluated per splat")));
        assert!(!out.meta.approximations.iter().any(|a| a.contains("not drawn")));
    });
}

#[test]
fn anisotropic_rotated_splat_elongates_along_its_axis() {
    with_renderer(|r| {
        let (w, h, d) = (256u32, 256u32, 5.0);
        let half = (std::f32::consts::FRAC_PI_4 * 0.5).sin_cos();
        // Long axis (local x) rotated 45 degrees about z: world direction (1, 1) = image direction (1, -1).
        let mut s = S::new([0.0; 3], 0.1, [1.0; 3]);
        s.scale = [0.4, 0.08, 0.08];
        s.rot = [half.1, 0.0, 0.0, half.0];
        let out = render(r, &scene_of(&[s.clone()], 0), &camera_at([0.0; 3], d), &opts(w, h));
        save_png("splat_anisotropic_45", &out.image);
        let k = px_per_unit(h, d);
        let (c, m, _) = moments(&out.image);
        assert!((c[0] - 128.0).abs() < 0.8 && (c[1] - 128.0).abs() < 0.8, "{c:?}");
        // Principal axes of the second-moment matrix.
        let tr = m[0] + m[2];
        let det = m[0] * m[2] - m[1] * m[1];
        let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
        let (l1, l2) = (tr / 2.0 + disc, tr / 2.0 - disc);
        assert!(
            (l1.sqrt() / (0.4 * k) - 1.0).abs() < 0.08 && (l2.sqrt() / (0.08 * k) - 1.0).abs() < 0.1,
            "sigmas {} {} vs {} {}",
            l1.sqrt(),
            l2.sqrt(),
            0.4 * k,
            0.08 * k
        );
        // Image y points down, so a (1, 1) world direction has negative image covariance.
        assert!(m[1] < -0.9 * (l1 - l2) / 2.0, "xy covariance {m:?}");
        let angle = (0.5 * (2.0 * m[1]).atan2(m[0] - m[2])).to_degrees();
        assert!((angle + 45.0).abs() < 2.0, "principal angle {angle}");

        // The mirror rotation (-45 degrees) elongates the other diagonal; no rotation elongates x.
        let mut s2 = s.clone();
        s2.rot = [half.1, 0.0, 0.0, -half.0];
        let (_, m2, _) = moments(&render(r, &scene_of(&[s2], 0), &camera_at([0.0; 3], d), &opts(w, h)).image);
        assert!(m2[1] > 0.9 * (l1 - l2) / 2.0, "{m2:?}");
        let mut s3 = s;
        s3.rot = [1.0, 0.0, 0.0, 0.0];
        let (_, m3, _) = moments(&render(r, &scene_of(&[s3], 0), &camera_at([0.0; 3], d), &opts(w, h)).image);
        assert!(m3[0] > 10.0 * m3[2] && m3[1].abs() < 0.02 * m3[0], "{m3:?}");
    });
}

#[test]
fn overlapping_splats_blend_in_depth_order() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let o = opts(128, 128);
        let near = S { opacity: 0.6, ..S::new([0.0, 0.0, 1.0], 0.3, [1.0, 0.0, 0.0]) };
        let far = S { opacity: 0.6, ..S::new([0.05, 0.0, -1.0], 0.3, [0.0, 0.0, 1.0]) };
        let a = render(r, &scene_of(&[near.clone(), far.clone()], 0), &cam, &o);
        let b = render(r, &scene_of(&[far.clone(), near.clone()], 0), &cam, &o);
        save_png("splat_order_a", &a.image);
        assert_eq!(a.image.hash(), b.image.hash(), "list order must not change the image");
        // Red is nearer, so red dominates the centre, and the two orders of depth differ.
        let c = pixel(&a.image, 64, 64);
        assert!(c[0] > c[2], "near red over far blue: {c:?}");
        let mut near_blue = near.clone();
        near_blue.color = [0.0, 0.0, 1.0];
        let mut far_red = far.clone();
        far_red.color = [1.0, 0.0, 0.0];
        let swapped = render(r, &scene_of(&[near_blue, far_red], 0), &cam, &o);
        let c2 = pixel(&swapped.image, 64, 64);
        assert!(c2[2] > c2[0], "near blue over far red: {c2:?}");
        // The exact "over" result at the centre of the near splat: C = 0.6 red + 0.4 * (0.6 blue * g_far).
        assert!(c[0] > 150 && c[2] > 20, "{c:?}");
    });
}

#[test]
fn spherical_harmonics_make_colour_depend_on_the_view_direction() {
    with_renderer(|r| {
        let d = 5.0;
        let o = opts(64, 64);
        // Camera on +x and on -x looking at the splat at the origin.
        let from_pos_x = Camera { eye: [d, 0.0, 0.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
        let from_neg_x = Camera { eye: [-d, 0.0, 0.0], ..from_pos_x };
        let mut s = S::new([0.0; 3], 0.3, [0.5, 0.5, 0.5]);
        // Degree-1 coefficient 2 multiplies -x in the view direction: red grows when viewed from +x (direction -x).
        s.sh = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let deg0 = scene_of(&[s.clone()], 0);
        let deg1 = scene_of(&[s], 1);
        let mut centre = |sc: &Scene, cam: &Camera| pixel(&render(r, sc, cam, &o).image, 32, 32);
        let (a0, b0) = (centre(&deg0, &from_pos_x), centre(&deg0, &from_neg_x));
        let (a1, b1) = (centre(&deg1, &from_pos_x), centre(&deg1, &from_neg_x));
        assert_eq!(a0, b0, "degree 0 is view independent");
        assert!(a1[0] > a0[0] + 20 && b1[0] < b0[0] - 20, "degree 1: +x {a1:?}, -x {b1:?}, degree 0 {a0:?}");
        assert!(a1[1].abs_diff(a0[1]) <= 1 && b1[2].abs_diff(b0[2]) <= 1, "only red changes");
        // Higher degrees run and stay finite.
        let mut s3 = S::new([0.0; 3], 0.3, [0.5; 3]);
        s3.sh = (0..45).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.05).collect();
        let c3 = centre(&scene_of(&[s3], 3), &from_pos_x);
        assert!(c3[3] == 255 && c3[0] > 0);
    });
}

#[test]
fn rendering_is_deterministic_and_the_sort_is_stable() {
    with_renderer(|r| {
        // A reproducible cloud with exactly coincident depths (a regular grid seen face on).
        let mut list = Vec::new();
        for i in 0..40 {
            for j in 0..40 {
                let c = [(i as f32) / 40.0, (j as f32) / 40.0, ((i * j) % 7) as f32 / 7.0];
                let mut s = S::new([(i as f32 - 20.0) * 0.05, (j as f32 - 20.0) * 0.05, 0.0], 0.04, c);
                s.opacity = 0.5;
                list.push(s);
            }
        }
        let scene = scene_of(&list, 0);
        let cam = camera_at([0.0; 3], 4.0);
        let mut o = opts(200, 200);
        o.deterministic = true;
        let a = render(r, &scene, &cam, &o);
        let b = render(r, &scene.clone(), &cam, &o);
        assert_eq!(a.image.hash(), b.image.hash());
        save_png("splat_grid", &a.image);
        // The CPU order itself: equal depths keep index order, nearest first.
        let sd = splat_data(&list, 0);
        let order = igv_render_wgpu::__splat_order(&sd, [0.0, 0.0, 1.0, -4.0], false);
        assert_eq!(order.len(), list.len());
        assert!(order.windows(2).all(|w| w[0] < w[1]), "ties go to the lower index");
        // Moving some splats nearer pulls them to the start of the order.
        let mut sd2 = sd.clone();
        sd2.positions[5][2] = 1.0;
        sd2.positions[900][2] = 2.0;
        let order = igv_render_wgpu::__splat_order(&sd2, [0.0, 0.0, 1.0, -4.0], false);
        assert_eq!(&order[..2], &[900, 5]);
    });
}

#[test]
fn splats_are_depth_tested_against_opaque_geometry() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 6.0);
        let o = opts(128, 128);
        let mut base = Scene::new("mesh");
        base.add_mesh(uv_sphere(1.0, 32, 64, [0.0; 3]), None);
        let only_mesh = render(r, &base, &cam, &o);
        let mut with = |z: f32| {
            let mut sc = base.clone();
            sc.add_splats(splat_data(&[S::new([0.0, 0.0, z], 0.3, [1.0, 0.0, 0.0])], 0));
            render(r, &sc, &cam, &o)
        };
        let behind = with(-2.0);
        assert_eq!(pixel(&behind.image, 64, 64), pixel(&only_mesh.image, 64, 64), "splat behind the sphere is hidden");
        let front = with(2.0);
        let (p, q) = (pixel(&front.image, 64, 64), pixel(&only_mesh.image, 64, 64));
        assert!(p[0] > q[0] + 40 && p[1] < q[1], "splat in front is visible: {p:?} vs {q:?}");
        save_png("splat_with_mesh", &front.image);
        assert!(front.meta.approximations.iter().any(|a| a.contains("tone mapped like other geometry")));
    });
}

#[test]
fn orthographic_camera_draws_the_same_blob() {
    with_renderer(|r| {
        let mut cam = camera_at([0.0; 3], 5.0);
        cam.projection = Projection::Orthographic { height: 4.0 };
        let sigma = 0.25f32;
        let scene = scene_of(&[S::new([0.4, 0.0, 0.0], sigma, [1.0; 3])], 0);
        let out = render(r, &scene, &cam, &opts(200, 200));
        save_png("splat_ortho", &out.image);
        let k = 200.0 / 4.0;
        let (c, m, _) = moments(&out.image);
        assert!((c[0] - (100.0 + 0.4 * k)).abs() < 0.8 && (c[1] - 100.0).abs() < 0.8, "{c:?}");
        let var = (sigma * k) * (sigma * k);
        assert!((m[0] / var - 1.0).abs() < 0.08 && (m[2] / var - 1.0).abs() < 0.08, "{m:?} vs {var}");
    });
}

/// 1M random splats: the CPU sort time and a frame time, printed (run with `--nocapture`).
#[test]
#[ignore = "large; run explicitly to measure the sort"]
fn million_splats_sort_timing() {
    with_renderer(|r| {
        let n = 1_000_000usize;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut sd = SplatData { name: "million".into(), sh_degree: 0, ..Default::default() };
        for _ in 0..n {
            sd.positions.push([rnd() * 4.0 - 2.0, rnd() * 4.0 - 2.0, rnd() * 4.0 - 2.0]);
            sd.scales.push([0.004, 0.004, 0.004]);
            sd.rotations.push([1.0, 0.0, 0.0, 0.0]);
            sd.opacities.push(0.3 + 0.5 * rnd());
            sd.colors.push([rnd(), rnd(), rnd()]);
        }
        let mut sc = Scene::new("million");
        sc.add_splats(sd);
        let mut cam = camera_at([0.0; 3], 8.0);
        let o = opts(1280, 720);
        let _ = render(r, &sc, &cam, &o);
        for step in 0..4 {
            cam.eye = [8.0 * (0.3 * step as f64).sin(), 0.0, 8.0 * (0.3 * step as f64).cos()];
            let out = render(r, &sc, &cam, &o);
            let (ms, n_sorted) = r.last_splat_sort();
            eprintln!("1M splats: frame {:.1} ms, sort+upload {ms:.1} ms for {n_sorted} splats", out.meta.frame_ms);
        }
        // The sort alone, on the same cloud: CPU (sort + collect) and GPU (blocking submit, average of 20).
        let sd = &sc.splats[0];
        let zrow = [0.0, 0.0, 1.0, -8.0];
        let t0 = std::time::Instant::now();
        let cpu = igv_render_wgpu::__splat_order(sd, zrow, false);
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        match r.__gpu_splat_order(sd, zrow, false, 20) {
            Some((gpu, gpu_ms)) => {
                eprintln!("1M splats sort alone: CPU {cpu_ms:.2} ms, GPU {gpu_ms:.2} ms, equal: {}", gpu == cpu)
            }
            None => eprintln!("1M splats sort alone: CPU {cpu_ms:.2} ms, GPU sort unavailable"),
        }
    });
}

/// Leaving off-screen splats out of the GPU sort changes no pixel: the CPU sort, which keeps them all, is the
/// reference. Splats of very different sizes surround the camera and overlap every edge of the picture.
#[test]
fn off_screen_culling_changes_no_pixel() {
    with_renderer(|r| {
        let mut rng = 7u32;
        let mut next = || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut sd = SplatData { name: "surround".into(), ..Default::default() };
        for _ in 0..4000 {
            sd.positions.push([next() * 8.0 - 4.0, next() * 8.0 - 4.0, next() * 8.0 - 4.0]);
            let size = 0.002 * 400f32.powf(next());
            sd.scales.push([size, size * next(), size * next()]);
            let q = [next() - 0.5, next() - 0.5, next() - 0.5, next() - 0.5];
            let len = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-3);
            sd.rotations.push(q.map(|v| v / len));
            sd.opacities.push(next());
            sd.colors.push([next(), next(), next()]);
        }
        let mut scene = Scene::new("surround");
        scene.add_splats(sd);
        // An instance transform that stretches unevenly.
        scene.instances[0].transform = glam::DMat4::from_scale(glam::DVec3::new(1.0, 1.7, 0.6))
            .mul_mat4(&glam::DMat4::from_rotation_x(0.5))
            .to_cols_array();
        scene.touch();
        for (eye, fov) in [([0.0, 0.0, 0.1], 100.0), ([1.0, 2.0, 5.0], 25.0), ([-3.0, 0.5, 0.0], 60.0)] {
            let camera = Camera { eye, projection: Projection::Perspective { fov_y_deg: fov }, ..Default::default() };
            let options = igv_scene::RenderOptions { width: 200, height: 120, ..Default::default() };
            r.set_splat_gpu_sort(false);
            let all = igv_scene::RenderBackend::render(r, &scene, &camera, &options).unwrap();
            r.set_splat_gpu_sort(true);
            let culled = igv_scene::RenderBackend::render(r, &scene, &camera, &options).unwrap();
            assert!(all.image.rgba8 == culled.image.rgba8, "eye {eye:?} fov {fov}");
        }
    });
}

/// Splats blend in sRGB values, as they do in training: a half-opaque white splat over black is mid grey (128), where
/// blending in linear light would give 188. The same holds over an opaque background and over nothing at all.
#[test]
fn splats_blend_in_display_values() {
    with_renderer(|r| {
        let mut scene = Scene::new("veil");
        scene.add_splats(SplatData {
            name: "veil".into(),
            positions: vec![[0.0; 3]],
            scales: vec![[0.5; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]],
            opacities: vec![0.5],
            colors: vec![[1.0; 3]],
            ..Default::default()
        });
        let camera = Camera { eye: [0.0, 0.0, 4.0], ..Default::default() };
        for (background, want) in [([0.0, 0.0, 0.0, 1.0], [128, 255]), ([0.0; 4], [255, 128])] {
            let options = igv_scene::RenderOptions { width: 65, height: 65, background, ..Default::default() };
            let img = igv_scene::RenderBackend::render(r, &scene, &camera, &options).unwrap().image;
            let p = &img.rgba8[(32 * 65 + 32) * 4..][..4];
            assert!(p[0].abs_diff(want[0]) <= 2 && p[3].abs_diff(want[1]) <= 2, "{background:?}: {p:?}");
        }
    });
}

/// A large set is drawn nearest first in slices, and what is opaque already hides the rest: a wall covers what is behind
/// it and nothing beside it, whichever way the splats are sorted.
#[test]
fn slices_hide_only_what_is_covered() {
    with_renderer(|r| {
        let mut list = Vec::new();
        // Ten layers of red on the left, then thirty of green everywhere.
        for layer in 0..40 {
            let red = layer < 10;
            for i in 0..60 {
                for j in 0..60 {
                    let x = (i as f32 - 30.0) * 0.1;
                    if red && x > 0.0 {
                        continue;
                    }
                    let pos = [x, (j as f32 - 30.0) * 0.1, -0.02 * layer as f32];
                    let mut s = S::new(pos, 0.06, if red { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] });
                    s.opacity = 0.8;
                    list.push(s);
                }
            }
        }
        assert!(list.len() > 100_000, "enough for slices");
        let scene = scene_of(&list, 0);
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = opts(320, 320);
        o.anti_aliasing = igv_scene::AntiAliasing::None;
        let gpu = render(r, &scene, &cam, &o).image;
        r.set_splat_gpu_sort(false);
        let cpu = render(r, &scene, &cam, &o).image;
        r.set_splat_gpu_sort(true);
        for img in [&gpu, &cpu] {
            for y in (100..220).step_by(7) {
                assert_eq!(pixel(img, 120, y)[..3], [255, 0, 0], "wall at {y}");
                assert_eq!(pixel(img, 200, y)[..3], [0, 255, 0], "beside it at {y}");
            }
        }
        let off = gpu.rgba8.iter().zip(&cpu.rgba8).map(|(a, b)| a.abs_diff(*b)).max();
        // The slices differ, as only the GPU leaves out what is off screen, so a pixel may close at another point:
        // less than one hundredth from the end.
        assert!(off <= Some(3), "GPU and CPU sort differ by {off:?}");
        save_png("splat_slices", &gpu);
    });
}

/// A burning wall turns into sparse embers and is itself again at the end; what is out of reach never changes.
#[test]
fn splats_burn_down_and_come_back() {
    with_renderer(|r| {
        let wall = (0..60).flat_map(|i| (0..60).map(move |j| [(i as f32 - 30.0) * 0.1, (j as f32 - 30.0) * 0.1, 0.0]));
        let scene = scene_of(&wall.map(|p| S::new(p, 0.08, [0.8, 0.8, 0.8])).collect::<Vec<_>>(), 0);
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = opts(200, 200);
        o.anti_aliasing = igv_scene::AntiAliasing::None;
        o.background = [0.0, 0.0, 0.0, 1.0];
        let mut at = |age: Option<f32>| {
            let burn = |age| igv_scene::Burn { at: [0.0; 3], up: [0.0, 1.0, 0.0], reach: 1.0, age };
            o.burns = age.map(burn).into_iter().collect();
            render(r, &scene, &cam, &o).image
        };
        let mean = |img: &igv_scene::Image| {
            let sum: u32 = (90..110)
                .flat_map(|y| (90..110).map(move |x| (x, y)))
                .map(|(x, y)| u32::from(pixel(img, x, y)[1]))
                .sum();
            sum / 400
        };
        let whole = at(None);
        let embers = at(Some(3.5));
        assert!(mean(&whole) > 180 && mean(&embers) < 60, "{} then {}", mean(&whole), mean(&embers));
        assert_eq!(pixel(&embers, 20, 100), pixel(&whole, 20, 100), "out of reach");
        let after = at(Some(igv_scene::Burn::DURATION));
        let off = whole.rgba8.iter().zip(&after.rgba8).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(off <= Some(1), "not itself again: {off:?}");
    });
}

/// Motion blur follows distance: a near splat smears as far as the camera makes it move, a far one stays.
#[test]
fn motion_blurs_near_splats_more_than_far_ones() {
    with_renderer(|r| {
        let near = S::new([-0.5, 0.0, 0.0], 0.05, [1.0, 1.0, 1.0]);
        let far = S::new([60.0, 0.0, -200.0], 1.5, [1.0, 1.0, 1.0]);
        let scene = scene_of(&[near, far], 0);
        let cam = camera_at([0.0; 3], 4.0);
        let mut o = opts(400, 200);
        o.anti_aliasing = igv_scene::AntiAliasing::None;
        o.background = [0.0, 0.0, 0.0, 1.0];
        let lit = |img: &Image, xs: std::ops::Range<u32>| {
            let on: Vec<u32> = xs.filter(|&x| pixel(img, x, 100)[1] > 40).collect();
            (on.first().copied().unwrap_or(0), on.len() as u32)
        };
        let sharp = render(r, &scene, &cam, &o).image;
        // The camera came 0.4 from the right, so things moved right; the shutter is open for half that time.
        let from = Camera { eye: [0.4, 0.0, 4.0], target: [0.4, 0.0, 0.0], ..cam };
        o.motion = Some(igv_scene::Motion { from, exposure: 0.5, readout: 0.0 });
        let blurred = render(r, &scene, &cam, &o).image;
        let (a, b) = (lit(&sharp, 0..200), lit(&blurred, 0..200));
        let (c, d) = (lit(&sharp, 200..400), lit(&blurred, 200..400));
        assert!(a.1 > 4 && c.1 > 2, "both are seen: {a:?} {c:?}");
        assert!(b.1 > a.1 + 4, "near: {a:?} then {b:?}");
        assert!(d.1.abs_diff(c.1) <= 1 && d.0.abs_diff(c.0) <= 1, "far: {c:?} then {d:?}");
        // At rest nothing is blurred.
        o.motion = Some(igv_scene::Motion { from: cam, exposure: 0.5, readout: 0.5 });
        let still = render(r, &scene, &cam, &o).image;
        let off = sharp.rgba8.iter().zip(&still.rgba8).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(off <= Some(1), "{off:?}");
    });
}

/// Frames of a sequence, equal in everything a cheap comparison would look at but not in content, are each drawn as
/// themselves, and a frame that comes round again is not uploaded again.
#[test]
fn a_sequence_that_loops_uploads_each_frame_once() {
    with_renderer(|r| {
        let camera = Camera { eye: [0.0, 0.0, 6.0], ..Default::default() };
        let options = opts(96, 96);
        // The order front to back differs from frame to frame, so an order kept from another frame would show.
        let frame = |k: usize| {
            let list: Vec<S> = (0..300)
                .map(|i| {
                    let z = ((i * 7 + k * 101) % 300) as f32 / 150.0 - 1.0;
                    let color = [(i % 3 == 0) as u8 as f32, (i % 3 == 1) as u8 as f32, (i % 3 == 2) as u8 as f32];
                    S::new([(i % 17) as f32 / 10.0 - 0.8, (i % 13) as f32 / 8.0 - 0.8, z], 0.12, color)
                })
                .collect();
            scene_of(&list, 0)
        };
        let frames: Vec<Scene> = (0..4).map(frame).collect();
        let first: Vec<Image> = frames.iter().map(|s| render(r, s, &camera, &options).image).collect();
        assert!(diff_pixels(&first[0], &first[1]) > 100, "the frames differ");
        let uploads = r.__splat_uploads();
        for _ in 0..2 {
            for (s, want) in frames.iter().zip(&first) {
                // As a load from memory does: another scene around the same data.
                assert_eq!(diff_pixels(&render(r, &s.clone(), &camera, &options).image, want), 0);
            }
        }
        assert_eq!(r.__splat_uploads(), uploads);
        // Data that is gone may be replaced by other data at the same address.
        drop(frames);
        for k in [2, 0, 3, 1] {
            assert_eq!(diff_pixels(&render(r, &frame(k), &camera, &options).image, &first[k]), 0, "frame {k}");
        }
    });
}
