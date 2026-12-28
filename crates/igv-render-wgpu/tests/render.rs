mod common;

use common::*;
use igv_scene::{
    AlphaMode, AntiAliasing, Camera, Instance, Light, LightKind, MeshData, PbrMaterial, PointData, PointSprites,
    RenderBackend, ScalarArray, ScalarLocation, Scene, Texture, ToneMapping,
};

const BG: [u8; 3] = [0, 0, 0];

#[test]
fn sphere_in_view_covers_pixels() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let out = render(r, &scene, &camera_at([0.0; 3], 5.0), &opts(256, 256));
        assert_eq!((out.image.width, out.image.height), (256, 256));
        let frac = coverage(&out.image, BG) as f32 / (256.0 * 256.0);
        eprintln!("sphere coverage {frac:.3}, adapter {}, {:.1} ms", out.meta.adapter, out.meta.frame_ms);
        // Disc radius ~ 0.76 * 128 px -> about 46% of the frame.
        assert!((0.38..0.55).contains(&frac), "coverage {frac}");
        assert!(out.meta.backend.starts_with("wgpu-"));
        assert!(!out.meta.approximations.is_empty());
        save_png("sphere_default", &out.image);
        // Default look is not blown out: the lit centre of a mid-grey sphere stays well below white.
        let c = pixel(&out.image, 128, 128);
        assert!(c[0] < 235 && c[0] > 90, "centre pixel {c:?}");
    });
}

#[test]
fn empty_scene_is_background_only() {
    with_renderer(|r| {
        let scene = Scene::new("empty");
        let mut o = opts(64, 48);
        o.background = [0.2, 0.2, 0.2, 1.0];
        let out = render(r, &scene, &Camera::default(), &o);
        let first = pixel(&out.image, 0, 0);
        // sRGB(0.2) = 0.4845 -> 124.
        assert!((i32::from(first[0]) - 124).abs() <= 1, "{first:?}");
        assert_eq!(first[3], 255);
        assert_eq!(coverage(&out.image, [first[0], first[1], first[2]]), 0);
    });
}

#[test]
fn deterministic_mode_gives_equal_hashes() {
    with_renderer(|r| {
        let mut scene = sphere_scene(1.0, [0.0; 3]);
        scene.add_mesh(plane(3.0, -1.0), None);
        let mut o = opts(200, 150);
        o.deterministic = true;
        o.shadows = true;
        o.ambient_occlusion = true;
        o.edges = true;
        o.grid = true;
        let cam = camera_at([0.0; 3], 6.0);
        let a = render(r, &scene, &cam, &o);
        let b = render(r, &scene, &cam, &o);
        assert_eq!(a.image.hash(), b.image.hash());
        // A cloned scene with the same revision re-uploads nothing and renders identically too.
        let c = render(r, &scene.clone(), &cam, &o);
        assert_eq!(a.image.hash(), c.image.hash());
    });
}

#[test]
fn camera_relative_precision_at_1e7() {
    with_renderer(|r| {
        let o = opts(256, 256);
        let near_origin = sphere_scene(1.0, [0.0; 3]);
        let far_origin = sphere_scene(1.0, [1.0e7, -2.0e7, 3.0e7]);
        let a = render(r, &near_origin, &camera_at([0.0; 3], 5.0), &o);
        let b = render(r, &far_origin, &camera_at([1.0e7, -2.0e7, 3.0e7], 5.0), &o);
        let (ca, cb) = (coverage(&a.image, BG) as f32, coverage(&b.image, BG) as f32);
        eprintln!("coverage origin {ca}, far {cb}");
        assert!((ca - cb).abs() / ca < 0.01, "{ca} vs {cb}");
        save_png("sphere_origin_1e7", &b.image);
        // Instance transforms with large translations are handled in f64 as well.
        let mut s = Scene::new("moved");
        s.add_mesh(uv_sphere(1.0, 32, 64, [0.0; 3]), None);
        s.instances[0].transform[12] = 1.0e7;
        let c = render(r, &s, &camera_at([1.0e7, 0.0, 0.0], 5.0), &o);
        assert!(((coverage(&c.image, BG) as f32) - ca).abs() / ca < 0.01);
    });
}

#[test]
fn overlays_and_options_change_the_image() {
    with_renderer(|r| {
        let mut scene = sphere_scene(1.0, [0.0; 3]);
        scene.add_mesh(plane(3.0, -1.0), None);
        let cam = Camera { eye: [3.0, 2.5, 5.0], target: [0.0; 3], ..Default::default() };
        let base_o = opts(320, 240);
        let base = render(r, &scene, &cam, &base_o);
        save_png("scene_base", &base.image);

        let mut o = base_o.clone();
        o.edges = true;
        o.edge_color = [1.0, 1.0, 0.0];
        let edges = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&base.image, &edges.image) > 200, "edges had no visible effect");
        // Edge colour (yellow: high R and G, low B) shows up.
        let yellowish =
            edges.image.rgba8.as_chunks::<4>().0.iter().filter(|p| p[0] > 200 && p[1] > 200 && p[2] < 120).count();
        assert!(yellowish > 50, "no yellow edge pixels: {yellowish}");
        save_png("scene_edges", &edges.image);

        let mut o = base_o.clone();
        o.grid = true;
        let grid = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&base.image, &grid.image) > 200, "grid had no visible effect");
        save_png("scene_grid", &grid.image);

        let mut o = base_o.clone();
        o.axes = true;
        let axes = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&base.image, &axes.image) > 100, "axes had no visible effect");
        save_png("scene_axes", &axes.image);

        let mut o = base_o.clone();
        o.shadows = true;
        let shadows = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&base.image, &shadows.image) > 100, "shadows had no visible effect");
        assert!(shadows.meta.approximations.iter().any(|a| a.contains("shadow map")));
        // The shadow darkens the floor: the shadowed render is darker overall.
        assert!(mean_luma(&shadows.image) < mean_luma(&base.image));
        save_png("scene_shadows", &shadows.image);

        let mut o = base_o.clone();
        o.ambient_occlusion = true;
        let ao = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&base.image, &ao.image) > 100, "AO had no visible effect");
        assert!(ao.meta.approximations.iter().any(|a| a.contains("ambient occlusion")));
        assert!(mean_luma(&ao.image) < mean_luma(&base.image));
        save_png("scene_ao", &ao.image);

        let mut o = base_o.clone();
        o.tone_mapping = ToneMapping::Khronos;
        o.exposure = 0.5;
        let kh = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&base.image, &kh.image) > 1000);

        let mut o = base_o.clone();
        o.override_color = Some([1.0, 0.0, 0.0]);
        o.override_metallic = Some(0.0);
        o.override_roughness = Some(0.3);
        let red = render(r, &scene, &cam, &o);
        let c = pixel(&red.image, 160, 120);
        assert!(c[0] > c[1] && c[0] > c[2], "override colour not applied: {c:?}");
    });
}

#[test]
fn points_lines_and_points_mode() {
    with_renderer(|r| {
        let empty = Scene::new("e");
        let cam = camera_at([0.0; 3], 6.0);
        let mut o = opts(200, 200);
        o.point_size = 6.0;
        let none = render(r, &empty, &cam, &o);

        let mut pts = Scene::new("points");
        pts.add_points(point_grid(10, 0.4));
        let p = render(r, &pts, &cam, &o);
        let cov = coverage(&p.image, BG);
        assert!(cov > 500, "points coverage {cov}");
        assert!(diff_pixels(&none.image, &p.image) > 500);
        save_png("points_grid", &p.image);
        // A bigger point size covers more pixels.
        let mut big = o.clone();
        big.point_size = 12.0;
        let pb = render(r, &pts, &cam, &big);
        assert!(coverage(&pb.image, BG) > cov);

        // Line segments.
        let mut lines = Scene::new("lines");
        let mut m = MeshData { name: "wire".into(), ..Default::default() };
        m.positions = vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];
        m.lines = vec![0, 1, 1, 2, 2, 3, 3, 0, 0, 2];
        lines.add_mesh(m, None);
        let l1 = render(r, &lines, &cam, &o);
        assert!(coverage(&l1.image, BG) > 200, "lines not drawn");
        let mut thick = o.clone();
        thick.line_width = 5.0;
        let l5 = render(r, &lines, &cam, &thick);
        assert!(coverage(&l5.image, BG) > coverage(&l1.image, BG) * 2, "line width has no effect");
        save_png("lines_wire", &l5.image);

        // points_mode draws mesh vertices instead of triangles.
        let sphere = sphere_scene(1.0, [0.0; 3]);
        let solid = render(r, &sphere, &cam, &o);
        let mut pm = o.clone();
        pm.points_mode = true;
        pm.point_size = 2.0;
        let dots = render(r, &sphere, &cam, &pm);
        assert!(coverage(&dots.image, BG) < coverage(&solid.image, BG));
        assert!(coverage(&dots.image, BG) > 100);
        save_png("sphere_points_mode", &dots.image);
    });
}

#[test]
fn lines_interpolate_point_fields_and_direct_colours() {
    with_renderer(|r| {
        let mut scene = Scene::new("line fields");
        scene.add_mesh(
            MeshData {
                positions: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, -0.55, 0.0], [1.0, -0.55, 0.0]],
                lines: vec![0, 1, 2, 3],
                line_color: Some([0.25; 3]),
                scalars: vec![
                    ScalarArray {
                        name: "pressure".into(),
                        location: ScalarLocation::Point,
                        components: 1,
                        values: vec![0.0, 1.0, f32::NAN, 0.5],
                        units: None,
                    },
                    ScalarArray {
                        name: "rgb".into(),
                        location: ScalarLocation::Point,
                        components: 3,
                        values: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        units: None,
                    },
                ],
                ..Default::default()
            },
            None,
        );
        let mut cam = camera_at([0.0; 3], 3.0);
        cam.projection = igv_scene::Projection::Orthographic { height: 2.5 };
        let mut plain_options = opts(160, 128);
        plain_options.line_width = 4.0;
        plain_options.tone_mapping = ToneMapping::None;
        let mut pressure_options = plain_options.clone();
        pressure_options.scalar_coloring = Some("pressure".into());
        pressure_options.colormap = "viridis".into();

        // The first draw starts with a fresh scalar buffer and line geometry.
        let mapped = render(r, &scene, &cam, &pressure_options);
        let left = pixel(&mapped.image, 36, 64);
        let middle = pixel(&mapped.image, 80, 64);
        let right = pixel(&mapped.image, 124, 64);
        assert!(left[2] > left[1] && right[1] > right[2] && right[0] > 100, "left {left:?}, right {right:?}");
        assert!(middle[2] > middle[0] && middle[1] > 100, "viridis at mid-range should be teal: {middle:?}");

        let plain = render(r, &scene, &cam, &plain_options);
        let fallback = pixel(&plain.image, 80, 92);
        assert!(fallback[0] > 60, "the second segment must be visible");
        assert_eq!(pixel(&mapped.image, 80, 92), fallback, "a segment with a missing value keeps its solid colour");
        assert_ne!(pixel(&plain.image, 80, 64), middle);

        let mut rgb_options = plain_options;
        rgb_options.scalar_coloring = Some("rgb".into());
        rgb_options.scalar_component = Some(-2);
        let direct = render(r, &scene, &cam, &rgb_options);
        let rgb = pixel(&direct.image, 80, 64);
        assert!(rgb[0] > 100 && rgb[1] < 25 && rgb[2] > 100, "red and blue should interpolate to purple: {rgb:?}");
    });
}

#[test]
fn scalar_colouring_point_and_cell_arrays() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let mut mesh = uv_sphere(1.0, 32, 64, [0.0; 3]);
        let ys: Vec<f32> = mesh.positions.iter().map(|p| p[1]).collect();
        mesh.scalars.push(ScalarArray {
            name: "height".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: ys,
            units: None,
        });
        let tris = mesh.indices.len() / 3;
        mesh.scalars.push(ScalarArray {
            name: "cell_id".into(),
            location: ScalarLocation::Cell,
            components: 1,
            values: (0..tris).map(|i| (i % 64) as f32).collect(),
            units: None,
        });
        let mut scene = Scene::new("scalars");
        scene.add_mesh(mesh, None);
        let o = opts(256, 256);
        let plain = render(r, &scene, &cam, &o);

        let mut so = o.clone();
        so.scalar_coloring = Some("height".into());
        so.colormap = "viridis".into();
        let coloured = render(r, &scene, &cam, &so);
        assert!(diff_pixels(&plain.image, &coloured.image) > 5000);
        // Top is yellow-ish (viridis high), bottom is purple-ish (viridis low).
        let top = pixel(&coloured.image, 128, 60);
        let bottom = pixel(&coloured.image, 128, 196);
        assert!(top[1] > bottom[1], "top {top:?} bottom {bottom:?}");
        assert!(bottom[2] > bottom[1], "bottom should be bluish/purple: {bottom:?}");
        save_png("scalar_point_viridis", &coloured.image);

        // Empty name = first array; explicit range and another colormap change the result.
        let mut first = so.clone();
        first.scalar_coloring = Some(String::new());
        let f = render(r, &scene, &cam, &first);
        assert_eq!(f.image.hash(), coloured.image.hash());
        let mut turbo = so.clone();
        turbo.colormap = "turbo".into();
        turbo.scalar_range = Some([-0.5, 0.5]);
        let t = render(r, &scene, &cam, &turbo);
        assert!(diff_pixels(&coloured.image, &t.image) > 5000);

        // Cell array.
        let mut co = o.clone();
        co.scalar_coloring = Some("cell_id".into());
        co.colormap = "inferno".into();
        co.scalar_bar = true;
        let cell = render(r, &scene, &cam, &co);
        assert!(diff_pixels(&plain.image, &cell.image) > 5000);
        save_png("scalar_cell_inferno_bar", &cell.image);

        let mut bad = o.clone();
        bad.scalar_coloring = Some("height".into());
        bad.colormap = "not-a-map".into();
        // As in F3D, an unusable colour map falls back to the default map and is reported, not fatal.
        let fallback = r.render(&scene, &cam, &bad).expect("falls back to the default colormap");
        assert!(fallback.meta.approximations.iter().any(|a| a.contains("not-a-map")));
    });
}

/// The scalar bar runs along the bottom (F3D layout) and offscreen frames carry its title and value labels, at the
/// anchors of the same `ScalarBarLayout` the window draws them from.
#[test]
fn scalar_bar_has_title_and_value_labels() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let mut mesh = uv_sphere(1.0, 32, 64, [0.0; 3]);
        let ys: Vec<f32> = mesh.positions.iter().map(|p| p[1]).collect();
        mesh.scalars.push(ScalarArray {
            name: "height".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: ys,
            units: None,
        });
        let mut scene = Scene::new("bar");
        scene.add_mesh(mesh, None);
        let (w, h) = (320u32, 200u32);
        for bg in [[0.2f32, 0.2, 0.2], [0.92, 0.92, 0.92]] {
            let mut o = opts(w, h);
            o.background = [bg[0], bg[1], bg[2], 1.0];
            o.anti_aliasing = AntiAliasing::None;
            o.scalar_coloring = Some("height".into());
            o.colormap = "viridis".into();
            let plain = render(r, &scene, &cam, &o);
            assert!(r.scalar_bar_layout(&scene, &o, w, h).is_none(), "no bar requested");
            o.scalar_bar = true;
            let bar = render(r, &scene, &cam, &o);
            let l = r.scalar_bar_layout(&scene, &o, w, h).expect("bar layout");
            assert_eq!(l.title.text, "height (Magnitude)");
            let ticks: Vec<&str> = l.ticks.iter().map(|t| t.text.as_str()).collect();
            assert_eq!(ticks, ["-1.00", "-0.333", "0.333", "1.00"]);
            let [x, y, bw, bh] = l.rect.map(|v| v as u32);
            // Gradient low to high, left to right (viridis: purple to yellow).
            let (lo, hi) = (pixel(&bar.image, x + 2, y + bh / 2), pixel(&bar.image, x + bw - 3, y + bh / 2));
            assert!(lo[2] > lo[1] && hi[1] > hi[2], "gradient {lo:?} .. {hi:?}");
            // Only the bar and its text band change; the band holds glyphs in the font colour and dark outlines.
            let band_top = (l.title.baseline - l.cap_height()) as u32 - 2;
            let tick_top = (l.ticks[0].baseline - l.cap_height()) as u32;
            let (mut ink, mut outline, mut outside) = (0, 0, 0);
            let mut near_tick = [0; 4];
            for py in 0..h {
                for px in 0..w {
                    let (a, b) = (pixel(&plain.image, px, py), pixel(&bar.image, px, py));
                    if a == b {
                        continue;
                    }
                    if py < band_top {
                        outside += 1;
                    }
                    if py + 1 >= y {
                        continue;
                    }
                    if b[0] > 230 && b[1] > 230 && b[2] > 230 {
                        ink += 1;
                        if py >= tick_top {
                            for (i, t) in l.ticks.iter().enumerate() {
                                if (px as f32 - t.x).abs() < 30.0 {
                                    near_tick[i] += 1;
                                }
                            }
                        }
                    } else if b[0] < 40 && b[1] < 40 && b[2] < 40 {
                        outline += 1;
                    }
                }
            }
            assert_eq!(outside, 0, "pixels changed above the scalar bar text");
            assert!(ink > 200 && outline > ink, "background {bg:?}: ink {ink}, outline {outline}");
            assert!(near_tick.iter().all(|n| *n > 15), "every value label is drawn: {near_tick:?}");
            save_png(&format!("scalar_bar_labels_{}", (bg[0] * 100.0) as u32), &bar.image);
        }
    });
}

#[test]
fn anti_aliasing_modes_keep_dimensions_and_smooth_edges() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let mut imgs = Vec::new();
        for aa in [AntiAliasing::None, AntiAliasing::Fxaa, AntiAliasing::Ssaa, AntiAliasing::Taa] {
            let mut o = opts(201, 133);
            o.anti_aliasing = aa;
            let out = render(r, &scene, &cam, &o);
            assert_eq!((out.image.width, out.image.height), (201, 133), "{aa:?}");
            assert_eq!(out.image.rgba8.len(), 201 * 133 * 4);
            if aa == AntiAliasing::Ssaa {
                assert_eq!(out.meta.samples, 4);
            }
            if aa == AntiAliasing::Taa {
                assert_eq!(out.meta.samples, 8);
                assert!(out.meta.approximations.iter().any(|a| a.contains("TAA")));
            }
            save_png(&format!("aa_{aa:?}"), &out.image);
            imgs.push(out.image);
        }
        assert!(diff_pixels(&imgs[0], &imgs[1]) > 50, "FXAA changed nothing");
        assert!(diff_pixels(&imgs[0], &imgs[2]) > 50, "SSAA changed nothing");
        assert!(diff_pixels(&imgs[0], &imgs[3]) > 50, "TAA changed nothing");
        // Anti-aliased edges contain more distinct grey levels than the aliased one.
        let levels = |img: &igv_scene::Image| {
            let mut s = std::collections::BTreeSet::new();
            for p in img.rgba8.as_chunks::<4>().0 {
                s.insert(p[0]);
            }
            s.len()
        };
        assert!(levels(&imgs[2]) >= levels(&imgs[0]));
        assert!(levels(&imgs[3]) >= levels(&imgs[0]));
        // TAA + stochastic blending produces smoother translucency than stochastic alone.
        let mut o_stoch = opts(128, 128);
        o_stoch.opacity = Some(0.5);
        o_stoch.blending = igv_scene::BlendingMode::Stochastic;
        o_stoch.anti_aliasing = AntiAliasing::None;
        let raw = render(r, &scene, &cam, &o_stoch).image;
        o_stoch.anti_aliasing = AntiAliasing::Taa;
        let taa = render(r, &scene, &cam, &o_stoch).image;
        assert!(diff_pixels(&raw, &taa) > 200, "TAA smooths stochastic transparency");
    });
}

fn write_test_hdri(path: &str) {
    let (w, h) = (128usize, 64usize);
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = y as f32 / h as f32;
            let u = x as f32 / w as f32;
            let sky = [0.2 + 0.8 * (1.0 - v), 0.35 + 0.6 * (1.0 - v), 0.8 * (1.0 - v) + 0.1];
            let mut c = if v < 0.5 { sky } else { [0.15, 0.1, 0.05] };
            // A bright sun.
            if (u - 0.3).abs() < 0.03 && (v - 0.25).abs() < 0.06 {
                c = [40.0, 36.0, 28.0];
            }
            px.push(image::Rgb(c));
        }
    }
    let _ = std::fs::create_dir_all(out_dir());
    let file = std::fs::File::create(path).unwrap();
    image::codecs::hdr::HdrEncoder::new(std::io::BufWriter::new(file)).encode(&px, w, h).unwrap();
}

#[test]
fn metallic_sphere_with_hdri_is_not_black() {
    with_renderer(|r| {
        let hdri = format!("{}/test_env.hdr", out_dir());
        write_test_hdri(&hdri);
        let mut scene = Scene::new("metal");
        scene.materials.push(PbrMaterial {
            base_color: [0.95, 0.8, 0.5, 1.0],
            metallic: 1.0,
            roughness: 0.25,
            ..Default::default()
        });
        scene.add_mesh(uv_sphere(1.0, 48, 96, [0.0; 3]), Some(0));
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = opts(256, 256);
        // Without an HDRI the neutral gradient environment already keeps metals from going black.
        let no_hdri = render(r, &scene, &cam, &o);
        let centre = pixel(&no_hdri.image, 128, 128);
        assert!(u32::from(centre[0]) + u32::from(centre[1]) + u32::from(centre[2]) > 90, "gradient env: {centre:?}");
        save_png("metal_gradient_env", &no_hdri.image);

        o.hdri_file = Some(hdri.clone());
        o.hdri_skybox = true;
        let out = render(r, &scene, &cam, &o);
        let disc: Vec<[u8; 4]> = (0..256u32)
            .flat_map(|y| (0..256u32).map(move |x| (x, y)))
            .filter(|(x, y)| {
                let (dx, dy) = (*x as f32 - 128.0, *y as f32 - 128.0);
                dx * dx + dy * dy < 60.0 * 60.0
            })
            .map(|(x, y)| pixel(&out.image, x, y))
            .collect();
        let mean: f32 = disc.iter().map(|p| (f32::from(p[0]) + f32::from(p[1]) + f32::from(p[2])) / 3.0).sum::<f32>()
            / disc.len() as f32;
        eprintln!("metal+hdri mean disc brightness {mean:.1}");
        assert!(mean > 40.0, "metallic sphere is too dark: {mean}");
        // The skybox replaces the plain background.
        let corner = pixel(&out.image, 2, 2);
        assert!(u32::from(corner[0]) + u32::from(corner[1]) + u32::from(corner[2]) > 30, "skybox missing: {corner:?}");
        assert!(out.meta.approximations.iter().any(|a| a.contains("image-based lighting")));
        save_png("metal_hdri_skybox", &out.image);

        // Cached the second time: identical result.
        let again = render(r, &scene, &cam, &o);
        assert_eq!(out.image.hash(), again.image.hash());

        // Missing HDRI is an error, not a panic.
        let mut bad = o.clone();
        bad.hdri_file = Some(format!("{}/does-not-exist.hdr", out_dir()));
        assert!(r.render(&scene, &cam, &bad).is_err());
    });
}

#[test]
fn translucency_uses_weighted_oit() {
    with_renderer(|r| {
        let mut scene = Scene::new("glass");
        scene.materials.push(PbrMaterial {
            base_color: [1.0, 0.2, 0.2, 0.4],
            alpha_mode: AlphaMode::Blend,
            ..Default::default()
        });
        scene.materials.push(matte([0.2, 0.4, 1.0, 1.0]));
        scene.add_mesh(uv_sphere(1.0, 32, 64, [0.0; 3]), Some(0));
        let mut back = uv_sphere(0.5, 32, 64, [0.0; 3]);
        back.name = "inner".into();
        scene.add_mesh(back, Some(1));
        let cam = camera_at([0.0; 3], 5.0);
        let o = opts(256, 256);
        let out = render(r, &scene, &cam, &o);
        assert!(out.meta.approximations.iter().any(|a| a == "weighted blended OIT"));
        save_png("oit_glass", &out.image);
        // Inner blue sphere still visible through the translucent shell.
        let c = pixel(&out.image, 128, 128);
        assert!(c[2] > 40, "inner sphere hidden: {c:?}");
        // The shell outside the inner sphere is tinted red over the black background.
        let shell = pixel(&out.image, 128 + 70, 128);
        assert!(shell[0] > 15, "translucent shell missing: {shell:?}");

        // Global opacity makes an opaque scene translucent.
        let mut op = scene.clone();
        op.materials[0].alpha_mode = AlphaMode::Opaque;
        op.touch();
        let mut oo = o.clone();
        oo.opacity = Some(0.5);
        let t = render(r, &op, &cam, &oo);
        assert!(t.meta.approximations.iter().any(|a| a == "weighted blended OIT"));
        save_png("oit_global_opacity", &t.image);
    });
}

fn checker(size: u32, srgb: bool) -> Texture {
    let mut rgba8 = Vec::new();
    for y in 0..size {
        for x in 0..size {
            let on = ((x / 8) + (y / 8)) % 2 == 0;
            let v = if on { 230 } else { 30 };
            rgba8.extend_from_slice(&[v, if on { 200 } else { 60 }, 40, 255]);
        }
    }
    Texture { name: "checker".into(), width: size, height: size, srgb, rgba8 }
}

#[test]
fn textures_normal_maps_alpha_mask_and_lights() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let o = opts(256, 256);
        // Base colour texture.
        let mut scene = Scene::new("textured");
        scene.textures.push(checker(64, true));
        scene.materials.push(PbrMaterial { base_color_texture: Some(0), ..Default::default() });
        scene.add_mesh(uv_sphere(1.0, 48, 96, [0.0; 3]), Some(0));
        let tex = render(r, &scene, &cam, &o);
        save_png("textured_checker", &tex.image);
        let plain = render(r, &sphere_scene(1.0, [0.0; 3]), &cam, &o);
        assert!(diff_pixels(&plain.image, &tex.image) > 5000);

        // Normal map with derivative-based and data tangents.
        let mut nm = Texture { name: "bumps".into(), width: 32, height: 32, srgb: false, rgba8: Vec::new() };
        for y in 0..32u32 {
            for x in 0..32u32 {
                let k = f32::from(((x / 4 + y / 4) % 2) as u8);
                let n = glam::Vec3::new((k - 0.5) * 1.2, 0.0, 1.0).normalize();
                nm.rgba8.extend_from_slice(&[
                    ((n.x * 0.5 + 0.5) * 255.0) as u8,
                    ((n.y * 0.5 + 0.5) * 255.0) as u8,
                    ((n.z * 0.5 + 0.5) * 255.0) as u8,
                    255,
                ]);
            }
        }
        for with_tangents in [true, false] {
            let mut s = Scene::new("normal-mapped");
            s.textures.push(nm.clone());
            s.materials.push(PbrMaterial { normal_texture: Some(0), normal_scale: 1.0, ..Default::default() });
            let mut m = uv_sphere(1.0, 48, 96, [0.0; 3]);
            if !with_tangents {
                m.tangents = None;
            }
            s.add_mesh(m, Some(0));
            let out = render(r, &s, &cam, &o);
            assert!(
                diff_pixels(&plain.image, &out.image) > 3000,
                "normal map had no effect (tangents={with_tangents})"
            );
            save_png(if with_tangents { "normal_map_tangents" } else { "normal_map_derivatives" }, &out.image);
        }

        // Alpha mask cuts holes: the checker alpha channel is 0 on half the squares.
        let mut masked = Scene::new("masked");
        let mut t = checker(64, true);
        for p in t.rgba8.as_chunks_mut::<4>().0 {
            p[3] = if p[0] > 100 { 255 } else { 0 };
        }
        masked.textures.push(t);
        masked.materials.push(PbrMaterial {
            base_color_texture: Some(0),
            alpha_mode: AlphaMode::Mask,
            alpha_cutoff: 0.5,
            double_sided: false,
            ..Default::default()
        });
        masked.add_mesh(uv_sphere(1.0, 48, 96, [0.0; 3]), Some(0));
        let m = render(r, &masked, &cam, &o);
        save_png("alpha_mask", &m.image);
        let (cm, ct) = (coverage(&m.image, BG), coverage(&tex.image, BG));
        assert!(cm < ct * 8 / 10, "alpha mask did not cut holes: masked {cm} vs textured {ct}");

        // Scene lights replace the light kit; a light from the right lights the right half.
        let mut lit = sphere_scene(1.0, [0.0; 3]);
        lit.lights.push(Light {
            kind: LightKind::Directional,
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            position: [0.0; 3],
            direction: [-1.0, 0.0, -0.3],
            cone: 0.0,
        });
        let mut dark_env = o.clone();
        dark_env.hdri_ambient = true;
        let l = render(r, &lit, &cam, &dark_env);
        let right = pixel(&l.image, 128 + 55, 128);
        let left = pixel(&l.image, 128 - 55, 128);
        assert!(right[0] > left[0], "right {right:?} left {left:?}");
        save_png("scene_light_right", &l.image);

        // Point and spot lights render without error and light the sphere.
        let mut pl = sphere_scene(1.0, [0.0; 3]);
        pl.lights.push(Light {
            kind: LightKind::Point,
            color: [1.0, 0.9, 0.8],
            intensity: 40.0,
            position: [2.0, 2.0, 3.0],
            direction: [0.0; 3],
            cone: 0.0,
        });
        pl.lights.push(Light {
            kind: LightKind::Spot,
            color: [0.5, 0.5, 1.0],
            intensity: 60.0,
            position: [-2.0, 1.0, 3.0],
            direction: [0.6, -0.2, -1.0],
            cone: 0.6,
        });
        let p = render(r, &pl, &cam, &o);
        assert!(coverage(&p.image, BG) > 5000);
        save_png("point_spot_lights", &p.image);
    });
}

#[test]
fn orthographic_and_instancing() {
    with_renderer(|r| {
        let mut scene = Scene::new("instanced");
        let mi = {
            scene.meshes.push(uv_sphere(0.4, 24, 48, [0.0; 3]).into());
            scene.meshes.len() - 1
        };
        scene.materials.push(matte([0.9, 0.3, 0.2, 1.0]));
        for k in 0..5 {
            let mut t = glam::DMat4::from_translation(glam::DVec3::new(k as f64 - 2.0, 0.0, 0.0));
            t.w_axis.y = 0.2 * k as f64;
            scene.instances.push(Instance {
                name: format!("i{k}"),
                geometry: igv_scene::Geometry::Mesh(mi),
                material: Some(0),
                transform: t.to_cols_array(),
                visible: k != 3,
                source_id: k,
            });
        }
        scene.touch();
        let cam = Camera {
            projection: igv_scene::Projection::Orthographic { height: 3.0 },
            eye: [0.0, 0.0, 10.0],
            ..Default::default()
        };
        let mut o = opts(320, 120);
        o.anti_aliasing = AntiAliasing::None;
        let out = render(r, &scene, &cam, &o);
        let cov = coverage(&out.image, BG);
        // 4 visible spheres of radius 0.4 at 40 px / unit.
        let expected = 4.0 * std::f32::consts::PI * 16.0 * 16.0;
        assert!((cov as f32 - expected).abs() / expected < 0.25, "coverage {cov}, expected ~{expected}");
        save_png("ortho_instances", &out.image);
    });
}

#[test]
fn scene_bounds_cache_follows_scene_changes() {
    with_renderer(|r| {
        let mut scene = sphere_scene(1.0, [0.0; 3]);
        let original = r.scene_bounds(&scene);
        assert_eq!(original, scene.bounds());
        assert_eq!(r.scene_bounds(&scene.clone()), original);

        scene.instances[0].visible = false;
        scene.touch();
        assert!(r.scene_bounds(&scene).is_empty());

        scene.instances[0].visible = true;
        scene.instances[0].transform[12] = 10.0;
        scene.touch();
        let moved = r.scene_bounds(&scene);
        assert_eq!(moved, scene.bounds());
        assert!(moved.min[0] > original.max[0]);
        assert_eq!(r.scene_bounds(&Scene::new("replacement")), igv_scene::Aabb::EMPTY);
    });
}

#[test]
fn render_to_view_supports_swapchain_formats() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let o = opts(64, 64);
        let reference = render(r, &scene, &cam, &o);
        // Each format is also rendered through an identity final shader, which must not change the pixels.
        let mut o_id = o.clone();
        o_id.final_shader = Some("vec4 pixel(vec2 uv) { return texture(source, uv); }".into());
        for (format, with_shader) in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        ]
        .into_iter()
        .flat_map(|f| [(f, false), (f, true)])
        {
            let o = if with_shader { &o_id } else { &o };
            let dev = r.device().clone();
            let q = r.queue().clone();
            let tex = dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("swapchain stand-in"),
                size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let meta = r.render_to_view(&scene, &cam, o, &view, format, 64, 64).expect("render_to_view");
            assert!(meta.frame_ms >= 0.0);
            let buf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256 * 64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = dev.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(64),
                    },
                },
                wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
            );
            q.submit([enc.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
            dev.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
            let data = buf.slice(..).get_mapped_range();
            let bgra = matches!(format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
            let i = (32 * 256 + 32 * 4) as usize;
            let (rr, bb) = if bgra { (data[i + 2], data[i]) } else { (data[i], data[i + 2]) };
            let c = pixel(&reference.image, 32, 32);
            let tol = 6i32;
            assert!(
                (i32::from(rr) - i32::from(c[0])).abs() <= tol && (i32::from(bb) - i32::from(c[2])).abs() <= tol,
                "{format:?} (final shader {with_shader}): got r={rr} b={bb}, reference {c:?}"
            );
        }
        // Unsupported formats are an error.
        let dev = r.device().clone();
        let tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let v = tex.create_view(&Default::default());
        assert!(r.render_to_view(&scene, &cam, &o, &v, wgpu::TextureFormat::Rgba16Float, 8, 8).is_err());
    });
}

#[test]
fn scene_changes_are_picked_up_via_revision() {
    with_renderer(|r| {
        let mut scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let o = opts(128, 128);
        let a = render(r, &scene, &cam, &o);
        std::sync::Arc::make_mut(&mut scene.meshes[0]).positions.iter_mut().for_each(|p| {
            p[0] *= 0.5;
            p[1] *= 0.5;
            p[2] *= 0.5;
        });
        scene.touch();
        let b = render(r, &scene, &cam, &o);
        assert!(coverage(&b.image, BG) < coverage(&a.image, BG) * 6 / 10);
        // Hiding the only instance gives an empty frame.
        scene.instances[0].visible = false;
        let c = render(r, &scene, &cam, &o);
        assert_eq!(coverage(&c.image, BG), 0);
    });
}

#[test]
fn all_pipelines_validate() {
    with_renderer(|r| {
        r.prepare_pipelines(wgpu::TextureFormat::Bgra8UnormSrgb).expect("pipelines");
        r.prepare_pipelines(wgpu::TextureFormat::Rgba8Unorm).expect("pipelines");
    });
}

/// Run with `cargo test -p igv-render-wgpu --release -- --ignored --nocapture`.
#[test]
#[ignore = "slow: builds and renders a 10M triangle sphere"]
fn ten_million_triangles_render() {
    with_renderer(|r| {
        let mut scene = Scene::new("10M");
        scene.add_mesh(uv_sphere(1.0, 1581, 3162, [0.0; 3]), None);
        let tris = scene.meshes[0].triangle_count();
        assert!(tris >= 9_900_000, "{tris}");
        let t = std::time::Instant::now();
        let o = opts(1920, 1080);
        let first = render(r, &scene, &camera_at([0.0; 3], 5.0), &o);
        eprintln!("10M triangles: first frame {:.0} ms (upload included)", t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let again = render(r, &scene, &camera_at([0.0; 3], 5.0), &o);
        eprintln!("10M triangles: steady frame {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        assert_eq!(first.image.hash(), again.image.hash());
        assert!(coverage(&first.image, BG) > 100_000);
    });
}

/// Mean absolute per-channel difference over pixels that are covered in either image.
fn covered_diff(a: &igv_scene::Image, b: &igv_scene::Image) -> f32 {
    let (mut sum, mut n) = (0.0f32, 0usize);
    for (p, q) in a.rgba8.as_chunks::<4>().0.iter().zip(b.rgba8.as_chunks::<4>().0) {
        if p[..3] != BG && p[..3] != [0, 0, 0] || q[..3] != BG && q[..3] != [0, 0, 0] {
            sum += (0..3).map(|i| (f32::from(p[i]) - f32::from(q[i])).abs()).sum::<f32>() / 3.0;
            n += 1;
        }
    }
    sum / n.max(1) as f32
}

#[test]
fn meshes_without_normals_are_flat_shaded_from_screen_derivatives() {
    with_renderer(|r| {
        // The same cube three ways: explicit flat normals (reference), no normals at all, and smoothed normals.
        let reference = cube(1.0);
        let mut none = cube(1.0);
        none.normals = None;
        // A shared-corner cube (8 vertices) cannot carry flat normals; smoothing averages the three faces meeting
        // at each corner and rounds the cube off, while no normals at all must still give crisp faces.
        let corners: Vec<[f32; 3]> =
            (0..8).map(|i| [(i & 1) as f32 - 0.5, ((i >> 1) & 1) as f32 - 0.5, ((i >> 2) & 1) as f32 - 0.5]).collect();
        let mut shared = MeshData { name: "shared".into(), positions: corners, ..Default::default() };
        for t in &reference
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                // Map each reference corner back to its shared-corner index through its position.
                let key = |i: u32| {
                    let p = reference.positions[i as usize];
                    ((p[0] > 0.0) as u32) | (((p[1] > 0.0) as u32) << 1) | (((p[2] > 0.0) as u32) << 2)
                };
                [key(t[0]), key(t[1]), key(t[2])]
            })
            .collect::<Vec<_>>()
        {
            shared.indices.extend_from_slice(t);
        }
        let mut shared_smooth = shared.clone();
        shared_smooth.compute_normals();
        let mut shared_none = shared.clone();
        shared_none.normals = None;
        assert!(shared_none.normals.is_none() && shared_smooth.normals.is_some());

        let cam =
            igv_scene::Camera { eye: [2.2, 1.8, 2.6], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
        let o = opts(160, 160);
        let mut draw = |m: &MeshData| {
            let mut s = Scene::new("cube");
            s.add_mesh(m.clone(), None);
            render(r, &s, &cam, &o).image
        };
        let img_ref = draw(&reference);
        let img_none = draw(&none);
        let img_shared_none = draw(&shared_none);
        let img_shared_smooth = draw(&shared_smooth);
        save_png("normals_none_cube", &img_none);
        save_png("normals_none_shared_cube", &img_shared_none);
        save_png("normals_smooth_shared_cube", &img_shared_smooth);

        assert!(coverage(&img_none, BG) > 160 * 160 / 8, "cube is visible without normals");
        // Derivative normals equal the true face normals, so the image matches the explicit-normal reference.
        let d = covered_diff(&img_ref, &img_none);
        assert!(d < 2.0, "flat shading without normals should match explicit flat normals, mean diff {d}");
        // A shared-corner cube without normals is still crisp flat shading (same look)...
        let d_shared = covered_diff(&img_ref, &img_shared_none);
        assert!(d_shared < 2.0, "shared-corner cube without normals, mean diff {d_shared}");
        // ...whereas smoothing its corner normals visibly rounds the faces off.
        let d_smooth = covered_diff(&img_ref, &img_shared_smooth);
        assert!(
            d_smooth > 6.0 * d_shared.max(0.2),
            "smoothed cube must differ clearly (smooth {d_smooth}, none {d_shared})"
        );
    });
}

fn blue_quad_scene(unlit: bool) -> Scene {
    let mut s = Scene::new("unlit");
    let mesh = MeshData {
        name: "quad".into(),
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    };
    s.materials.push(PbrMaterial { base_color: [0.0, 0.0, 1.0, 1.0], unlit, ..matte([0.0, 0.0, 1.0, 1.0]) });
    s.add_mesh(mesh, Some(0));
    // The only light travels +Z, i.e. it hits the back of the quad that faces the camera.
    s.lights.push(Light {
        kind: LightKind::Directional,
        color: [1.0; 3],
        intensity: 3.0,
        position: [0.0; 3],
        direction: [0.0, 0.0, 1.0],
        cone: 0.0,
    });
    s
}

#[test]
fn unlit_material_renders_plain_saturated_colour() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 4.0);
        let mut o = opts(128, 128);
        o.anti_aliasing = AntiAliasing::None;
        o.tone_mapping = ToneMapping::None;
        let u = render(r, &blue_quad_scene(true), &cam, &o);
        let c = pixel(&u.image, 64, 64);
        assert!(c[2] == 255 && c[0] < 40 && c[1] < 40, "unlit centre {c:?}");
        assert!(u.meta.approximations.iter().any(|a| a.contains("unlit")));
        save_png("unlit_blue", &u.image);
        let l = render(r, &blue_quad_scene(false), &cam, &o);
        save_png("lit_blue", &l.image);
        assert_ne!(c, pixel(&l.image, 64, 64), "lit and unlit must differ");
        o.tone_mapping = ToneMapping::Aces;
        let ua = render(r, &blue_quad_scene(true), &cam, &o);
        let la = render(r, &blue_quad_scene(false), &cam, &o);
        save_png("unlit_blue_aces", &ua.image);
        assert_ne!(pixel(&ua.image, 64, 64), pixel(&la.image, 64, 64));
    });
}

/// Unlit quad textured with a left-red / right-green split; `xf` is its `KHR_texture_transform`.
fn split_texture_quad(xf: Option<igv_scene::UvTransform>) -> Scene {
    let mut s = Scene::new("uv-transform");
    let mut t = Texture { name: "split".into(), width: 8, height: 8, srgb: false, rgba8: Vec::new() };
    for _y in 0..8 {
        for x in 0..8 {
            t.rgba8.extend_from_slice(if x < 4 { &[255, 0, 0, 255] } else { &[0, 255, 0, 255] });
        }
    }
    s.textures.push(t);
    let mut m = PbrMaterial { base_color_texture: Some(0), unlit: true, ..Default::default() };
    m.uv_transforms.base_color = xf;
    s.materials.push(m);
    let mesh = MeshData {
        name: "quad".into(),
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    };
    s.add_mesh(mesh, Some(0));
    s
}

#[test]
fn khr_texture_transform_remaps_uvs() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 4.0);
        let mut o = opts(128, 128);
        o.anti_aliasing = AntiAliasing::None;
        o.tone_mapping = ToneMapping::None;
        let plain = render(r, &split_texture_quad(None), &cam, &o);
        let (l, rt) = (pixel(&plain.image, 40, 64), pixel(&plain.image, 88, 64));
        assert!(l[0] > 200 && l[1] < 40, "plain left should be red {l:?}");
        assert!(rt[1] > 200 && rt[0] < 40, "plain right should be green {rt:?}");
        // u' = 0.5 u + 0.5 samples only the green half.
        let xf = igv_scene::UvTransform { offset: [0.5, 0.0], rotation: 0.0, scale: [0.5, 1.0] };
        let out = render(r, &split_texture_quad(Some(xf)), &cam, &o);
        save_png("uv_transform_offset_scale", &out.image);
        let (l, rt) = (pixel(&out.image, 40, 64), pixel(&out.image, 88, 64));
        assert!(l[1] > 200 && l[0] < 40, "transformed left should be green {l:?}");
        assert!(rt[1] > 200 && rt[0] < 40, "transformed right should be green {rt:?}");
    });
}

/// Bounding box (min_x, min_y, max_x, max_y) of non-background pixels.
fn extent(img: &igv_scene::Image) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for y in 0..img.height {
        for x in 0..img.width {
            if pixel(img, x, y)[..3].iter().any(|&c| c > 12) {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    (x0, y0, x1, y1)
}

/// `point_history` draws the sweeps up to the time shown, without uploading the points again.
#[test]
fn sweeps_play_one_by_one() {
    let mut s = Scene::new("sweeps");
    s.add_points(PointData {
        name: "p".into(),
        positions: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        colors: Some(vec![[1.0; 4]; 2]),
        sweeps: vec![igv_scene::Sweep { time: 0.0, start: 0 }, igv_scene::Sweep { time: 1.0, start: 1 }],
        ..Default::default()
    });
    s.nodes.push(Default::default());
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 6.0);
        let mut o = opts(200, 100);
        o.point_size = 12.0;
        o.anti_aliasing = AntiAliasing::None;
        for (time, history, want) in [
            (0.0, None, [true, true]),
            (0.0, Some(0.0), [true, false]),
            (0.9, Some(0.0), [true, false]),
            (1.0, Some(0.0), [false, true]),
            (1.0, Some(1.0), [true, true]),
            (-5.0, Some(0.0), [true, false]),
        ] {
            s.evaluate_animation(&[], time);
            o.point_history = history;
            let img = render(r, &s, &cam, &o).image;
            let mut lit = [false; 2];
            for y in 0..100 {
                for x in 0..200 {
                    lit[(x / 100) as usize] |= pixel(&img, x, y)[0] > 200;
                }
            }
            assert_eq!(lit, want, "at {time} s, history {history:?}");
        }
    });
}

/// Big clouds draw the depth of some points first; points of sweeps that are not shown must not hide the others there.
#[test]
fn hidden_sweeps_hide_nothing() {
    const SIDE: usize = 350;
    let grid =
        |z: f32| (0..SIDE * SIDE).map(move |i| [(i % SIDE) as f32 / 175.0 - 1.0, (i / SIDE) as f32 / 175.0 - 1.0, z]);
    let n = SIDE * SIDE;
    let mut s = Scene::new("sweeps");
    s.add_points(PointData {
        name: "p".into(),
        // A red sheet in front of a green one.
        positions: grid(0.5).chain(grid(0.0)).collect(),
        colors: Some([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]].into_iter().flat_map(|c| vec![c; n]).collect()),
        sweeps: vec![igv_scene::Sweep { time: 0.0, start: 0 }, igv_scene::Sweep { time: 1.0, start: n }],
        ..Default::default()
    });
    s.nodes.push(Default::default());
    with_renderer(|r| {
        let cam = Camera { eye: [0.0, 0.0, 5.0], target: [0.0; 3], up: [0.0, 1.0, 0.0], ..Default::default() };
        let mut o = opts(200, 200);
        o.point_size = 12.0;
        for (time, history, channel) in [(0.0, 0.0, 0), (1.0, 0.0, 1), (1.0, 9.0, 0)] {
            s.evaluate_animation(&[], time);
            o.point_history = Some(history);
            let p = pixel(&render(r, &s, &cam, &o).image, 100, 100);
            assert!(p[channel] > 200 && p[1 - channel] < 60, "at {time}, last {history} s: {p:?}");
        }
    });
}

#[test]
fn point_sprite_shapes() {
    with_renderer(|r| {
        let mut scene = Scene::new("one point");
        scene.add_points(PointData {
            name: "p".into(),
            positions: vec![[0.0, 0.0, 0.0]],
            colors: Some(vec![[1.0, 1.0, 1.0, 1.0]]),
            ..Default::default()
        });
        let cam = camera_at([0.0; 3], 6.0);
        let lit = |img: &igv_scene::Image, x: i32, y: i32| i32::from(pixel(img, x as u32, y as u32)[0]);
        for (sprites, name) in [
            (PointSprites::Sphere, "sphere"),
            (PointSprites::Gaussian, "gaussian"),
            (PointSprites::Circle, "circle"),
            (PointSprites::Stddev, "stddev"),
            (PointSprites::Bound, "bound"),
            (PointSprites::Cross, "cross"),
        ] {
            let mut o = opts(200, 200);
            o.point_sprites = sprites;
            o.point_sprites_size = 0.3;
            o.point_sprites_absolute_size = true;
            o.anti_aliasing = AntiAliasing::None;
            o.tone_mapping = ToneMapping::None;
            let out = render(r, &scene, &cam, &o);
            save_png(&format!("sprite_{name}"), &out.image);
            let (x0, y0, x1, y1) = extent(&out.image);
            assert!(x1 > x0 + 20 && y1 > y0 + 20, "{name}: nothing drawn ({x0},{y0},{x1},{y1})");
            let (cx, cy) = (((x0 + x1) / 2) as i32, ((y0 + y1) / 2) as i32);
            let hw = ((x1 - x0) / 2) as i32;
            let at = |dx: f32, dy: f32| lit(&out.image, cx + (dx * hw as f32) as i32, cy + (dy * hw as f32) as i32);
            let on = 120;
            let off = 12;
            match sprites {
                PointSprites::Sphere => {
                    assert!(at(0.0, 0.0) > on, "sphere centre {}", at(0.0, 0.0));
                    assert!(at(0.0, 0.0) > at(0.6, 0.0) && at(0.6, 0.0) > at(0.9, 0.0), "sphere shading falloff");
                    assert!(at(0.85, 0.85) < off, "sphere corner");
                }
                PointSprites::Gaussian => {
                    assert!(at(0.0, 0.0) > on, "gaussian centre");
                    let mid = at(0.3, 0.0);
                    assert!(mid > off && mid < at(0.0, 0.0), "gaussian falloff {mid}");
                    assert!(at(0.85, 0.85) < off, "gaussian corner");
                }
                PointSprites::Circle => {
                    assert!(at(0.0, 0.0) < off, "circle outline is hollow");
                    assert!(at(0.5, 0.0) < off && at(0.85, 0.85) < off, "circle interior/corner");
                    assert!((1..=4).map(|d| lit(&out.image, x1 as i32 - d, cy)).max().unwrap() > on, "circle ring");
                }
                PointSprites::Stddev => {
                    assert!(at(0.0, 0.0) > on, "stddev centre disc");
                    assert!(at(0.85, 0.85) < off, "stddev corner");
                    let r1 = (0..hw).find(|&d| lit(&out.image, cx + d, cy) < off).unwrap_or(hw);
                    assert!(hw as f32 >= 2.7 * r1 as f32, "stddev outer 3-sigma ring: hw {hw}, disc radius {r1}");
                }
                PointSprites::Bound => {
                    assert!(at(0.0, 0.0) < off, "bound is hollow");
                    assert!((1..=4).map(|d| lit(&out.image, x1 as i32 - d, cy)).max().unwrap() > on, "bound edge");
                    assert!((1..=4).map(|d| lit(&out.image, cx, y1 as i32 - d)).max().unwrap() > on, "bound edge (y)");
                }
                PointSprites::Cross => {
                    assert!(at(0.0, 0.0) > on, "cross centre");
                    assert!(at(0.8, 0.0) > on && at(0.0, 0.8) > on, "cross arms");
                    assert!(at(0.5, 0.5) < off && at(0.85, 0.85) < off, "cross corners are empty");
                }
                PointSprites::None => unreachable!(),
            }
            assert!(
                out.meta.approximations.iter().any(|a| a.contains("point sprites")),
                "{name}: missing approximation note"
            );
        }
    });
}

#[test]
fn point_sprites_size_scales_with_scene_and_none_is_legacy() {
    with_renderer(|r| {
        let mut scene = Scene::new("grid");
        scene.add_points(point_grid(3, 1.0));
        let cam = camera_at([0.0; 3], 8.0);
        let mut o = opts(200, 200);
        o.anti_aliasing = AntiAliasing::None;
        let legacy = render(r, &scene, &cam, &o);
        let mut none = o.clone();
        none.point_sprites = PointSprites::None;
        assert_eq!(render(r, &scene, &cam, &none).image.rgba8, legacy.image.rgba8, "none must equal the default");
        let mut s1 = o.clone();
        s1.point_sprites = PointSprites::Circle;
        s1.point_sprites_size = 10.0;
        let a = extent(&render(r, &scene, &cam, &s1).image);
        s1.point_sprites_size = 40.0;
        let b = extent(&render(r, &scene, &cam, &s1).image);
        assert!(b.2 - b.0 > a.2 - a.0, "bigger point_sprites_size must give bigger sprites");
        // A sprite type also draws mesh vertices (implies points_mode).
        let mut m = o.clone();
        m.point_sprites = PointSprites::Cross;
        m.point_sprites_size = 2.0;
        let sphere = sphere_scene(1.0, [0.0; 3]);
        let solid = render(r, &sphere, &camera_at([0.0; 3], 5.0), &opts(200, 200));
        let dots = render(r, &sphere, &camera_at([0.0; 3], 5.0), &m);
        assert!(coverage(&dots.image, BG) < coverage(&solid.image, BG) / 2);
    });
}

/// F3D's final-shader examples (`tests/final_shaders/*.glsl`) through the headless path.
#[test]
fn final_shader_examples_and_errors() {
    const NEGATIVE: &str = include_str!("final_shaders/negative.glsl");
    const VIGNETTE: &str = include_str!("final_shaders/vignette.glsl");
    const BOX_BLUR: &str = include_str!("final_shaders/box_blur.glsl");
    const OSCILLATING: &str = include_str!("final_shaders/oscillating.glsl");
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let base = opts(96, 64);
        let reference = render(r, &scene, &cam, &base);
        let with = |r: &mut igv_render_wgpu::WgpuRenderer, code: &str, time: f32| {
            let mut o = base.clone();
            o.final_shader = Some(code.into());
            o.final_shader_time = time;
            render(r, &scene, &cam, &o).image
        };

        // Negative: every channel is inverted.
        let neg = with(r, NEGATIVE, 0.0);
        for (x, y) in [(0, 0), (48, 32), (20, 50), (90, 10)] {
            let (a, b) = (pixel(&reference.image, x, y), pixel(&neg, x, y));
            for c in 0..3 {
                assert!((255 - i32::from(a[c]) - i32::from(b[c])).abs() <= 2, "({x},{y}) {a:?} {b:?}");
            }
        }
        save_png("final_shader_negative", &neg);

        // Identity (also checks the v flip is consistent: texture(source, uv) at a GL uv maps back to the same pixel).
        let id = with(r, "vec4 pixel(vec2 uv) { return texture(source, uv); }", 0.0);
        assert!(diff_pixels(&reference.image, &id) < 20, "identity changed {} px", diff_pixels(&reference.image, &id));

        // uv origin is the bottom-left: v grows upwards.
        let g = with(r, "vec4 pixel(vec2 uv) { return vec4(uv.y, uv.x, 0.0, 1.0); }", 0.0);
        let (top, bottom, left, right) = (pixel(&g, 48, 0), pixel(&g, 48, 63), pixel(&g, 0, 32), pixel(&g, 95, 32));
        assert!(top[0] > 245 && bottom[0] < 10, "v: top {top:?} bottom {bottom:?}");
        assert!(right[1] > 245 && left[1] < 10, "u: left {left:?} right {right:?}");

        // Vignette darkens the corners and keeps the centre.
        let vg = with(r, VIGNETTE, 0.0);
        assert_eq!(&pixel(&vg, 0, 0)[..3], &[0, 0, 0]);
        let (a, b) = (pixel(&reference.image, 48, 32), pixel(&vg, 48, 32));
        assert!((i32::from(a[0]) - i32::from(b[0])).abs() <= 6, "{a:?} {b:?}");
        assert!(mean_luma(&vg) < mean_luma(&reference.image));

        // Box blur smooths the sphere silhouette and keeps the mean brightness about equal.
        let blur = with(r, BOX_BLUR, 0.0);
        assert!(diff_pixels(&reference.image, &blur) > 100);
        assert!((mean_luma(&blur) - mean_luma(&reference.image)).abs() < 8.0);
        save_png("final_shader_box_blur", &blur);

        // Time uniform: different times give different images.
        let (t0, t1) = (with(r, OSCILLATING, 0.0), with(r, OSCILLATING, 2.0));
        assert!(diff_pixels(&t0, &t1) > 1000);

        // A shader that does not compile is an error, not a panic, and the renderer still works afterwards.
        let mut o = base.clone();
        o.final_shader = Some("vec4 pixel(vec2 uv) { return vec4(nope); }".into());
        let Err(err) = r.render(&scene, &cam, &o) else { panic!("bad shader must fail") };
        assert!(err.to_string().contains("final shader"), "{err}");
        assert_eq!(diff_pixels(&reference.image, &render(r, &scene, &cam, &base).image), 0);
    });
}

#[test]
fn light_intensity_scales_brightness_and_default_is_unchanged() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = opts(128, 128);
        o.tone_mapping = ToneMapping::None;
        let base = render(r, &scene, &cam, &o);
        // 1.0 is the default: an explicit value renders identically.
        o.light_intensity = 1.0;
        let same = render(r, &scene, &cam, &o);
        assert_eq!(base.image.hash(), same.image.hash());
        o.light_intensity = 2.0;
        let bright = render(r, &scene, &cam, &o);
        o.light_intensity = 0.5;
        let dim = render(r, &scene, &cam, &o);
        let (b, d, l) = (mean_luma(&bright.image), mean_luma(&base.image), mean_luma(&dim.image));
        eprintln!("mean luma: 0.5 -> {l:.1}, 1.0 -> {d:.1}, 2.0 -> {b:.1}");
        assert!(b > d * 1.1 && d > l * 1.05, "{l} < {d} < {b} expected");
        // Zero removes all lighting from an unlit-by-emission scene.
        o.light_intensity = 0.0;
        let dark = render(r, &scene, &cam, &o);
        assert!(mean_luma(&dark.image) < l, "intensity 0 is darkest");
    });
}

#[test]
fn transparent_background_gives_straight_alpha() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let opaque_o = opts(128, 128);
        let opaque = render(r, &scene, &cam, &opaque_o);
        for aa in [AntiAliasing::None, AntiAliasing::Fxaa] {
            let mut o = opaque_o.clone();
            o.anti_aliasing = aa;
            o.background[3] = 0.0;
            let out = render(r, &scene, &cam, &o);
            save_png("no_background", &out.image);
            // Nothing drawn: fully transparent. The sphere's middle: fully opaque.
            assert_eq!(pixel(&out.image, 0, 0)[3], 0, "corner is transparent ({aa:?})");
            assert_eq!(pixel(&out.image, 127, 127)[3], 0);
            assert_eq!(pixel(&out.image, 64, 64)[3], 255, "sphere is opaque ({aa:?})");
            // Straight alpha: the covered colour is unchanged by dropping the background.
            let (a, b) = (pixel(&out.image, 64, 64), pixel(&opaque.image, 64, 64));
            assert!((0..3).all(|i| (i32::from(a[i]) - i32::from(b[i])).abs() <= 2), "{a:?} vs {b:?}");
            // The silhouette has partial alpha somewhere only when anti-aliased; either way it is non-trivial.
            let partial = out.image.rgba8.as_chunks::<4>().0.iter().filter(|p| p[3] > 0 && p[3] < 255).count();
            let opaque_px = out.image.rgba8.as_chunks::<4>().0.iter().filter(|p| p[3] == 255).count();
            assert!(opaque_px > 4000 && opaque_px < 12000, "opaque pixels {opaque_px}");
            if aa == AntiAliasing::Fxaa {
                eprintln!("fxaa partial-alpha pixels: {partial}");
            }
        }
        // The default background stays opaque.
        assert!(opaque.image.rgba8.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
    });
}

fn array_sphere() -> Scene {
    let mut mesh = uv_sphere(1.0, 32, 64, [0.0; 3]);
    let tris = mesh.indices.len() / 3;
    // A point field that varies with height and a cell field that is uniformly at the top of its range.
    mesh.scalars.push(ScalarArray {
        name: "height".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: mesh.positions.iter().map(|p| p[1]).collect(),
        units: None,
    });
    mesh.scalars.push(ScalarArray {
        name: "cell_id".into(),
        location: ScalarLocation::Cell,
        components: 1,
        values: (0..tris).map(|i| (i % 64) as f32).collect(),
        units: None,
    });
    // A 3-component point array whose components differ: x, y, z.
    mesh.scalars.push(ScalarArray {
        name: "pos".into(),
        location: ScalarLocation::Point,
        components: 3,
        values: mesh.positions.iter().flat_map(|p| [p[0], p[1], p[2]]).collect(),
        units: None,
    });
    let mut scene = Scene::new("arrays");
    scene.add_mesh(mesh, None);
    scene
}

#[test]
fn cell_colouring_picks_the_cell_field() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let scene = array_sphere();
        let mut o = opts(256, 256);
        o.scalar_coloring = Some("height".into());
        let point = render(r, &scene, &cam, &o);
        // Without -c an empty name takes the point array; with -c it must take the cell array instead.
        let mut empty = o.clone();
        empty.scalar_coloring = Some(String::new());
        let by_point = render(r, &scene, &cam, &empty);
        assert_eq!(by_point.image.hash(), point.image.hash());
        let mut cells = empty.clone();
        cells.coloring_by_cells = true;
        let by_cell = render(r, &scene, &cam, &cells);
        assert!(diff_pixels(&by_point.image, &by_cell.image) > 3000, "-c did not switch to the cell array");
    });
}

#[test]
fn grid_colour_unit_and_subdivisions() {
    with_renderer(|r| {
        let mut scene = sphere_scene(1.0, [0.0; 3]);
        scene.add_mesh(plane(0.1, -1.0), None);
        let cam = Camera { eye: [2.0, 3.5, 4.0], target: [0.0; 3], ..Default::default() };
        let mut base_o = opts(320, 240);
        base_o.anti_aliasing = AntiAliasing::None;
        let none = render(r, &scene, &cam, &base_o);
        let mut o = base_o.clone();
        o.grid = true;
        let auto = render(r, &scene, &cam, &o);
        assert!(diff_pixels(&none.image, &auto.image) > 200, "grid is visible");

        // --grid-color: the pixels the grid adds take the colour.
        let mut red = o.clone();
        red.grid_color = Some([1.0, 0.0, 0.0]);
        let red = render(r, &scene, &cam, &red);
        save_png("grid_red", &red.image);
        let tinted = |img: &igv_scene::Image| {
            img.rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .zip(none.image.rgba8.as_chunks::<4>().0)
                .filter(|(a, b)| a[..3] != b[..3] && a[0] > a[1].saturating_add(40) && a[0] > a[2].saturating_add(40))
                .count()
        };
        assert!(tinted(&red.image) > 100, "red grid pixels: {}", tinted(&red.image));
        assert_eq!(tinted(&auto.image), 0, "the automatic grid is neutral grey");

        // --grid-unit and --grid-subdivisions change the line pattern.
        let mut unit = o.clone();
        unit.grid_unit = Some(0.5);
        let unit = render(r, &scene, &cam, &unit);
        assert!(diff_pixels(&auto.image, &unit.image) > 200, "unit had no effect");
        let mut sub = o.clone();
        sub.grid_subdivisions = 2;
        let sub = render(r, &scene, &cam, &sub);
        assert!(diff_pixels(&auto.image, &sub.image) > 200, "subdivisions had no effect");
        // The defaults (auto unit, 10 subdivisions) are what the grid always drew.
        let mut explicit = o.clone();
        explicit.grid_subdivisions = 10;
        let explicit = render(r, &scene, &cam, &explicit);
        assert_eq!(diff_pixels(&auto.image, &explicit.image), 0);

        // --grid-absolute moves the plane to the origin: with the model above it, the grid no longer sits under it.
        let mut abs = o.clone();
        abs.grid_absolute = true;
        let abs = render(r, &scene, &cam, &abs);
        assert!(diff_pixels(&auto.image, &abs.image) > 200, "absolute had no effect");
    });
}

#[test]
fn grid_reflection_mirrors_the_model_under_the_grid() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = Camera { eye: [2.0, 3.5, 4.0], target: [0.0; 3], ..Default::default() };
        let mut o = opts(320, 240);
        o.anti_aliasing = AntiAliasing::None;
        o.grid = true;
        let plain = render(r, &scene, &cam, &o);
        let mut refl = o.clone();
        refl.grid_reflection = 0.6;
        let refl = render(r, &scene, &cam, &refl);
        save_png("grid_reflection", &refl.image);
        assert!(diff_pixels(&plain.image, &refl.image) > 300, "reflection had no effect");
        assert!(refl.meta.approximations.iter().any(|a| a.contains("grid reflection")));
        // Stronger reflection differs more from the plain frame than a weak one.
        let mut weak = o.clone();
        weak.grid_reflection = 0.1;
        let weak = render(r, &scene, &cam, &weak);
        let d = |a: &igv_scene::Image, b: &igv_scene::Image| -> u64 {
            a.rgba8.iter().zip(&b.rgba8).map(|(x, y)| u64::from(x.abs_diff(*y))).sum()
        };
        assert!(d(&plain.image, &refl.image) > d(&plain.image, &weak.image));
        // The sphere itself (centre pixel) is not covered by its reflection.
        let mid = (120 * 320 + 160) * 4;
        assert_eq!(plain.image.rgba8[mid..mid + 4], refl.image.rgba8[mid..mid + 4]);
        // Without the grid there is no reflection; strength 0 is the default image.
        let mut nogrid = o.clone();
        nogrid.grid = false;
        let base = render(r, &scene, &cam, &nogrid);
        nogrid.grid_reflection = 0.6;
        assert_eq!(diff_pixels(&base.image, &render(r, &scene, &cam, &nogrid).image), 0);
    });
}

#[test]
fn axes_grid_draws_bounding_box_lines() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = Camera { eye: [2.0, 3.5, 4.0], target: [0.0; 3], ..Default::default() };
        let mut o = opts(320, 240);
        o.anti_aliasing = AntiAliasing::None;
        let plain = render(r, &scene, &cam, &o);
        let mut ag = o.clone();
        ag.axes_grid = true;
        let ag = render(r, &scene, &cam, &ag);
        save_png("axes_grid", &ag.image);
        assert!(diff_pixels(&plain.image, &ag.image) > 200, "axes grid not visible");
        // Another viewpoint picks different back faces.
        let cam2 = Camera { eye: [-2.0, -3.5, -4.0], target: [0.0; 3], ..Default::default() };
        let mut ag2 = o.clone();
        ag2.axes_grid = true;
        let ag2 = render(r, &scene, &cam2, &ag2);
        assert!(diff_pixels(&ag.image, &ag2.image) > 200);
    });
}

/// Offscreen frames carry the axes-grid tick values and axis names, placed from the window's anchors, in the font
/// colour on the backdrop box (or outlined when the backdrop is transparent).
#[test]
fn axes_grid_labels_are_stamped_offscreen() {
    use igv_render_wgpu::axes_grid::{axes_grid_screen_labels, label_scales, place_labels};
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = Camera { eye: [5.0, 3.5, 7.0], target: [0.0, -0.3, 0.0], ..Default::default() };
        let (w, h) = (320u32, 240u32);
        let mut o = opts(w, h);
        o.anti_aliasing = AntiAliasing::None;
        o.axes_grid = true;
        o.font_color = [1.0, 0.0, 0.0];
        o.backdrop_color = [0.0, 0.5, 0.0];
        o.backdrop_opacity = 1.0;
        let img = render(r, &scene, &cam, &o).image;
        save_png("axes_grid_labels", &img);
        let labels = axes_grid_screen_labels(&r.scene_bounds(&scene), &cam, w, h);
        let texts: Vec<&str> = labels.iter().filter(|l| l.axis == 0).map(|l| l.text.as_str()).collect();
        assert_eq!(texts.len(), 7);
        assert_eq!((texts[0].trim_end_matches('0'), texts[6]), ("-1.", "X"));
        // Every label that lands inside the frame has red ink near its placed centre, on the green backdrop.
        let (tick, name) = label_scales(w, h, 1.0);
        let sizes: Vec<[f32; 2]> = labels
            .iter()
            .map(|l| {
                let k = if l.is_name { name } else { tick };
                let pad = 2 * (k + 1);
                [(igv_scene::text::text_width(&l.text, k) + pad) as f32, (7 * k + pad) as f32]
            })
            .collect();
        let near = |img: &igv_scene::Image, c: [f32; 2], rgb: [u8; 3]| {
            let (cx, cy) = (c[0] as i64, c[1] as i64);
            (-4..=4).any(|dy| {
                (-12..=12).any(|dx| {
                    let (x, y) = (cx + dx, cy + dy);
                    x >= 0 && y >= 0 && x < i64::from(w) && y < i64::from(h) && {
                        let p = pixel(img, x as u32, y as u32);
                        [p[0], p[1], p[2]] == rgb
                    }
                })
            })
        };
        let mut inside = 0;
        for (l, c) in labels.iter().zip(place_labels(&labels, &sizes, (2 * tick) as f32)) {
            if c[0] < 12.0 || c[1] < 6.0 || c[0] > (w - 12) as f32 || c[1] > (h - 6) as f32 {
                continue;
            }
            inside += 1;
            assert!(near(&img, c, [255, 0, 0]), "no text for {l:?} at {c:?}");
            assert!(near(&img, c, [0, 128, 0]), "no backdrop for {l:?} at {c:?}");
        }
        assert!(inside >= 15, "only {inside} labels inside the frame");
        // A transparent backdrop outlines the text instead; no labels without the axes grid.
        let mut bare = o.clone();
        bare.backdrop_opacity = 0.0;
        let bare = render(r, &scene, &cam, &bare).image;
        assert!(bare.rgba8.as_chunks::<4>().0.iter().any(|p| p[..3] == [255, 0, 0]));
        assert!(!bare.rgba8.as_chunks::<4>().0.iter().any(|p| p[..3] == [0, 128, 0]));
        let mut off = o.clone();
        off.axes_grid = false;
        assert!(!render(r, &scene, &cam, &off).image.rgba8.as_chunks::<4>().0.iter().any(|p| p[..3] == [255, 0, 0]));
    });
}

#[test]
fn component_selection_changes_the_colouring() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let scene = array_sphere();
        let mut o = opts(256, 256);
        o.scalar_coloring = Some("pos".into());
        let magnitude = render(r, &scene, &cam, &o);
        let mut x = o.clone();
        x.scalar_component = Some(0);
        let cx = render(r, &scene, &cam, &x);
        let mut y = o.clone();
        y.scalar_component = Some(1);
        let cy = render(r, &scene, &cam, &y);
        assert!(diff_pixels(&magnitude.image, &cx.image) > 3000, "component 0 equals magnitude");
        assert!(diff_pixels(&cx.image, &cy.image) > 3000, "component 0 equals component 1");
    });
}

#[test]
fn direct_scalars_use_the_values_as_colours() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let mut mesh = uv_sphere(1.0, 32, 64, [0.0; 3]);
        let n = mesh.positions.len();
        mesh.scalars.push(ScalarArray {
            name: "rgb".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: (0..n).flat_map(|_| [1.0, 0.0, 0.0]).collect(),
            units: None,
        });
        let mut scene = Scene::new("direct");
        scene.add_mesh(mesh, None);
        let mut o = opts(256, 256);
        o.scalar_coloring = Some("rgb".into());
        o.scalar_component = Some(-2);
        let img = render(r, &scene, &cam, &o);
        let c = pixel(&img.image, 128, 128);
        // Lit, so a white specular tint is added; the hue must still be clearly red.
        assert!(c[0] > 100 && c[0] > c[1] + 60 && c[0] > c[2] + 60, "expected red, got {c:?}");
        // No scalar bar is drawn for direct colours, so the right-hand edge stays background.
        let mut bar = o.clone();
        bar.scalar_bar = true;
        let with_bar = render(r, &scene, &cam, &bar);
        assert_eq!(with_bar.image.hash(), img.image.hash());
    });
}

/// `apply_final_shader` (used for ray-traced output) runs a user shader over an arbitrary finished image.
#[test]
fn apply_final_shader_inverts_an_external_image() {
    with_renderer(|r| {
        let (w, h) = (37u32, 9u32); // a width whose rows are not 256-byte aligned
        let mut img = igv_scene::Image::new(w, h);
        for (i, px) in img.rgba8.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px.copy_from_slice(&[(i * 7 % 256) as u8, (i * 13 % 256) as u8, (i * 29 % 256) as u8, 200]);
        }
        let neg = "vec4 pixel(vec2 uv) { vec4 c = texture(source, uv); return vec4(1.0 - c.rgb, c.a); }";
        let out = r.apply_final_shader(&img, neg, 0.0).expect("apply");
        assert_eq!((out.width, out.height), (w, h));
        for (a, b) in img.rgba8.as_chunks::<4>().0.iter().zip(out.rgba8.as_chunks::<4>().0) {
            for c in 0..3 {
                assert!((255 - i32::from(a[c]) - i32::from(b[c])).abs() <= 1, "{a:?} {b:?}");
            }
            assert!((i32::from(a[3]) - i32::from(b[3])).abs() <= 1, "alpha {a:?} {b:?}");
        }
        // Identity returns the input; a second source reuses the renderer; a bad one is an error.
        let id = r.apply_final_shader(&img, "vec4 pixel(vec2 uv) { return texture(source, uv); }", 0.0).unwrap();
        assert!(diff_pixels(&img, &id) == 0, "identity changed {} px", diff_pixels(&img, &id));
        assert!(r.apply_final_shader(&img, "vec4 pixel(vec2 uv) { return vec4(nope); }", 0.0).is_err());
    });
}

// ---- material overrides (--texture-*, --emissive-factor, --normal-scale, --base-ior, --checkerboard,
// --backface-type) ----

/// Write a 4x4 PNG whose pixel colour is `f(x, y)` and return its path.
fn override_png(name: &str, f: impl Fn(u32, u32) -> [u8; 4]) -> String {
    let dir = std::path::PathBuf::from(out_dir()).join("overrides");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.png"));
    let mut buf = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            buf.extend_from_slice(&f(x, y));
        }
    }
    image::save_buffer(&path, &buf, 4, 4, image::ColorType::Rgba8).unwrap();
    path.to_string_lossy().into_owned()
}

fn solid_png(name: &str, c: [u8; 3]) -> String {
    override_png(name, |_, _| [c[0], c[1], c[2], 255])
}

/// Options for override tests: no AA, no tone mapping, so pixel values are predictable.
fn override_opts() -> igv_scene::RenderOptions {
    let mut o = opts(128, 128);
    o.anti_aliasing = AntiAliasing::None;
    o.tone_mapping = ToneMapping::None;
    o
}

fn mean_rgb(img: &igv_scene::Image) -> [f32; 3] {
    let n = (img.rgba8.len() / 4) as f32;
    let mut s = [0.0f32; 3];
    for p in img.rgba8.as_chunks::<4>().0 {
        for c in 0..3 {
            s[c] += f32::from(p[c]);
        }
    }
    [s[0] / n, s[1] / n, s[2] / n]
}

/// A unit sphere with the cap facing the camera (+Z) cut away: through the hole one sees its far inside surface.
fn open_sphere() -> MeshData {
    let mut m = uv_sphere(1.0, 32, 64, [0.0; 3]);
    let keep: Vec<u32> = m
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|t| t.iter().map(|&i| m.positions[i as usize][2]).sum::<f32>() / 3.0 < 0.3)
        .flatten()
        .copied()
        .collect();
    m.indices = keep;
    m
}

#[test]
fn checkerboard_replaces_base_colour_with_alternating_squares() {
    with_renderer(|r| {
        let scene = split_texture_quad(None);
        let cam = camera_at([0.0; 3], 3.0);
        let mut o = override_opts();
        let base = render(r, &scene, &cam, &o);
        // Off is the default and changes nothing.
        o.checkerboard = false;
        assert_eq!(base.image.hash(), render(r, &scene, &cam, &o).image.hash());
        o.checkerboard = true;
        let chk = render(r, &scene, &cam, &o);
        save_png("override_checkerboard", &chk.image);
        assert!(diff_pixels(&base.image, &chk.image) > 2000);
        // Scan the middle row: the luma flips between bright and dark squares (8 squares per unit of UV).
        let mut flips = 0;
        let mut prev: Option<bool> = None;
        for x in 0..128 {
            let p = pixel(&chk.image, x, 64);
            if p[..3] == [0, 0, 0] {
                continue; // background around the quad
            }
            let bright = p[0] > 128;
            if prev.is_some_and(|b| b != bright) {
                flips += 1;
            }
            prev = Some(bright);
        }
        assert!(flips >= 6, "expected alternating squares, got {flips} flips");
        // The squares are neutral grey: no red / green texture is left.
        let p = pixel(&chk.image, 64, 64);
        assert!(p[0].abs_diff(p[1]) < 4 && p[1].abs_diff(p[2]) < 4, "{p:?}");
    });
}

#[test]
fn backface_type_hidden_removes_the_inside_of_an_open_mesh() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let mut scene = Scene::new("open");
        scene.add_mesh(open_sphere(), None); // the default material is double-sided
        let mut o = override_opts();
        let base = render(r, &scene, &cam, &o);
        assert!(pixel(&base.image, 64, 64)[..3] != [0, 0, 0], "inside is visible by default");
        // `visible` equals the material's own double-sided setting here.
        o.backface_type = Some(igv_scene::BackfaceType::Visible);
        assert_eq!(base.image.hash(), render(r, &scene, &cam, &o).image.hash());
        o.backface_type = Some(igv_scene::BackfaceType::Hidden);
        let hidden = render(r, &scene, &cam, &o);
        save_png("override_backface_hidden", &hidden.image);
        assert_eq!(pixel(&hidden.image, 64, 64)[..3], [0, 0, 0], "the inside is culled");
        assert!(coverage(&hidden.image, BG) < coverage(&base.image, BG));
        assert!(diff_pixels(&base.image, &hidden.image) > 500);

        // `visible` forces back faces on for single-sided materials; the default respects the material.
        let mut single = Scene::new("single");
        single.materials.push(PbrMaterial { double_sided: false, ..Default::default() });
        single.add_mesh(open_sphere(), Some(0));
        let mut o = override_opts();
        let culled = render(r, &single, &cam, &o);
        assert_eq!(pixel(&culled.image, 64, 64)[..3], [0, 0, 0], "single-sided inside is culled by default");
        o.backface_type = Some(igv_scene::BackfaceType::Visible);
        let shown = render(r, &single, &cam, &o);
        assert!(pixel(&shown.image, 64, 64)[..3] != [0, 0, 0], "visible forces the inside to draw");
    });
}

#[test]
fn texture_overrides_change_the_image() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let o = override_opts();
        let base = render(r, &scene, &cam, &o);
        let b = mean_rgb(&base.image);

        // Base colour: a red image tints the white sphere red.
        let mut oo = o.clone();
        oo.texture_base_color = Some(solid_png("base_red", [255, 0, 0]));
        let red = render(r, &scene, &cam, &oo);
        let c = pixel(&red.image, 64, 64);
        assert!(c[0] > c[1] + 60 && c[1].abs_diff(c[2]) < 6, "{c:?}");
        let again = render(r, &scene, &cam, &oo);
        assert_eq!(red.image.hash(), again.image.hash(), "the cached upload renders identically");

        // ORM: zero occlusion in R darkens the ambient light.
        let mut oo = o.clone();
        oo.texture_material = Some(solid_png("orm_dark", [0, 77, 0]));
        let orm = render(r, &scene, &cam, &oo);
        assert!(mean_luma(&orm.image) < mean_luma(&base.image) * 0.95, "occlusion darkens");
        assert!(diff_pixels(&base.image, &orm.image) > 1000);

        // Emissive: a green image adds green only.
        let mut oo = o.clone();
        oo.texture_emissive = Some(solid_png("emis_green", [0, 255, 0]));
        let emis = render(r, &scene, &cam, &oo);
        let m = mean_rgb(&emis.image);
        assert!(m[1] > b[1] + 30.0 && (m[0] - b[0]).abs() < 1.0, "{b:?} -> {m:?}");
        // The emissive factor multiplies the texture: a black factor cancels it.
        oo.emissive_factor = Some([0.0, 0.0, 0.0]);
        assert_eq!(base.image.hash(), render(r, &scene, &cam, &oo).image.hash());
        // Alone, the factor replaces the material's (absent) emission.
        let mut oo = o.clone();
        oo.emissive_factor = Some([0.5, 0.0, 0.0]);
        let m = mean_rgb(&render(r, &scene, &cam, &oo).image);
        assert!(m[0] > b[0] + 20.0 && (m[1] - b[1]).abs() < 1.0, "{b:?} -> {m:?}");

        // Normal map: a tilted normal changes the shading; `normal_scale` 0 removes the effect again.
        let mut oo = o.clone();
        oo.texture_normal = Some(solid_png("normal_tilt", [230, 128, 200]));
        let nrm = render(r, &scene, &cam, &oo);
        assert!(diff_pixels(&base.image, &nrm.image) > 1000, "normal map has no effect");
        oo.normal_scale = Some(0.0);
        let flat = render(r, &scene, &cam, &oo);
        let left = diff_pixels(&base.image, &flat.image);
        assert!(left < 200, "scale 0 leaves {left} px different");
    });
}

#[test]
fn base_ior_changes_dielectric_specular() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = override_opts();
        let base = render(r, &scene, &cam, &o);
        // 1.5 is the material default: an explicit value renders identically.
        o.base_ior = Some(1.5);
        assert_eq!(base.image.hash(), render(r, &scene, &cam, &o).image.hash());
        o.base_ior = Some(1.0);
        let low = render(r, &scene, &cam, &o);
        o.base_ior = Some(2.5);
        let high = render(r, &scene, &cam, &o);
        let (l, h) = (mean_luma(&low.image), mean_luma(&high.image));
        eprintln!("ior 1.0 -> {l:.2}, 2.5 -> {h:.2}");
        assert!(h > l, "{l} < {h} expected");
        assert!(diff_pixels(&low.image, &high.image) > 500);
    });
}

#[test]
fn matcap_shades_by_view_normal_and_ignores_lights() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = override_opts();
        let base = render(r, &scene, &cam, &o);
        // Left half blue, right half red.
        o.texture_matcap =
            Some(override_png("matcap_split", |x, _| if x < 2 { [0, 0, 255, 255] } else { [255, 0, 0, 255] }));
        let m = render(r, &scene, &cam, &o);
        save_png("override_matcap", &m.image);
        let (l, rt) = (pixel(&m.image, 40, 64), pixel(&m.image, 88, 64));
        assert!(l[2] > 100 && l[0] < 20, "left is blue {l:?}");
        assert!(rt[0] > 100 && rt[2] < 20, "right is red {rt:?}");
        assert!(diff_pixels(&base.image, &m.image) > 2000);
        // No lighting at all: the light intensity does not matter.
        o.light_intensity = 0.0;
        let dark = render(r, &scene, &cam, &o);
        assert_eq!(m.image.hash(), dark.image.hash());
    });
}

#[test]
fn missing_override_image_is_ignored_with_a_note() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = override_opts();
        let base = render(r, &scene, &cam, &o);
        o.texture_base_color = Some("definitely/not/here.png".into());
        let out = render(r, &scene, &cam, &o);
        assert_eq!(base.image.hash(), out.image.hash());
        assert!(out.meta.approximations.iter().any(|a| a.contains("could not be loaded")));
    });
}

/// Render through the window path (`render_to_view`) into an Rgba8Unorm texture and read it back.
fn window_frame(
    r: &mut igv_render_wgpu::WgpuRenderer,
    scene: &Scene,
    cam: &Camera,
    o: &igv_scene::RenderOptions,
) -> Vec<u8> {
    let (w, h) = (o.width, o.height);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let dev = r.device().clone();
    let q = r.queue().clone();
    let tex = dev.create_texture(&wgpu::TextureDescriptor {
        label: Some("window stand-in"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    r.render_to_view(scene, cam, o, &view, format, w, h).expect("render_to_view");
    let bpr = (w * 4).next_multiple_of(256);
    let buf = dev.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(bpr * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    q.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |res| tx.send(res).unwrap());
    dev.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let data = buf.slice(..).get_mapped_range();
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h as usize {
        out.extend_from_slice(&data[y * bpr as usize..y * bpr as usize + (w * 4) as usize]);
    }
    out
}

#[test]
fn window_path_draws_grid_reflection() {
    with_renderer(|r| {
        let scene = sphere_scene(1.0, [0.0; 3]);
        let cam = Camera { eye: [2.0, 3.5, 4.0], target: [0.0; 3], ..Default::default() };
        let mut o = opts(320, 240);
        o.anti_aliasing = AntiAliasing::None;
        o.grid = true;
        let plain = window_frame(r, &scene, &cam, &o);
        let mut refl = o.clone();
        refl.grid_reflection = 0.6;
        let with = window_frame(r, &scene, &cam, &refl);
        let differing = plain.as_chunks::<4>().0.iter().zip(with.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
        assert!(differing > 300, "window reflection had no effect ({differing} pixels)");
        // The sphere centre is not covered by its own reflection.
        let mid = (120 * 320 + 160) * 4;
        assert_eq!(plain[mid..mid + 4], with[mid..mid + 4]);
        // It matches the offscreen reflection render closely.
        let off = render(r, &scene, &cam, &refl);
        let far = with
            .as_chunks::<4>()
            .0
            .iter()
            .zip(off.image.rgba8.as_chunks::<4>().0)
            .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(x, y)| x.abs_diff(*y) > 10))
            .count();
        assert!(far < 320 * 240 / 50, "window and offscreen reflections disagree on {far} pixels");
        // Strength 0 is exactly the plain window frame.
        let zero = window_frame(r, &scene, &cam, &o);
        assert_eq!(plain, zero);
    });
}

/// A horizontal line from x = -1 to 1 in 40 segments with `integration time` = x + 1.
fn flow_line(with_time: bool) -> Scene {
    let n = 41;
    let xs: Vec<f32> = (0..n).map(|i| -1.0 + 2.0 * i as f32 / (n - 1) as f32).collect();
    let mut m = MeshData {
        name: "streamline".into(),
        positions: xs.iter().map(|&x| [x, 0.0, 0.0]).collect(),
        lines: (0..n as u32 - 1).flat_map(|i| [i, i + 1]).collect(),
        line_color: Some([1.0; 3]),
        ..Default::default()
    };
    if with_time {
        m.scalars.push(ScalarArray {
            name: "integration time".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: xs.iter().map(|x| x + 1.0).collect(),
            units: Some("s".into()),
        });
    }
    let mut s = Scene::new("flow");
    s.add_mesh(m, None);
    s
}

#[test]
fn flow_dashes_move_along_lines_and_off_matches_plain_lines() {
    with_renderer(|r| {
        let mut cam = camera_at([0.0; 3], 3.0);
        cam.projection = igv_scene::Projection::Orthographic { height: 2.5 };
        let mut o = opts(200, 200);
        o.line_width = 4.0;
        o.tone_mapping = ToneMapping::None;
        o.anti_aliasing = AntiAliasing::None;
        let scene = flow_line(true);
        // x in [-1.25, 1.25] maps to columns 0..200, the line is on row 100.
        let col = |x: f32| (80.0 * x + 100.0).round() as u32;
        let luma = |img: &igv_scene::Image, x: f32| pixel(img, col(x), 100)[0];

        // Off: the flow options change nothing, and the array makes no difference.
        let plain = render(r, &scene, &cam, &o);
        let mut off = o.clone();
        off.flow_time = 0.4;
        off.flow_spacing = Some(0.5);
        assert_eq!(diff_pixels(&plain.image, &render(r, &scene, &cam, &off).image), 0);
        assert_eq!(diff_pixels(&plain.image, &render(r, &flow_line(false), &cam, &o).image), 0);
        let full = coverage(&plain.image, BG);
        assert!(full > 600, "line coverage {full}");

        // On: spacing 0.5 s, half of each period lit, one period per second.
        let mut on = o.clone();
        on.flow_animation = true;
        on.flow_spacing = Some(0.5);
        on.flow_dash = 0.5;
        on.flow_speed = 1.0;
        let t0 = render(r, &scene, &cam, &on);
        let lit = coverage(&t0.image, BG) as f32 / full as f32;
        assert!((0.35..0.65).contains(&lit), "dashes cover {lit} of the line");
        // Lit where x + 1 is in [0, 0.25) + 0.5 k; the head of a dash is brighter than its tail.
        assert!(luma(&t0.image, -0.95) > 0 && luma(&t0.image, -0.7) == 0);
        assert!(luma(&t0.image, -0.78) > luma(&t0.image, -0.97), "head brighter than tail");
        save_png("flow_dashes_t0", &t0.image);

        // A quarter period later the dashes moved towards increasing time by 0.125 s.
        let mut later = on.clone();
        later.flow_time = 0.25;
        let t1 = render(r, &scene, &cam, &later);
        assert!(diff_pixels(&t0.image, &t1.image) > 100, "the phase changes the picture");
        assert!(luma(&t1.image, -0.95) == 0 && luma(&t1.image, -0.7) > 0);
        save_png("flow_dashes_t025", &t1.image);

        // One whole period later the picture repeats; a mesh without a flow array stays a plain line.
        later.flow_time = 1.0;
        assert_eq!(diff_pixels(&t0.image, &render(r, &scene, &cam, &later).image), 0);
        assert_eq!(diff_pixels(&plain.image, &render(r, &flow_line(false), &cam, &on).image), 0);
        // The array list picks the parameter: an array the mesh lacks means no dashes.
        let mut other = on.clone();
        other.flow_array = Some("particle time".into());
        assert_eq!(diff_pixels(&plain.image, &render(r, &scene, &cam, &other).image), 0);
    });
}

#[test]
fn modulate_scalars_lets_the_texture_show_through_the_colour_map() {
    with_renderer(|r| {
        // A unit quad facing the camera, textured black on the left and white on the right, and a constant scalar.
        let quad = MeshData {
            name: "lic".into(),
            positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
            indices: vec![0, 1, 2, 0, 2, 3],
            scalars: vec![ScalarArray {
                name: "s".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vec![1.0; 4],
                units: None,
            }],
            ..Default::default()
        };
        let scene = |modulate: bool| {
            let mut s = Scene::new("modulate");
            s.textures.push(Texture {
                name: "bw".into(),
                width: 4,
                height: 1,
                srgb: true,
                rgba8: [[0, 0, 0, 255], [0, 0, 0, 255], [255; 4], [255; 4]].concat(),
            });
            s.materials.push(PbrMaterial {
                unlit: true,
                base_color_texture: Some(0),
                modulate_scalars: modulate,
                ..Default::default()
            });
            s.add_mesh(quad.clone(), Some(0));
            s
        };
        let mut cam = camera_at([0.0; 3], 3.0);
        cam.projection = igv_scene::Projection::Orthographic { height: 2.5 };
        let mut o = opts(100, 100);
        o.tone_mapping = ToneMapping::None;
        o.anti_aliasing = AntiAliasing::None;
        let (left, right) = ((30, 50), (70, 50));
        let at = |img: &igv_scene::Image, (x, y): (u32, u32)| pixel(img, x, y);

        // Without colouring the texture shows, modulated or not.
        let plain = render(r, &scene(true), &cam, &o);
        let (l, rr) = (at(&plain.image, left), at(&plain.image, right));
        assert!(l[0] < 10 && rr[0] > 245, "{l:?} {rr:?}");
        assert_eq!(diff_pixels(&plain.image, &render(r, &scene(false), &cam, &o).image), 0);

        // Scalar colouring replaces the texture, unless the material modulates.
        o.scalar_coloring = Some("s".into());
        o.colormap = "viridis".into();
        let replaced = render(r, &scene(false), &cam, &o);
        assert_eq!(at(&replaced.image, left), at(&replaced.image, right));
        let modulated = render(r, &scene(true), &cam, &o);
        let (l, rr) = (at(&modulated.image, left), at(&modulated.image, right));
        let luma = |p: [u8; 4]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
        assert!(luma(l) * 3 < luma(rr) * 2, "dark texel darkens the colour: {l:?} vs {rr:?}");
        assert!(luma(rr) >= luma(at(&replaced.image, right)), "a white texel keeps the colour");
        save_png("modulate_scalars", &modulated.image);
    });
}

#[test]
fn axis_colors_unlit_and_textures_transform() {
    with_renderer(|r| {
        let mut s = Scene::new("m5m7");
        s.materials.push(PbrMaterial { base_color: [0.8, 0.2, 0.2, 1.0], roughness: 0.7, ..Default::default() });
        s.add_mesh(
            MeshData {
                name: "quad".into(),
                positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
                normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
                uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
                indices: vec![0, 1, 2, 0, 2, 3],
                ..Default::default()
            },
            Some(0),
        );
        let cam = camera_at([0.0; 3], 3.0);
        let mut o = opts(128, 128);
        o.anti_aliasing = AntiAliasing::None;

        // --x-color / --y-color / --z-color change the axes triad and grid origin axes.
        o.axes = true;
        o.grid = true;
        let def_img = render(r, &s, &cam, &o).image;
        o.x_color = Some([0.0, 1.0, 1.0]);
        o.y_color = Some([1.0, 0.0, 1.0]);
        o.z_color = Some([1.0, 1.0, 0.0]);
        let custom_img = render(r, &s, &cam, &o).image;
        assert!(diff_pixels(&def_img, &custom_img) > 20, "custom axis colors change triad and grid");

        // --unlit bypasses lighting.
        o.axes = false;
        o.grid = false;
        let lit = render(r, &s, &cam, &o).image;
        o.unlit = Some(true);
        let unlit = render(r, &s, &cam, &o).image;
        assert!(diff_pixels(&lit, &unlit) > 100, "--unlit changes lit PBR shading");

        // --textures-transform shifts the UV checkerboard.
        o.checkerboard = true;
        let ck0 = render(r, &s, &cam, &o).image;
        o.textures_transform = igv_scene::parse_transform2d("scale:2;translation:0.0625,0.0");
        let ck1 = render(r, &s, &cam, &o).image;
        assert!(diff_pixels(&ck0, &ck1) > 100, "--textures-transform shifts checkerboard UVs");
    });
}

#[test]
fn display_depth_blur_hdri_rotation_and_blending() {
    with_renderer(|r| {
        // Two overlapping quads at different depths for depth & blending checks.
        let mut s = Scene::new("depth_blend");
        s.materials.push(PbrMaterial {
            base_color: [0.9, 0.1, 0.1, 0.5],
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            ..Default::default()
        });
        s.materials.push(PbrMaterial { base_color: [0.1, 0.1, 0.9, 1.0], double_sided: true, ..Default::default() });
        let quad = |z: f32, half: f32| MeshData {
            name: format!("q_{z}"),
            positions: vec![[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]],
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        };
        s.add_mesh(quad(0.5, 0.35), Some(1));
        s.add_mesh(quad(-0.5, 1.0), Some(1));
        let cam = camera_at([0.0; 3], 4.0);
        let mut o = opts(128, 128);
        o.anti_aliasing = AntiAliasing::None;

        // --display-depth: background is white (far = 255), front quad is darker than back quad.
        o.display_depth = true;
        let d_out = render(r, &s, &cam, &o);
        let bg = pixel(&d_out.image, 4, 4);
        let front = pixel(&d_out.image, 64, 64);
        let back = pixel(&d_out.image, 24, 64);
        assert_eq!(bg[0], 255, "background depth is far = 1.0: {bg:?}");
        assert!(front[0] < back[0] && back[0] < 255, "front {front:?} < back {back:?} < bg");
        assert_eq!(front[0], front[1], "grayscale without scalar_coloring");

        // With --scalar-coloring, depth uses the active colormap.
        o.scalar_coloring = Some(String::new());
        o.colormap = "viridis".into();
        let d_col = render(r, &s, &cam, &o);
        assert!(diff_pixels(&d_out.image, &d_col.image) > 500, "colormapped depth differs from grayscale");
        o.display_depth = false;
        o.scalar_coloring = None;

        // HDRI skybox blur (--blur-background + --blur-coc), rotation, and cache.
        let dir = std::env::temp_dir().join(format!("igv-hdr-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let hdr_path = dir.join("stripes.png");
        let mut img = image::RgbImage::new(64, 32);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let v = if (x / 4 + y / 4) % 2 == 0 { 255 } else { 10 };
            *px = image::Rgb([v, if x < 32 { 255 } else { 20 }, 40]);
        }
        img.save(&hdr_path).unwrap();
        o.hdri_file = Some(hdr_path.to_string_lossy().into_owned());
        o.hdri_skybox = true;
        let sharp = render(r, &s, &cam, &o).image;
        o.blur_background = true;
        o.blur_coc = 20.0;
        let blurred = render(r, &s, &cam, &o);
        assert!(blurred.meta.approximations.iter().any(|a| a.contains("bokeh blur")));
        assert!(diff_pixels(&sharp, &blurred.image) > 200, "bokeh blur changes skybox background");
        o.blur_background = false;
        o.hdri_rotation = 90.0;
        let rotated = render(r, &s, &cam, &o).image;
        assert!(diff_pixels(&sharp, &rotated) > 200, "hdri_rotation rotates skybox");
        let _ = std::fs::remove_dir_all(&dir);

        // Blending modes on translucent geometry.
        s.instances[0].material = Some(0);
        s.touch();
        o.hdri_skybox = false;
        o.hdri_file = None;
        o.blending = igv_scene::BlendingMode::Ddp;
        let m_ddp = render(r, &s, &cam, &o);
        o.blending = igv_scene::BlendingMode::Sort;
        let m_sort = render(r, &s, &cam, &o);
        o.blending = igv_scene::BlendingMode::Stochastic;
        let m_stoch = render(r, &s, &cam, &o);
        assert!(m_ddp.meta.approximations.iter().any(|a| a.contains("OIT")));
        assert!(m_sort.meta.approximations.iter().any(|a| a.contains("sorted alpha blending")));
        assert!(m_stoch.meta.approximations.iter().any(|a| a.contains("stochastic")));
        assert!(diff_pixels(&m_ddp.image, &m_stoch.image) > 50, "stochastic differs from OIT");
        assert!(diff_pixels(&m_sort.image, &m_stoch.image) > 50, "stochastic differs from sorted alpha");
    });
}

#[test]
fn frustum_culling_skips_offscreen_instances_and_keeps_shadows() {
    with_renderer(|r| {
        let s_one = sphere_scene(0.8, [0.0; 3]);
        let mut s_many = s_one.clone();
        // Add two spheres clearly outside the view frustum (far left and behind camera).
        let mesh_i = 0;
        let mat_i = s_many.instances[0].material;
        for (name, tx, ty, tz) in [("off_left", -25.0, 0.0, 0.0), ("behind_cam", 0.0, 0.0, 12.0)] {
            s_many.instances.push(Instance {
                name: name.into(),
                geometry: igv_scene::Geometry::Mesh(mesh_i),
                material: mat_i,
                transform: glam::DMat4::from_translation(glam::DVec3::new(tx, ty, tz)).to_cols_array(),
                visible: true,
                source_id: 0,
            });
        }
        s_many.touch();
        let cam = camera_at([0.0; 3], 5.0);
        let mut o = opts(128, 128);
        o.anti_aliasing = AntiAliasing::None;
        let a = render(r, &s_one, &cam, &o);
        assert_eq!(r.last_culled_instances(), 0);
        let b = render(r, &s_many, &cam, &o);
        assert_eq!(r.last_culled_instances(), 2, "two off-screen spheres should be frustum culled");
        assert_eq!(a.image.hash(), b.image.hash(), "culling off-screen spheres must not alter pixels");

        // Orthographic frustum culling too.
        let mut ortho_cam = cam;
        ortho_cam.projection = igv_scene::Projection::Orthographic { height: 3.0 };
        let oa = render(r, &s_one, &ortho_cam, &o);
        let ob = render(r, &s_many, &ortho_cam, &o);
        assert_eq!(r.last_culled_instances(), 2);
        assert_eq!(oa.image.hash(), ob.image.hash());

        // Off-screen shadow caster: floor in view, occluder sphere directly above the floor outside top of camera frustum.
        let mut floor_only = Scene::new("shadow_cull");
        floor_only.add_mesh(plane(4.0, 0.0), None);
        floor_only.lights.push(Light {
            kind: LightKind::Directional,
            color: [1.0; 3],
            intensity: 3.0,
            position: [0.0; 3],
            direction: [0.0, -1.0, 0.0],
            cone: 0.0,
        });
        let mut with_caster = floor_only.clone();
        with_caster.add_mesh(uv_sphere(1.0, 24, 16, [0.0, 6.0, 0.0]), None);
        let sh_cam = Camera {
            eye: [0.0, 1.8, 3.2],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            projection: igv_scene::Projection::Perspective { fov_y_deg: 25.0 },
        };
        o.shadows = true;
        let lit = render(r, &floor_only, &sh_cam, &o).image;
        let shadowed = render(r, &with_caster, &sh_cam, &o).image;
        assert_eq!(r.last_culled_instances(), 1, "overhead caster is outside the camera frustum");
        assert!(pixel(&shadowed, 64, 64)[0] + 10 < pixel(&lit, 64, 64)[0], "culled caster must still cast shadow");
    });
}

#[test]
fn uncertified_physicality_field_is_hatched_and_dimmed_and_banners_stamp() {
    with_renderer(|r| {
        let mut s_cert = Scene::new("field_status");
        let mut mesh = plane(1.6, 0.0);
        mesh.scalars.push(ScalarArray {
            name: "stress".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: vec![1.0, 2.0, 3.0, 4.0],
            units: Some("Pa".into()),
        });
        s_cert.add_mesh(mesh, None);
        s_cert.metadata.insert("field.stress.status".into(), "certified".into());
        s_cert.touch();

        let mut s_uncert = s_cert.clone();
        s_uncert.metadata.insert("field.stress.status".into(), "predicted".into());
        s_uncert.banners.push("PREDICTED: not a verified solve".into());
        s_uncert.annotations.push(igv_scene::Annotation {
            id: "f1".into(),
            label: "peak 4 Pa".into(),
            position: [0.0, 0.0, 0.0],
            color: [1.0, 0.25, 0.15, 1.0],
            caveat: None,
        });
        s_uncert.touch();

        let cam = Camera {
            eye: [0.0, 3.5, 0.01],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 0.0, -1.0],
            projection: igv_scene::Projection::Perspective { fov_y_deg: 35.0 },
        };
        let mut o = opts(160, 120);
        o.scalar_coloring = Some("stress".into());
        o.colormap = "plasma".into();
        o.anti_aliasing = AntiAliasing::None;

        let cert = render(r, &s_cert, &cam, &o);
        let uncert = render(r, &s_uncert, &cam, &o);
        assert!(
            !cert.meta.approximations.iter().any(|a| a.contains("hatched")),
            "certified field must not be hatched: {:?}",
            cert.meta.approximations
        );
        assert!(
            uncert.meta.approximations.iter().any(|a| a.contains("hatched and dimmed")),
            "uncertified field must report hatching: {:?}",
            uncert.meta.approximations
        );
        // Comparing only the mesh region (away from the top banner and centre annotation) proves hatching changes pixels.
        let mut hatch_diffs = 0u32;
        for y in 45..80 {
            for x in 45..70 {
                if pixel(&cert.image, x, y) != pixel(&uncert.image, x, y) {
                    hatch_diffs += 1;
                }
            }
        }
        assert!(hatch_diffs > 200, "expected diagonal hatching/dimming across mesh interior, got {hatch_diffs}");
    });
}

#[test]
fn volume_rendering_overrides_point_sprites_precedence() {
    with_renderer(|r| {
        let mut s = Scene::new("vol_prec");
        let mut vol = igv_scene::VolumeMesh {
            name: "cube".into(),
            origin: [0.0; 3],
            positions: vec![
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
            tets: Vec::new(),
            scalars: vec![ScalarArray {
                name: "rho".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                units: None,
            }],
            ..Default::default()
        };
        vol.add_cell(12, &[0, 1, 2, 3, 4, 5, 6, 7]);
        s.add_volume(vol);
        s.add_mesh(uv_sphere(0.4, 12, 8, [0.0; 3]), None);
        let cam = camera_at([0.0; 3], 4.0);
        let mut o_vol = opts(96, 96);
        o_vol.volume = true;
        o_vol.volume_resolution = 16;
        let a = render(r, &s, &cam, &o_vol);
        let mut o_both = o_vol.clone();
        o_both.point_sprites = igv_scene::PointSprites::Sphere;
        let b = render(r, &s, &cam, &o_both);
        assert!(
            b.meta.approximations.iter().any(|m| m.contains("volume rendering overrides point sprites")),
            "expected precedence note: {:?}",
            b.meta.approximations
        );
        assert_eq!(a.image.hash(), b.image.hash(), "volume must override point sprites identically");
    });
}

#[test]
fn shadow_map_caches_across_orbit_and_invalidates_on_scene_change() {
    with_renderer(|r| {
        let mut s = Scene::new("shadow_cache");
        s.add_mesh(uv_sphere(0.6, 24, 32, [0.0, 0.7, 0.0]), None);
        // Ground plane below the sphere.
        let plane = MeshData {
            name: "ground".into(),
            origin: [0.0; 3],
            positions: vec![[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0]],
            normals: Some(vec![[0.0, 1.0, 0.0]; 4]),
            indices: vec![0, 2, 1, 0, 3, 2],
            ..Default::default()
        };
        s.add_mesh(plane, None);
        s.lights.push(Light {
            kind: LightKind::Directional,
            color: [1.0, 1.0, 1.0],
            intensity: 3.0,
            position: [0.0; 3],
            direction: [-0.4, -1.0, -0.3],
            cone: 0.0,
        });
        s.touch();
        let mut o = opts(128, 128);
        o.shadows = true;
        o.anti_aliasing = AntiAliasing::None;
        let cam1 = camera_at([0.0, 0.4, 0.0], 5.0);
        let mut cam2 = cam1;
        cam2.orbit(35.0, 10.0);

        let _ = render(r, &s, &cam1, &o);
        assert!(!r.last_shadow_cached(), "first shadowed frame must render the shadow map");
        let orbited_cached = render(r, &s, &cam2, &o);
        assert!(r.last_shadow_cached(), "orbit with world-fixed directional light must reuse shadow map");

        // Moving the sphere must invalidate the shadow cache and change the shadow pixels.
        s.instances[0].transform = glam::DMat4::from_translation(glam::DVec3::new(0.8, 0.0, 0.0)).to_cols_array();
        s.touch();
        let moved = render(r, &s, &cam2, &o);
        assert!(!r.last_shadow_cached(), "moving a shadow caster must invalidate shadow cache");
        assert!(diff_pixels(&orbited_cached.image, &moved.image) > 50);
    });
}

#[test]
#[ignore = "benchmark: run with --release -- --ignored --nocapture to measure 1920x1080 interactive orbit FPS"]
fn orbit_frame_time_bench() {
    use igv_render_wgpu::WgpuRenderer;
    use igv_scene::RenderOptions;
    let mut r = match WgpuRenderer::new_headless() {
        Ok(r) => r,
        Err(e) => {
            println!("SKIP: {e}");
            return;
        }
    };
    let (w, h) = (1920u32, 1080u32);
    let fmt = wgpu::TextureFormat::Bgra8UnormSrgb;
    let target = r.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("bench swapchain"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let bench = |r: &mut WgpuRenderer, name: &str, scene: &Scene, base_cam: &Camera, o: &RenderOptions, frames: u32| {
        // Warmup (upload + pipelines + target allocation).
        let mut cam = *base_cam;
        for _ in 0..5 {
            r.render_to_view(scene, &cam, o, &view, fmt, w, h).expect("warmup");
            r.device().poll(wgpu::Maintain::Wait);
        }
        // Measure CPU submit + GPU completion end-to-end, plus CPU-only submit time.
        let mut cpu_ms = 0.0f64;
        let t_total = std::time::Instant::now();
        for i in 0..frames {
            cam = *base_cam;
            cam.orbit((i as f64) * 3.0, ((i as f64) * 0.1).sin() * 15.0);
            let t0 = std::time::Instant::now();
            r.render_to_view(scene, &cam, o, &view, fmt, w, h).expect("orbit frame");
            cpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
            r.device().poll(wgpu::Maintain::Wait);
        }
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let avg_total = total_ms / f64::from(frames);
        let avg_cpu = cpu_ms / f64::from(frames);
        println!(
            "ORBIT {name:<24} total={avg_total:6.3} ms ({:7.1} FPS)  cpu_encode={avg_cpu:6.3} ms",
            1000.0 / avg_total
        );
    };

    let base_cam = camera_at([0.0; 3], 4.0);
    let mut base_opts = opts(w, h);
    base_opts.grid = true;
    base_opts.axes = true;
    base_opts.anti_aliasing = AntiAliasing::Fxaa;

    // 1. Canonical 20k tris sphere (FXAA + grid + axes).
    let mut s20k = Scene::new("s20k");
    s20k.add_mesh(uv_sphere(1.0, 100, 100, [0.0; 3]), None);
    bench(&mut r, "canonical_20k_fxaa", &s20k, &base_cam, &base_opts, 120);

    // 2. Canonical 20k tris (AA=None).
    let mut o_none = base_opts.clone();
    o_none.anti_aliasing = AntiAliasing::None;
    o_none.axes = false;
    bench(&mut r, "canonical_20k_none", &s20k, &base_cam, &o_none, 120);

    // 3. Canonical 20k tris + SSAO + FXAA.
    let mut o_ssao = base_opts.clone();
    o_ssao.ambient_occlusion = true;
    bench(&mut r, "canonical_20k_ssao", &s20k, &base_cam, &o_ssao, 120);

    // 4. 500-part multi-material assembly (classic CAD assembly, 10 materials, 500 instances).
    let mut asm = Scene::new("asm500");
    for k in 0..10 {
        let t = k as f32 / 9.0;
        asm.materials.push(PbrMaterial {
            base_color: [0.2 + 0.7 * t, 0.35 + 0.4 * (1.0 - t), 0.75 - 0.5 * t, 1.0],
            metallic: if k % 2 == 0 { 0.85 } else { 0.1 },
            roughness: 0.25 + 0.5 * t,
            ..Default::default()
        });
    }
    let part = uv_sphere(0.18, 12, 8, [0.0; 3]);
    asm.meshes.push(std::sync::Arc::new(part));
    for i in 0..500usize {
        let ix = (i % 10) as f64 - 4.5;
        let iy = ((i / 10) % 10) as f64 - 4.5;
        let iz = (i / 100) as f64 - 2.0;
        asm.instances.push(Instance {
            name: format!("part_{i}"),
            geometry: igv_scene::Geometry::Mesh(0),
            material: Some(i % 10),
            transform: glam::DMat4::from_translation(glam::DVec3::new(ix * 0.5, iy * 0.5, iz * 0.6)).to_cols_array(),
            visible: true,
            source_id: i as u64,
        });
    }
    asm.touch();
    let asm_cam = camera_at([0.0; 3], 12.0);
    bench(&mut r, "assembly_500_fxaa", &asm, &asm_cam, &base_opts, 120);

    // 5. 500-part assembly with world-fixed directional light + 2048x2048 shadows.
    let mut asm_sh = asm.clone();
    asm_sh.lights.push(Light {
        kind: LightKind::Directional,
        color: [1.0, 0.98, 0.95],
        intensity: 3.0,
        position: [0.0; 3],
        direction: [-0.4, -1.0, -0.3],
        cone: 0.0,
    });
    asm_sh.touch();
    let mut o_sh = base_opts.clone();
    o_sh.shadows = true;
    bench(&mut r, "assembly_500_shadows", &asm_sh, &asm_cam, &o_sh, 120);

    // 6. 2M-triangle dense mesh (1000 x 1000 UV sphere = ~2M tris).
    let mut s2m = Scene::new("s2m");
    s2m.add_mesh(uv_sphere(1.0, 1000, 1000, [0.0; 3]), None);
    bench(&mut r, "high_poly_2m_fxaa", &s2m, &base_cam, &base_opts, 60);
}

#[test]
fn armature_overlay_renders_skeleton_bones() {
    with_renderer(|r| {
        let mut s = Scene::new("armature");
        s.materials.push(matte([0.05, 0.05, 0.05, 1.0]));
        let mesh = cube(1.6);
        let nv = mesh.positions.len();
        let base_pos = mesh.positions.clone();
        let i0 = s.add_mesh(mesh, Some(0));
        s.nodes = vec![
            igv_scene::SceneNode { name: "mesh".into(), instances: vec![i0], ..Default::default() },
            igv_scene::SceneNode { name: "j0".into(), translation: [0.0, -0.6, 0.0], ..Default::default() },
            igv_scene::SceneNode {
                name: "j1".into(),
                parent: Some(1),
                translation: [0.0, 1.2, 0.0],
                ..Default::default()
            },
        ];
        s.skins.push(igv_scene::SkinBinding {
            mesh: 0,
            node: 0,
            instances: vec![i0],
            joints: vec![1, 2],
            inverse_bind_matrices: vec![
                glam::DMat4::from_translation(glam::DVec3::new(0.0, 0.6, 0.0)).to_cols_array(),
                glam::DMat4::from_translation(glam::DVec3::new(0.0, -0.6, 0.0)).to_cols_array(),
            ],
            joint_indices: vec![[0, 0, 0, 0]; nv],
            joint_weights: vec![[1.0, 0.0, 0.0, 0.0]; nv],
            base_positions: base_pos,
            base_normals: None,
        });
        assert!(s.evaluate_animation(&[], 0.0));
        let cam = camera_at([0.0; 3], 4.0);
        let mut o = opts(128, 128);
        o.anti_aliasing = AntiAliasing::None;
        o.tone_mapping = ToneMapping::None;
        let off = render(r, &s, &cam, &o);
        o.armature = true;
        let on = render(r, &s, &cam, &o);
        // The bone runs vertically through the dark cube's centre at x = 64; unoccluded white pixels must appear.
        let c_off = pixel(&off.image, 64, 64);
        let c_on = pixel(&on.image, 64, 64);
        assert!(c_off[0] < 180, "dark cube without armature: {c_off:?}");
        assert!(c_on[0] > 230 && c_on[1] > 230 && c_on[2] > 230, "white bone overlay expected: {c_on:?}");
        assert_ne!(off.image.hash(), on.image.hash());
    });
}
