//! Radiance fields: the shader against the CPU evaluation of the same field.

mod common;

use common::*;
use glam::Vec3;
use igv_scene::{Aabb, Camera, FieldLevel, Layer, OCCUPANCY_WORDS, Projection, RadianceField, Scene};

/// Repeatable numbers from -1 to 1.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0
    }
}

/// An untrained field in the unit cube: a cloud with coloured structure. `width` numbers per grid entry.
fn cloud(width: u32) -> RadianceField {
    let mut noise = Noise(width);
    let mut layer = |inputs: u32, outputs: u32, size: f32| Layer {
        inputs,
        outputs,
        weights: (0..inputs * outputs).map(|_| noise.next() * size).collect(),
    };
    // The first level stores every vertex, the second is hashed. Together they fill 16 inputs.
    let levels = 16 / width;
    let level = |i: u32| {
        let hashed = i % 2 == 1;
        FieldLevel { scale: if hashed { 9.0 } else { 3.0 }, offset: i * 64, len: 64, dense: if hashed { 0 } else { 4 } }
    };
    let mut density = vec![layer(16, 16, 1.0), layer(16, 16, 1.0)];
    // Dense enough to see, and thin enough that one step more or less at the front does not matter.
    density[1].weights[..16].iter_mut().for_each(|w| *w = w.abs() * 0.5);
    let color = vec![layer(32, 32, 0.8), layer(32, 16, 0.8), layer(16, 16, 1.5)];
    let half = |v: f32| half::f16::from_f32(v).to_bits();
    let cube = Aabb { min: [0.0; 3], max: [1.0; 3] };
    RadianceField {
        name: "cloud".into(),
        levels: (0..levels).map(level).collect(),
        width,
        grid: (0..levels * 64 * width).map(|_| half(noise.next())).collect(),
        density,
        color,
        min: [0.0; 3],
        size: 1.0,
        clip: cube,
        occupancy: vec![u32::MAX; OCCUPANCY_WORDS],
        cone: 0.0,
        hdr: false,
        focus: cube,
    }
}

fn scene_of(f: RadianceField) -> Scene {
    let mut s = Scene::new("field");
    s.add_field(f);
    s
}

const SIZE: u32 = 33;

fn camera() -> Camera {
    Camera {
        eye: [0.9, 1.1, 2.4],
        target: [0.5; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 30.0 },
    }
}

/// The direction through the middle of a pixel.
fn ray(x: u32, y: u32) -> Vec3 {
    let c = camera();
    let v = |a: [f64; 3]| Vec3::from(a.map(|x| x as f32));
    let forward = (v(c.target) - v(c.eye)).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let t = 15f32.to_radians().tan();
    let at = |i: u32| (i as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
    (forward + right * (at(x) * t) - right.cross(forward) * (at(y) * t)).normalize()
}

/// Colour over black along a ray, up to `end`, sampled where the shader samples.
fn march(f: &RadianceField, d: Vec3, end: f32) -> [f32; 3] {
    let eye = Vec3::from(camera().eye.map(|x| x as f32));
    let step = 3f32.sqrt() / 1024.0;
    let (a, b) = (-eye / d, (Vec3::ONE - eye) / d);
    let (enter, leave) = (a.min(b).max_element(), a.max(b).min_element().min(end));
    let (mut color, mut left) = ([0.0; 3], 1.0);
    for i in 0..((leave - enter).max(0.0) / step).ceil() as u32 {
        let (density, c) = f.sample(eye + d * (enter + 1e-5 + i as f32 * step), d);
        let w = left * (1.0 - (-density * step).exp());
        left -= w;
        for (sum, c) in color.iter_mut().zip(c) {
            *sum += c * w;
        }
    }
    color.map(|c| c * 255.0)
}

fn off(img: &igv_scene::Image, x: u32, y: u32, want: [f32; 3]) -> f32 {
    let p = pixel(img, x, y);
    want.iter().zip(p).map(|(w, p)| (w - f32::from(p)).abs()).fold(0.0, f32::max)
}

fn options() -> igv_scene::RenderOptions {
    igv_scene::RenderOptions {
        anti_aliasing: igv_scene::AntiAliasing::None,
        background: [0.0, 0.0, 0.0, 1.0],
        ..opts(SIZE, SIZE)
    }
}

#[test]
fn the_shader_agrees_with_the_cpu() {
    with_renderer(|r| {
        for width in [2, 4, 8] {
            let f = cloud(width);
            let img = render(r, &scene_of(f.clone()), &camera(), &options()).image;
            save_png(&format!("field_{width}"), &img);
            let mut seen = 0.0f32;
            for (x, y) in [(16, 16), (12, 14), (20, 13), (15, 20), (19, 19)] {
                let want = march(&f, ray(x, y), f32::MAX);
                println!("width {width} at {x} {y}: {want:?}, off by {}", off(&img, x, y, want));
                seen = seen.max(want[0].max(want[1]).max(want[2]));
                assert!(
                    off(&img, x, y, want) < 3.0,
                    "width {width} at {x} {y}: {:?}, want {want:?}",
                    pixel(&img, x, y)
                );
            }
            assert!(seen > 40.0, "width {width}: nothing to compare");
            assert_eq!(pixel(&img, 0, 0)[..3], [0; 3], "outside the cube");
        }
    });
}

/// Skipping what the occupancy grid calls empty changes nothing where it is right, and hides what it denies.
#[test]
fn empty_cells_are_skipped() {
    with_renderer(|r| {
        let mut f = cloud(4);
        let full = render(r, &scene_of(f.clone()), &camera(), &options()).image;
        f.occupancy = vec![0; OCCUPANCY_WORDS];
        let none = render(r, &scene_of(f.clone()), &camera(), &options()).image;
        assert_eq!(pixel(&none, 16, 16)[..3], [0; 3]);
        // The far half in z: the same as marching with everything nearer cut away.
        for (i, w) in f.occupancy.iter_mut().enumerate() {
            *w = if i < OCCUPANCY_WORDS / 2 { u32::MAX } else { 0 };
        }
        let half = render(r, &scene_of(f.clone()), &camera(), &options()).image;
        f.occupancy = vec![u32::MAX; OCCUPANCY_WORDS];
        f.clip.max[2] = 0.5;
        let cut = render(r, &scene_of(f), &camera(), &options()).image;
        for (x, y) in [(16, 16), (13, 15), (18, 18)] {
            let want = pixel(&cut, x, y).map(f32::from);
            let error = off(&half, x, y, [want[0], want[1], want[2]]);
            println!("{x} {y}: {want:?}, off by {error}");
            assert!(error < 3.0, "{x} {y}: off by {error}");
        }
        assert!(diff_pixels(&half, &full) > 100);
    });
}

/// A wall in the middle hides what lies behind it, and shows through what lies in front.
#[test]
fn meshes_and_fields_cover_each_other() {
    with_renderer(|r| {
        let f = cloud(4);
        let mut scene = scene_of(f.clone());
        let mut wall = plane(4.0, 0.0);
        wall.positions.iter_mut().for_each(|p| *p = [p[0], p[2], 0.5]);
        wall.normals = None;
        wall.indices.extend(wall.indices.clone().chunks(3).flat_map(|t| [t[0], t[2], t[1]]));
        scene.materials.push(igv_scene::PbrMaterial { unlit: true, ..matte([0.0, 0.0, 0.0, 1.0]) });
        scene.add_mesh(wall, Some(0));
        let o = igv_scene::RenderOptions { tone_mapping: igv_scene::ToneMapping::None, ..options() };
        let img = render(r, &scene, &camera(), &o).image;
        for (x, y) in [(16, 16), (13, 15), (18, 18)] {
            let d = ray(x, y);
            let want = march(&f, d, (0.5 - 2.4) / d.z);
            assert!(off(&img, x, y, want) < 4.0, "{x} {y}: {:?}, want {want:?}", pixel(&img, x, y));
        }
    });
}

/// In a window a new view is drawn coarsely first, and says so, then sharpens while it stays.
#[test]
fn a_window_sharpens_a_resting_view() {
    with_renderer(|r| {
        let scene = scene_of(cloud(4));
        let (dev, format) = (r.device().clone(), wgpu::TextureFormat::Rgba8Unorm);
        let size = 640;
        let tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let coarse =
            |m: &igv_scene::FrameMeta| m.approximations.iter().any(|a| a.contains("radiance field drawn at 1/"));
        // Nothing is measured yet, so the first guess comes from the size of the picture.
        let meta = r.render_to_view(&scene, &camera(), &options(), &view, format, size, size).unwrap();
        assert!(coarse(&meta) && r.field_refining());
        let mut frames = 1;
        while r.field_refining() {
            r.render_to_view(&scene, &camera(), &options(), &view, format, size, size).unwrap();
            frames += 1;
            assert!(frames < 6, "does not settle");
        }
        let meta = r.render_to_view(&scene, &camera(), &options(), &view, format, size, size).unwrap();
        assert!(!coarse(&meta) && !r.field_refining());
        // Pictures are always sharp.
        assert!(!coarse(&render(r, &scene, &camera(), &options()).meta));
    });
}
