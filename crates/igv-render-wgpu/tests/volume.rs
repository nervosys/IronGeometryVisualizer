//! Volume rendering (F3D `--volume`) on the wgpu backend.

mod common;

use common::*;
use igv_scene::{AlphaMode, MeshData, PbrMaterial, RenderOptions, ScalarArray, ScalarLocation, Scene, VolumeMesh};

/// The cube [-1, 1]^3 as 4^3 hexahedra (six tets each) with the point array `f` = x + 1 (0 to 2 across the cube).
fn ramp_cube() -> VolumeMesh {
    let n = 4usize;
    let mut v = VolumeMesh { name: "cube".into(), ..Default::default() };
    let mut f = Vec::new();
    for k in 0..=n {
        for j in 0..=n {
            for i in 0..=n {
                let p = [i, j, k].map(|c| -1.0 + 2.0 * c as f32 / n as f32);
                v.positions.push(p);
                f.push(p[0] + 1.0);
            }
        }
    }
    let id = |i: usize, j: usize, k: usize| (i + (n + 1) * (j + (n + 1) * k)) as u32;
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let c = [
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ];
                v.add_cell(12, &c).unwrap();
            }
        }
    }
    v.scalars.push(ScalarArray {
        name: "f".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: f,
        units: None,
    });
    v
}

/// A quad in the plane z = `z` facing +z, spanning x in [x0, x1] and y in [-2, 2].
fn quad(x0: f32, x1: f32, z: f32) -> MeshData {
    MeshData {
        name: "quad".into(),
        positions: vec![[x0, -2.0, z], [x1, -2.0, z], [x1, 2.0, z], [x0, 2.0, z]],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

fn volume_scene() -> Scene {
    let mut s = Scene::new("volume");
    s.add_volume(ramp_cube());
    s
}

fn vol_opts(volume: bool) -> RenderOptions {
    let mut o = opts(128, 128);
    o.volume = volume;
    o.colormap = "viridis".into();
    o.anti_aliasing = igv_scene::AntiAliasing::None;
    o.volume_resolution = 48;
    o
}

fn luma(p: [u8; 4]) -> u32 {
    u32::from(p[0]) * 2126 + u32::from(p[1]) * 7152 + u32::from(p[2]) * 722
}

#[test]
fn volume_is_drawn_and_inverse_flips_the_opacity() {
    with_renderer(|r| {
        let scene = volume_scene();
        let cam = camera_at([0.0; 3], 5.0);
        let off = render(r, &scene, &cam, &vol_opts(false));
        assert_eq!(coverage(&off.image, [0, 0, 0]), 0, "volumes are not drawn without --volume");

        // Colouring is forced: no array chosen, the first one (f) colours the volume.
        let on = render(r, &scene, &cam, &vol_opts(true));
        save_png("volume_ramp", &on.image);
        assert!(
            on.meta.approximations.iter().any(|a| a.starts_with("volume rendering: 'f' resampled")),
            "{:?}",
            on.meta.approximations
        );
        let frac = coverage(&on.image, [0, 0, 0]) as f32 / (128.0 * 128.0);
        assert!(frac > 0.5, "the cube fills most of the frame: {frac}");
        // The ramp runs along x: high values (right) are opaque and bright yellow, low values (left) faint.
        let (left, right) = (pixel(&on.image, 30, 64), pixel(&on.image, 98, 64));
        assert!(luma(right) > 4 * luma(left).max(1), "left {left:?} right {right:?}");
        assert!(right[0] > 120 && right[1] > 120, "yellow end of viridis: {right:?}");

        let mut io = vol_opts(true);
        io.volume_inverse = true;
        let inv = render(r, &scene, &cam, &io);
        save_png("volume_ramp_inverse", &inv.image);
        assert!(diff_pixels(&on.image, &inv.image) > 128 * 128 / 2);
        let (ileft, iright) = (pixel(&inv.image, 30, 64), pixel(&inv.image, 98, 64));
        assert!(luma(iright) * 4 < luma(right) * 3, "inverse: high values fainter {iright:?} vs {right:?}");
        assert!(luma(ileft) > luma(left), "inverse: low values opaque {ileft:?} vs {left:?}");

        // A custom opacity map: transparent everywhere except the top 10% of the range.
        let mut mo = vol_opts(true);
        mo.volume_opacity_map = vec![0.0, 0.0, 0.9, 0.0, 1.0, 1.0];
        let mapped = render(r, &scene, &cam, &mo);
        assert_eq!(pixel(&mapped.image, 30, 64)[..3], [0, 0, 0], "fully transparent below 0.9");
        assert!(luma(pixel(&mapped.image, 98, 64)) < luma(right), "less opaque than the ramp");

        // A fixed colouring range moves the colours (and the opacity, which follows the colouring range).
        let mut fo = vol_opts(true);
        fo.scalar_range = Some([0.0, 10.0]);
        let fixed = render(r, &scene, &cam, &fo);
        assert!(luma(pixel(&fixed.image, 98, 64)) < luma(right), "values in the bottom fifth of the range");

        // A missing array draws nothing, with a note.
        let mut mo = vol_opts(true);
        mo.scalar_coloring = Some("nope".into());
        let missing = render(r, &scene, &cam, &mo);
        assert_eq!(coverage(&missing.image, [0, 0, 0]), 0);
    });
}

#[test]
fn opaque_surfaces_occlude_and_clip_the_volume() {
    with_renderer(|r| {
        let cam = camera_at([0.0; 3], 5.0);
        let mut scene = volume_scene();
        scene.materials.push(matte([0.8, 0.1, 0.1, 1.0]));
        // In front of the volume over the left half, and through its middle over the right half.
        scene.add_mesh(quad(-2.0, 0.0, 1.5), Some(0));
        scene.add_mesh(quad(0.0, 2.0, 0.0), Some(0));
        let surfaces = render(r, &scene, &cam, &vol_opts(false));
        let both = render(r, &scene, &cam, &vol_opts(true));
        save_png("volume_occlusion", &both.image);
        // Left: the quad in front hides the volume completely.
        for y in [20, 64, 108] {
            assert_eq!(pixel(&both.image, 30, y), pixel(&surfaces.image, 30, y), "front quad at y {y}");
        }
        // Right: the front half of the volume lies over the quad (tinted), the back half is cut off by its depth.
        let mut vol_only = volume_scene();
        vol_only.touch();
        let alone = render(r, &vol_only, &cam, &vol_opts(true));
        let (b, s, a) = (pixel(&both.image, 98, 64), pixel(&surfaces.image, 98, 64), pixel(&alone.image, 98, 64));
        assert_ne!(b, s, "volume in front of the mid quad is visible");
        assert_ne!(b, a, "the mid quad shows through and the back half is hidden");

        // With a translucent mesh, the volume goes through the weighted blended OIT and stays visible.
        let mut glass = volume_scene();
        glass.materials.push(PbrMaterial {
            base_color: [0.2, 0.4, 1.0, 0.3],
            alpha_mode: AlphaMode::Blend,
            ..Default::default()
        });
        glass.add_mesh(quad(-2.0, 2.0, 1.5), Some(0));
        let oit = render(r, &glass, &cam, &vol_opts(true));
        save_png("volume_oit", &oit.image);
        assert!(oit.meta.approximations.iter().any(|a| a.starts_with("the volume joins the translucent meshes")));
        let glass_only = render(r, &glass, &cam, &vol_opts(false));
        assert!(luma(pixel(&oit.image, 98, 64)) > luma(pixel(&glass_only.image, 98, 64)), "volume seen through glass");
    });
}

#[test]
fn background_resample_matches_sync_and_caches_key() {
    with_renderer(|r| {
        let scene = volume_scene();
        let cam = camera_at([0.0; 3], 5.0);
        let o = vol_opts(true);

        // Fresh volume is not cached yet; run resampling on a worker thread and install it.
        let req = r.pending_volume_resample(&scene, &o).expect("initial volume resample must be pending");
        let key = req.key();
        let prepared = std::thread::spawn(move || req.run()).join().expect("worker join");
        assert_eq!(prepared.key(), key);
        r.install_volume_grid(prepared);
        assert!(r.pending_volume_resample(&scene, &o).is_none(), "installed grid must satisfy cache");

        let from_async = render(r, &scene, &cam, &o);

        // Force a fresh synchronous resample on an identical volume snapshot and compare hashes.
        let sync_scene = volume_scene();
        let from_sync = render(r, &sync_scene, &cam, &o);
        assert_eq!(
            from_async.image.hash(),
            from_sync.image.hash(),
            "off-thread resample must produce bit-identical pixels to synchronous resample"
        );

        // Changing resolution invalidates the cache and schedules a new request.
        let mut o_hi = o.clone();
        o_hi.volume_resolution = 64;
        assert!(r.pending_volume_resample(&scene, &o_hi).is_some(), "new resolution must miss cache");

        // Negative cache: an array present only on a mesh (not on the volume) caches its miss so the UI never loops.
        let mut mesh_only = volume_scene();
        let mut q = quad(-1.0, 1.0, 0.0);
        q.scalars.push(ScalarArray {
            name: "mesh_only".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: vec![0.0, 1.0, 2.0, 3.0],
            units: None,
        });
        mesh_only.add_mesh(q, None);
        let mut mo = vol_opts(true);
        mo.scalar_coloring = Some("mesh_only".into());
        let neg_req = r.pending_volume_resample(&mesh_only, &mo).expect("mesh-only array triggers initial check");
        let neg_prepared = std::thread::spawn(move || neg_req.run()).join().expect("worker join");
        r.install_volume_grid(neg_prepared);
        assert!(r.pending_volume_resample(&mesh_only, &mo).is_none(), "negative result must be cached");
        let frame = render(r, &mesh_only, &cam, &mo);
        assert!(
            frame.meta.approximations.iter().any(|a| a.contains("no volume carries the array 'mesh_only'")),
            "{:?}",
            frame.meta.approximations
        );
    });
}

#[test]
fn image_volume_renders_directly_and_hides_shell_mesh() {
    with_renderer(|r| {
        let mut scene = Scene::new("image-vol");
        // Synthetic opaque shell mesh covering [-1..1]^3 (tagged as the ImageVolume's shell_mesh).
        scene.materials.push(matte([0.9, 0.05, 0.05, 1.0]));
        scene.add_mesh(quad(-1.0, 1.0, 1.0), Some(0));

        // 8x8x8 regular image grid with an x-ramp from 0 (transparent left) to 1 (bright right).
        let mut vals = Vec::with_capacity(8 * 8 * 8);
        for _k in 0..8 {
            for _j in 0..8 {
                for i in 0..8 {
                    vals.push(i as f32 / 7.0);
                }
            }
        }
        scene.add_image_volume(igv_scene::ImageVolume {
            name: "scan".into(),
            dims: [8, 8, 8],
            origin: [-1.0, -1.0, -1.0],
            spacing: [2.0 / 7.0; 3],
            scalars: vec![ScalarArray {
                name: "intensity".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vals,
                units: None,
            }],
            shell_mesh: Some(0),
        });
        let cam = camera_at([0.0; 3], 5.0);
        // Without volume rendering, the opaque red shell mesh is visible across both left and right.
        let surf = render(r, &scene, &cam, &vol_opts(false));
        let sl = pixel(&surf.image, 36, 64);
        assert!(sl[0] > 80 && sl[2] < sl[0] / 3, "red shell mesh expected when volume off: {sl:?}");

        // With volume rendering enabled, the shell is hidden and the direct regular image grid is ray-marched.
        let vol = render(r, &scene, &cam, &vol_opts(true));
        assert!(
            vol.meta.approximations.iter().any(|a| a.contains("8x8x8 regular image grid")),
            "expected direct regular image grid note: {:?}",
            vol.meta.approximations
        );
        let (vl, vr) = (pixel(&vol.image, 30, 64), pixel(&vol.image, 98, 64));
        assert!(luma(vr) > 3 * luma(vl).max(1), "volume ramp left {vl:?} right {vr:?}");
        assert!(vr[0] > 120 && vr[1] > 120, "yellow end of viridis on right: {vr:?}");
    });
}
