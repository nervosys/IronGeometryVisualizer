use super::*;
use crate::scene::{ScalarArray, ScalarLocation};

/// A box of `n` hexahedra (each split into six tets) from `lo` to `hi`, stored relative to an off-centre origin.
/// `keep(i, j, k)` drops cells to make non-convex domains. Point array `f` = `field(p)`, vector array `v` = `(x, y,
/// 0)`, cell array `id` = the index of the source hexahedron.
fn hex_box(
    lo: [f64; 3],
    hi: [f64; 3],
    n: [usize; 3],
    field: impl Fn([f64; 3]) -> f64,
    keep: impl Fn(usize, usize, usize) -> bool,
) -> VolumeMesh {
    let origin = [10.0, -5.0, 3.0];
    let mut v = VolumeMesh { name: "box".into(), origin, ..Default::default() };
    let mut f = Vec::new();
    let mut vec = Vec::new();
    for k in 0..=n[2] {
        for j in 0..=n[1] {
            for i in 0..=n[0] {
                let p = [
                    lo[0] + (hi[0] - lo[0]) * i as f64 / n[0] as f64,
                    lo[1] + (hi[1] - lo[1]) * j as f64 / n[1] as f64,
                    lo[2] + (hi[2] - lo[2]) * k as f64 / n[2] as f64,
                ];
                v.positions.push([(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32]);
                f.push(field(p) as f32);
                vec.extend([p[0] as f32, p[1] as f32, 0.0]);
            }
        }
    }
    let id = |i: usize, j: usize, k: usize| (i + (n[0] + 1) * (j + (n[1] + 1) * k)) as u32;
    let mut cell_ids = Vec::new();
    let mut cell = 0.0f32;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                if keep(i, j, k) {
                    let ids = [
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i + 1, j + 1, k + 1),
                        id(i, j + 1, k + 1),
                    ];
                    let made = v.add_cell(12, &ids).unwrap();
                    cell_ids.extend(std::iter::repeat_n(cell, made));
                }
                cell += 1.0;
            }
        }
    }
    let arr = |name: &str, location, components, values| ScalarArray {
        name: name.into(),
        location,
        components,
        values,
        units: None,
    };
    v.scalars.push(arr("f", ScalarLocation::Point, 1, f));
    v.scalars.push(arr("v", ScalarLocation::Point, 3, vec));
    v.scalars.push(arr("id", ScalarLocation::Cell, 1, cell_ids));
    v
}

fn linear(p: [f64; 3]) -> f64 {
    1.0 + 2.0 * p[0] - 3.0 * p[1] + 0.5 * p[2]
}

#[test]
fn linear_field_is_resampled_exactly() {
    let v = Arc::new(hex_box([0.0, 0.0, 0.0], [2.0, 1.0, 0.5], [5, 3, 2], linear, |_, _, _| true));
    let g = resample_volumes(&[v], "f", false, None, 41).unwrap();
    assert_eq!(g.dims, [41, 21, 11], "spacing follows the longest side");
    assert_eq!(g.filled(), g.values.len(), "every node of a box is inside");
    for k in 0..g.dims[2] {
        for j in 0..g.dims[1] {
            for i in 0..g.dims[0] {
                let want = linear(g.position(i, j, k));
                let got = f64::from(g.values[g.index(i, j, k)]);
                assert!((got - want).abs() < 1e-4, "node {i},{j},{k}: {got} vs {want}");
            }
        }
    }
    let (lo, hi) = g.range.unwrap();
    assert!((f64::from(lo) - linear([0.0, 1.0, 0.0])).abs() < 1e-4);
    assert!((f64::from(hi) - linear([2.0, 0.0, 0.5])).abs() < 1e-4);
}

#[test]
fn samples_outside_every_tet_are_empty() {
    // An L: the cells with i >= 2 and j >= 2 are missing.
    let v = Arc::new(hex_box([0.0; 3], [4.0, 4.0, 1.0], [4, 4, 1], linear, |i, j, _| i < 2 || j < 2));
    let g = resample_volumes(&[v], "f", false, None, 33).unwrap();
    assert_eq!(g.dims, [33, 33, 9]);
    let mut empty = 0;
    for k in 0..g.dims[2] {
        for j in 0..g.dims[1] {
            for i in 0..g.dims[0] {
                let p = g.position(i, j, k);
                let x = g.values[g.index(i, j, k)];
                if p[0] > 2.0 + 1e-9 && p[1] > 2.0 + 1e-9 {
                    assert!(x.is_nan(), "node {p:?} lies in the missing quadrant");
                    empty += 1;
                } else {
                    assert!((f64::from(x) - linear(p)).abs() < 1e-4, "node {p:?}: {x}");
                }
            }
        }
    }
    assert_eq!(empty, 16 * 16 * 9);
    assert_eq!(g.filled(), g.values.len() - empty);
}

#[test]
fn cell_data_is_constant_per_cell_and_vectors_use_the_magnitude() {
    let v = Arc::new(hex_box([0.0; 3], [2.0, 1.0, 1.0], [4, 2, 2], linear, |_, _, _| true));
    // Nodes every quarter cell: the nodes strictly inside a hexahedron take its id.
    let g = resample_volumes(std::slice::from_ref(&v), "id", true, None, 17).unwrap();
    assert_eq!(g.dims, [17, 9, 9]);
    for (i, j, k) in [(1, 1, 1), (6, 3, 2), (15, 7, 7), (9, 5, 3)] {
        let p = g.position(i, j, k);
        let cell = (p[0] / 0.5).floor() + 4.0 * ((p[1] / 0.5).floor() + 2.0 * (p[2] / 0.5).floor());
        assert_eq!(f64::from(g.values[g.index(i, j, k)]), cell, "node {p:?}");
    }
    // The magnitude of (x, y, 0) at nodes on mesh vertices; a component interpolates linearly everywhere.
    let g = resample_volumes(std::slice::from_ref(&v), "v", false, None, 5).unwrap();
    assert_eq!(g.dims, [5, 3, 3]);
    for (i, j, k) in [(0, 0, 0), (4, 2, 2), (3, 1, 2), (1, 2, 0)] {
        let p = g.position(i, j, k);
        let want = (p[0] * p[0] + p[1] * p[1]).sqrt();
        assert!((f64::from(g.values[g.index(i, j, k)]) - want).abs() < 1e-5, "node {p:?}");
    }
    let g = resample_volumes(std::slice::from_ref(&v), "v", false, Some(1), 9).unwrap();
    for (i, j, k) in [(1, 1, 1), (7, 3, 2), (2, 4, 4)] {
        let p = g.position(i, j, k);
        assert!((f64::from(g.values[g.index(i, j, k)]) - p[1]).abs() < 1e-5, "node {p:?}");
    }
    // A cell array asked for as point data is still found (the other field), as the renderer does for meshes.
    assert!(resample_volumes(std::slice::from_ref(&v), "id", false, None, 9).is_some());
    assert!(resample_volumes(&[v], "nope", false, None, 9).is_none());
}

#[test]
fn volumes_without_the_array_are_left_out() {
    let a = Arc::new(hex_box([0.0; 3], [1.0; 3], [1, 1, 1], linear, |_, _, _| true));
    let mut b = hex_box([3.0, 0.0, 0.0], [4.0, 1.0, 1.0], [1, 1, 1], linear, |_, _, _| true);
    b.scalars.retain(|s| s.name != "f");
    let g = resample_volumes(&[a.clone(), Arc::new(b.clone())], "f", false, None, 16).unwrap();
    assert!((g.max[0] - 1.0).abs() < 1e-6, "the grid covers the volume with the array only");
    // Both volumes with the array: one grid over both, empty in the gap.
    let mut b2 = b;
    b2.scalars.push(a.scalars[0].clone());
    let g = resample_volumes(&[a, Arc::new(b2)], "f", false, None, 17).unwrap();
    assert_eq!(g.dims[0], 17);
    assert!(g.values[g.index(8, 2, 2)].is_nan(), "x = 2 is between the volumes");
    assert!(!g.values[g.index(14, 2, 2)].is_nan());
}

#[test]
fn grid_dims_follow_the_longest_side() {
    let b = Aabb { min: [0.0; 3], max: [10.0, 5.0, 1.0] };
    assert_eq!(grid_dims(&b, 101), Some([101, 51, 11]));
    assert_eq!(grid_dims(&b, 3), Some([3, 2, 2]), "every axis keeps two nodes");
    let capped = grid_dims(&b, 100_000).unwrap();
    assert_eq!(capped[0], MAX_RESOLUTION, "capped");
    assert!((256..=257).contains(&capped[1]) && capped[2] == 52, "{capped:?}");
    assert_eq!(grid_dims(&Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0] }, 64), None, "flat");
    assert_eq!(grid_dims(&Aabb::EMPTY, 64), None);
}

#[test]
fn opacity_table_follows_f3d() {
    let n = OPACITY_TABLE_SIZE - 1;
    let ramp = opacity_table(&[0.0, 0.0, 1.0, 1.0], false);
    assert_eq!(ramp.len(), OPACITY_TABLE_SIZE);
    assert_eq!((ramp[0], ramp[n]), (0.0, 1.0));
    assert!((ramp[n / 2] - 0.498).abs() < 0.01);
    let inv = opacity_table(&[0.0, 0.0, 1.0, 1.0], true);
    assert_eq!((inv[0], inv[n]), (1.0, 0.0));
    // Empty or odd maps fall back to the ramp; inverted too.
    assert_eq!(opacity_table(&[], false), ramp);
    assert_eq!(opacity_table(&[0.5], true), inv);
    assert!(!opacity_map_valid(&[0.5]) && !opacity_map_valid(&[]) && opacity_map_valid(&[0.0, 1.0]));
    // Constant beyond the end points, linear between them, in value order whatever the input order.
    let m = opacity_table(&[0.75, 0.2, 0.25, 0.8], false);
    assert!((m[0] - 0.8).abs() < 1e-6 && (m[n] - 0.2).abs() < 1e-6);
    assert!((m[n / 2] - 0.5).abs() < 0.01);
    // A single point is a constant.
    assert!(opacity_table(&[0.3, 0.4], false).iter().all(|&o| (o - 0.4).abs() < 1e-6));
}

#[test]
fn scene_bounds_and_arrays_include_volumes_on_request() {
    let mut s = crate::Scene::new("volume only");
    s.add_volume(hex_box([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1], linear, |_, _, _| true));
    assert!(s.bounds().is_empty(), "volumes have no instances");
    assert!(s.view_bounds(false).is_empty());
    let b = s.view_bounds(true);
    assert!((b.max[0] - 2.0).abs() < 1e-6 && b.min[1].abs() < 1e-6, "{b:?}");
    assert!(crate::coloring::collect_arrays(&s).is_empty());
    let names: Vec<_> = crate::coloring::collect_arrays_with(&s, true).into_iter().map(|a| (a.name, a.cells)).collect();
    assert_eq!(names, [("f".to_string(), false), ("id".to_string(), true), ("v".to_string(), false)]);
}

/// Resampling speed on about a million tetrahedra (`cargo test -p igv-scene -- --ignored resample_speed
/// --nocapture`; build igv-scene optimised for meaningful numbers).
#[test]
#[ignore]
fn resample_speed() {
    let v = Arc::new(hex_box([0.0; 3], [1.0, 1.0, 1.0], [56, 56, 56], linear, |_, _, _| true));
    for res in [128, 192, 256] {
        let t0 = std::time::Instant::now();
        let g = resample_volumes(std::slice::from_ref(&v), "f", false, None, res).unwrap();
        println!(
            "{} tets -> {:?} grid ({} filled) in {:.0} ms",
            v.tets.len(),
            g.dims,
            g.filled(),
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

#[test]
fn image_volume_direct_grid_downsampling_and_merge() {
    let mut vals = Vec::new();
    for k in 0..4u32 {
        for j in 0..5u32 {
            for i in 0..6u32 {
                vals.push((i + 2 * j + 3 * k) as f32);
            }
        }
    }
    let iv = ImageVolume {
        name: "scan".into(),
        dims: [6, 5, 4],
        origin: [1.0, 2.0, 3.0],
        spacing: [0.5, 0.5, 1.0],
        scalars: vec![
            ScalarArray { name: "I".into(), location: ScalarLocation::Point, components: 1, values: vals, units: None },
            ScalarArray {
                name: "C".into(),
                location: ScalarLocation::Cell,
                components: 1,
                values: (0..5 * 4 * 3).map(|x| x as f32).collect(),
                units: None,
            },
        ],
        shell_mesh: Some(0),
    };
    let b = iv.bounds();
    assert!((b.min[0] - 1.0).abs() < 1e-9 && (b.max[0] - 3.5).abs() < 1e-9 && (b.max[2] - 6.0).abs() < 1e-9);
    let arc = Arc::new(iv);

    // Direct upload without resampling when max_dim >= dims.
    let g = image_volume_grid(std::slice::from_ref(&arc), "I", false, None, 16).unwrap();
    assert_eq!(g.dims, [6, 5, 4]);
    assert_eq!(g.range, Some((0.0, 5.0 + 8.0 + 9.0)));
    assert_eq!(g.values[g.index(3, 2, 1)], 10.0);

    // Trilinear downsampling when max_dim < longest dim preserves linear field endpoints.
    let ds = image_volume_grid(std::slice::from_ref(&arc), "I", false, None, 3).unwrap();
    assert_eq!(ds.dims, [3, 3, 2]);
    assert!((ds.values[ds.index(0, 0, 0)] - 0.0).abs() < 1e-5);
    assert!((ds.values[ds.index(2, 2, 1)] - 22.0).abs() < 1e-5);

    // Cell data uses (dims - 1).
    let cg = image_volume_grid(std::slice::from_ref(&arc), "C", true, None, 16).unwrap();
    assert_eq!(cg.dims, [5, 4, 3]);
    assert_eq!(cg.range, Some((0.0, 59.0)));

    // Scene bounds, arrays, and merge shell_mesh rebasing.
    let mut s0 = crate::Scene::new("base");
    s0.add_mesh(crate::MeshData::default(), None);
    let mut s1 = crate::Scene::new("vol");
    s1.add_mesh(crate::MeshData::default(), None);
    s1.add_image_volume((*arc).clone());
    assert!(s1.has_volumes());
    assert_eq!(crate::coloring::collect_arrays_with(&s1, true).len(), 2);
    s0.merge(s1);
    assert_eq!(s0.image_volumes.len(), 1);
    assert_eq!(s0.image_volumes[0].shell_mesh, Some(1));
}
