use super::*;
use crate::scene::{MeshData, ScalarArray, ScalarLocation};

fn arr(name: &str, location: ScalarLocation, components: u32, values: Vec<f32>) -> ScalarArray {
    ScalarArray { name: name.into(), location, components, values, units: None }
}

/// Unit square in z = `z`, two triangles wound counter-clockwise seen from +z, with field "f" = x and U = (0,0,2).
fn square(name: &str, z: f32) -> MeshData {
    let positions = vec![[0.0, 0.0, z], [1.0, 0.0, z], [1.0, 1.0, z], [0.0, 1.0, z]];
    MeshData {
        name: name.into(),
        scalars: vec![
            arr("f", ScalarLocation::Point, 1, positions.iter().map(|p| p[0]).collect()),
            arr("U", ScalarLocation::Point, 3, [0.0, 0.0, 2.0].repeat(4)),
        ],
        positions,
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn unit_square() {
    let m = square("s", 0.0);
    let r = patch_report("s", &[&m], &names(&["f"])).unwrap();
    assert!((r.area - 1.0).abs() < 1e-12);
    assert_eq!(r.triangles, 2);
    assert!((r.centroid[0] - 0.5).abs() < 1e-9 && (r.centroid[1] - 0.5).abs() < 1e-9 && r.centroid[2] == 0.0);
    let f = &r.fields[0];
    assert!((f.mean - 0.5).abs() < 1e-9, "{}", f.mean);
    assert_eq!((f.min, f.max), (0.0, 1.0));
    assert!(f.flux.is_none() && f.mean_vector.is_none());
}

#[test]
fn flux_follows_the_winding() {
    let m = square("s", 0.0);
    let r = patch_report("s", &[&m], &names(&["U"])).unwrap();
    let u = &r.fields[0];
    assert!((u.flux.unwrap() - 2.0).abs() < 1e-9, "{:?}", u.flux);
    assert!((u.mean - 2.0).abs() < 1e-9);
    assert_eq!((u.min, u.max), (2.0, 2.0));
    let mv = u.mean_vector.unwrap();
    assert!(mv[0].abs() < 1e-12 && mv[1].abs() < 1e-12 && (mv[2] - 2.0).abs() < 1e-9);

    // reversed winding: the normal points to -z
    let mut rev = square("s", 0.0);
    rev.indices = vec![0, 2, 1, 0, 3, 2];
    let r = patch_report("s", &[&rev], &names(&["U"])).unwrap();
    assert!((r.fields[0].flux.unwrap() + 2.0).abs() < 1e-9);

    // a tangential field carries no flux
    let mut t = square("s", 0.0);
    t.scalars[1].values = [1.0, 0.0, 0.0].repeat(4);
    let r = patch_report("s", &[&t], &names(&["U"])).unwrap();
    assert!(r.fields[0].flux.unwrap().abs() < 1e-12);
}

#[test]
fn linear_point_data_is_integrated_exactly() {
    // f = x over a 2 x 3 rectangle: integral = 3 * (2^2/2) = 6, mean = 1
    let mut m = square("s", 0.0);
    m.positions = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 3.0, 0.0]];
    m.scalars[0].values = m.positions.iter().map(|p| p[0]).collect();
    let r = patch_report("s", &[&m], &names(&["f"])).unwrap();
    assert!((r.area - 6.0).abs() < 1e-12);
    assert!((r.fields[0].mean - 1.0).abs() < 1e-9);
    // and the origin only shifts the centroid
    m.origin = [100.0, 0.0, 5.0];
    let r = patch_report("s", &[&m], &names(&["f"])).unwrap();
    assert!((r.centroid[0] - 101.0).abs() < 1e-9 && (r.centroid[2] - 5.0).abs() < 1e-9);
}

#[test]
fn inlet_outlet_difference() {
    let mut inlet = square("inlet", 0.0);
    let mut outlet = square("outlet", 1.0);
    inlet.scalars.push(arr("p", ScalarLocation::Point, 1, vec![100.0, 100.0, 110.0, 110.0]));
    outlet.scalars.push(arr("p", ScalarLocation::Point, 1, vec![40.0; 4]));
    let f = names(&["p"]);
    let a = patch_report("inlet", &[&inlet], &f).unwrap();
    let b = patch_report("outlet", &[&outlet], &f).unwrap();
    assert!((a.fields[0].mean - 105.0).abs() < 1e-9);
    assert!((b.fields[0].mean - 40.0).abs() < 1e-9);
    assert_eq!(b.centroid[2], 1.0);
    let d = mean_difference(&a, &b);
    assert_eq!(d.len(), 1);
    assert_eq!(d[0].0, "p");
    assert!((d[0].1 - 65.0).abs() < 1e-9);
}

#[test]
fn cell_data_is_constant_per_triangle() {
    // two triangles of equal area with values 1 and 3
    let mut m = square("s", 0.0);
    m.scalars.push(arr("c", ScalarLocation::Cell, 1, vec![1.0, 3.0]));
    m.scalars.push(arr("Uc", ScalarLocation::Cell, 3, vec![0.0, 0.0, 1.0, 0.0, 0.0, 3.0]));
    let r = patch_report("s", &[&m], &names(&["c", "Uc"])).unwrap();
    assert!((r.fields[0].mean - 2.0).abs() < 1e-9);
    assert_eq!((r.fields[0].min, r.fields[0].max), (1.0, 3.0));
    assert_eq!(r.fields[0].location, ScalarLocation::Cell);
    // flux = 1 * 0.5 + 3 * 0.5
    assert!((r.fields[1].flux.unwrap() - 2.0).abs() < 1e-9);
    // unequal areas weigh the mean: triangle 0 has area 0.5, triangle 1 (0,0),(0,1),(-2,1) has area 1
    let mut m = square("s", 0.0);
    m.positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-2.0, 1.0, 0.0]];
    m.scalars = vec![arr("c", ScalarLocation::Cell, 1, vec![1.0, 4.0])];
    let r = patch_report("s", &[&m], &names(&["c"])).unwrap();
    assert!((r.area - 1.5).abs() < 1e-9);
    assert!((r.fields[0].mean - (1.0 * 0.5 + 4.0 * 1.0) / 1.5).abs() < 1e-9);
}

#[test]
fn several_meshes_make_one_patch_and_errors_are_clear() {
    let a = square("a", 0.0);
    let b = square("b", 0.0);
    let r = patch_report("both", &[&a, &b], &names(&["f"])).unwrap();
    assert_eq!((r.meshes, r.triangles), (2, 4));
    assert!((r.area - 2.0).abs() < 1e-12);
    assert!((r.fields[0].mean - 0.5).abs() < 1e-9);
    let e = patch_report("a", &[&a], &names(&["nope"])).unwrap_err();
    assert!(e.contains("no array named 'nope'"), "{e}");
    // no triangles: zero area, NaN statistics
    let empty = MeshData { name: "e".into(), ..Default::default() };
    let r = patch_report("e", &[&empty], &names(&[])).unwrap();
    assert_eq!(r.area, 0.0);
    assert!(r.centroid[0].is_nan());
}
