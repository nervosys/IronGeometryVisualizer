use super::*;
use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::volume::VolumeMesh;

/// Unit square in z = 0 as two triangles (counter-clockwise from +z). p = x, U = (3, 4, 12) at the points, c = [1, 3]
/// per triangle, and a point array with a space in its name.
fn square() -> MeshData {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let arr = |name: &str, location, components, values: Vec<f32>| ScalarArray {
        name: name.into(),
        location,
        components,
        values,
        units: None,
    };
    MeshData {
        name: "sq".into(),
        origin: [10.0, 0.0, 0.0],
        scalars: vec![
            arr("p", ScalarLocation::Point, 1, positions.iter().map(|p| p[0]).collect()),
            arr("U", ScalarLocation::Point, 3, [3.0, 4.0, 12.0].repeat(4)),
            arr("c", ScalarLocation::Cell, 1, vec![1.0, 3.0]),
            arr("U magnitude", ScalarLocation::Point, 1, vec![5.0; 4]),
        ],
        positions,
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

fn run(expr: &str, loc: Option<ScalarLocation>) -> Result<Vec<f32>, CalcError> {
    let mut m = square();
    calculate_mesh(&mut m, expr, "r", loc)?;
    Ok(m.scalars.iter().find(|s| s.name == "r").unwrap().values.clone())
}

fn scalar(expr: &str) -> f32 {
    run(expr, None).unwrap()[0]
}

fn err(expr: &str) -> CalcError {
    run(expr, None).unwrap_err()
}

#[test]
fn precedence_and_associativity() {
    assert_eq!(scalar("2+3*4^2"), 50.0);
    assert_eq!(scalar("(2+3)*4"), 20.0);
    assert_eq!(scalar("10-4-3"), 3.0);
    assert_eq!(scalar("100/10/5"), 2.0);
    assert_eq!(scalar("2^3^2"), 512.0);
    assert_eq!(scalar("2^-1"), 0.5);
    assert_eq!(scalar("1e2 + .5"), 100.5);
    assert_eq!(scalar("  7  "), 7.0);
}

#[test]
fn unary_minus() {
    assert_eq!(scalar("-3"), -3.0);
    assert_eq!(scalar("--3"), 3.0);
    assert_eq!(scalar("-2^2"), -4.0);
    assert_eq!(scalar("2*-3"), -6.0);
    assert_eq!(scalar("-(1+2)"), -3.0);
    assert_eq!(run("-U", None).unwrap()[..3], [-3.0, -4.0, -12.0]);
}

#[test]
fn functions() {
    assert_eq!(scalar("sqrt(16)"), 4.0);
    assert_eq!(scalar("abs(-2.5)"), 2.5);
    assert_eq!(scalar("min(3, 1)"), 1.0);
    assert_eq!(scalar("max(3, 1)"), 3.0);
    assert_eq!(scalar("pow(2, 10)"), 1024.0);
    assert_eq!(scalar("sin(0)"), 0.0);
    assert_eq!(scalar("cos(0)"), 1.0);
    assert_eq!(scalar("tan(0)"), 0.0);
    assert_eq!(scalar("exp(0)"), 1.0);
    assert_eq!(scalar("log(1)"), 0.0);
    assert!((scalar("sin(1)^2 + cos(1)^2") - 1.0).abs() < 1e-6);
    assert!(scalar("log(-1)").is_nan(), "domain errors give NaN, not an error");
    assert!(scalar("1/0").is_infinite());
}

#[test]
fn vector_operations() {
    assert_eq!(run("mag(U)", None).unwrap(), vec![13.0; 4]);
    assert_eq!(run("dot(U, vec(1,0,0))", None).unwrap(), vec![3.0; 4]);
    assert_eq!(run("dot(U, U)", None).unwrap(), vec![169.0; 4]);
    // U x z = (4, -3, 0)
    let c = run("cross(U, vec(0,0,1))", None).unwrap();
    assert_eq!(c.len(), 12);
    assert_eq!(c[..3], [4.0, -3.0, 0.0]);
    assert_eq!(run("U.y", None).unwrap(), vec![4.0; 4]);
    assert_eq!(run("U[2]", None).unwrap(), vec![12.0; 4]);
    assert_eq!(run("cross(U, vec(0,0,1)).x", None).unwrap(), vec![4.0; 4]);
    assert_eq!(run("2*U - U", None).unwrap()[..3], [3.0, 4.0, 12.0]);
    assert_eq!(run("U/2 + vec(1,1,1)", None).unwrap()[..3], [2.5, 3.0, 7.0]);
    // vec() takes expressions
    assert_eq!(run("vec(x, 2*y, 5)", None).unwrap()[3..6], [11.0, 0.0, 5.0]);
    // a vector result has three components
    let mut m = square();
    let info = calculate_mesh(&mut m, "U*2", "V", None).unwrap();
    assert_eq!(info.components, 3);
    assert_eq!(info.count, 4);
    assert_eq!(info.range, Some((26.0, 26.0)));
    assert_eq!(m.scalars.last().unwrap().components, 3);
}

#[test]
fn coordinates_include_the_origin() {
    // origin is (10, 0, 0)
    assert_eq!(run("x", None).unwrap(), vec![10.0, 11.0, 11.0, 10.0]);
    assert_eq!(run("y + z", None).unwrap(), vec![0.0, 0.0, 1.0, 1.0]);
    assert_eq!(run("p + y", None).unwrap(), vec![0.0, 1.0, 2.0, 1.0]);
}

#[test]
fn quoted_names() {
    assert_eq!(run("\"p\" * 2", None).unwrap(), vec![0.0, 2.0, 2.0, 0.0]);
    assert_eq!(run("'U magnitude' + 1", None).unwrap(), vec![6.0; 4]);
    assert_eq!(run("\"U\".z", None).unwrap(), vec![12.0; 4]);
    let e = err("'nope' + 1");
    assert_eq!(e.position, Some(1));
    assert!(e.message.contains("no array named 'nope'") && e.message.contains("U magnitude"), "{e}");
}

#[test]
fn errors_carry_positions() {
    let e = err("2 + ");
    assert_eq!(e.position, Some(5), "{e}");
    assert!(e.to_string().contains("at position 5"));
    assert_eq!(err("2 $ 3").position, Some(3));
    assert_eq!(err("foo(1)").position, Some(1));
    assert!(err("foo(1)").message.contains("unknown function 'foo'"));
    assert_eq!(err("1 + sqrt(1, 2)").position, Some(5));
    assert!(err("1 + sqrt(1, 2)").message.contains("takes 1 argument"));
    assert_eq!(err("(1 + 2").position, Some(7));
    assert_eq!(err("2 3").position, Some(3));
    assert_eq!(err("").position, Some(1));
    assert_eq!(err("'abc").position, Some(1));
    assert_eq!(err("1 + q").position, Some(5));
    // type errors point at the operator or the offending argument
    let e = err("1 + U");
    assert_eq!(e.position, Some(3));
    assert!(e.message.contains("a scalar and a vector"), "{e}");
    assert_eq!(err("U * U").position, Some(3));
    assert!(err("U * U").message.contains("dot or cross"));
    assert_eq!(err("sqrt(U)").position, Some(6));
    assert_eq!(err("dot(U, 2)").position, Some(8));
    assert_eq!(err("p.x").position, Some(2));
    assert_eq!(err("U.w").position, Some(3));
    assert_eq!(err("U[3]").position, Some(3));
    assert_eq!(err("U^2").position, Some(2));
    assert!(calculate_mesh(&mut square(), "1", " ", None).is_err());
}

#[test]
fn point_and_cell_locations() {
    let mut m = square();
    // c alone is cell data and the result is per cell
    let info = calculate_mesh(&mut m, "c * 2", "r", None).unwrap();
    assert_eq!((info.location, info.count), (ScalarLocation::Cell, 2));
    assert_eq!(m.scalars.last().unwrap().values, vec![2.0, 6.0]);
    // p alone is per point
    let info = calculate_mesh(&mut m, "p", "r2", None).unwrap();
    assert_eq!((info.location, info.count), (ScalarLocation::Point, 4));

    // mixing needs a location, and the error points at the clashing operand
    let e = err("p + c");
    assert_eq!(e.position, Some(5));
    assert!(e.message.contains("mixes point and cell data") && e.message.contains("location"), "{e}");
    assert!(run("x + c", None).is_err(), "coordinates are point data");

    // cell: p averaged over each triangle's vertices (2/3, 1/3)
    let r = run("p + c", Some(ScalarLocation::Cell)).unwrap();
    assert!((r[0] - (1.0 + 2.0 / 3.0)).abs() < 1e-6 && (r[1] - (3.0 + 1.0 / 3.0)).abs() < 1e-6, "{r:?}");
    // point: c averaged over the triangles using each point
    assert_eq!(run("c", Some(ScalarLocation::Point)).unwrap(), vec![2.0, 1.0, 2.0, 3.0]);
    // coordinates at cells are centroids: triangle 0 has x = 10, 11, 11
    let r = run("x + c", Some(ScalarLocation::Cell)).unwrap();
    assert!((r[0] - (10.0 + 2.0 / 3.0 + 1.0)).abs() < 1e-5, "{r:?}");
    // vector arrays average component-wise
    let r = run("U", Some(ScalarLocation::Cell)).unwrap();
    assert_eq!(r, vec![3.0, 4.0, 12.0, 3.0, 4.0, 12.0]);
    // constants only: per point unless asked
    assert_eq!(run("1", None).unwrap().len(), 4);
    assert_eq!(run("1", Some(ScalarLocation::Cell)).unwrap().len(), 2);
}

#[test]
fn results_replace_same_name_and_location() {
    let mut m = square();
    let n = m.scalars.len();
    calculate_mesh(&mut m, "p", "r", None).unwrap();
    calculate_mesh(&mut m, "p * 2", "r", None).unwrap();
    assert_eq!(m.scalars.len(), n + 1);
    assert_eq!(m.scalars.last().unwrap().values, vec![0.0, 2.0, 2.0, 0.0]);
    // a cell result of the same name is a separate array
    calculate_mesh(&mut m, "c", "r", None).unwrap();
    assert_eq!(m.scalars.len(), n + 2);
}

#[test]
fn ambiguous_names_need_a_location() {
    let mut m = square();
    m.scalars.push(ScalarArray {
        name: "p".into(),
        location: ScalarLocation::Cell,
        components: 1,
        values: vec![7.0, 9.0],
        units: None,
    });
    let e = calculate_mesh(&mut m, "p", "r", None).unwrap_err();
    assert!(e.message.contains("both point and cell"), "{e}");
    calculate_mesh(&mut m, "p", "r", Some(ScalarLocation::Cell)).unwrap();
    assert_eq!(m.scalars.last().unwrap().values, vec![7.0, 9.0]);
}

#[test]
fn volume_target() {
    let mut v = VolumeMesh { name: "tet".into(), ..Default::default() };
    v.positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    v.add_tet([0, 1, 2, 3]);
    v.scalars.push(ScalarArray {
        name: "T".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: vec![1.0, 2.0, 3.0, 4.0],
        units: None,
    });
    let info = calculate_volume(&mut v, "T*2 + x + y + z", "r", None).unwrap();
    assert_eq!(info.count, 4);
    assert_eq!(v.scalars.last().unwrap().values, vec![2.0, 5.0, 7.0, 9.0]);
    let info = calculate_volume(&mut v, "T", "avg", Some(ScalarLocation::Cell)).unwrap();
    assert_eq!(info.count, 1);
    assert_eq!(v.scalars.last().unwrap().values, vec![2.5]);
}

#[test]
fn cell_data_averages_once_per_source_cell() {
    // Two unit hexes side by side with cell values 0 and 1. Each splits into six tets around its 0-6 diagonal, so
    // counting tets would weight the shared face's corners 3:1 one way or the other; every shared corner must get 0.5.
    let mut v = VolumeMesh { name: "hexes".into(), ..Default::default() };
    for x in 0..3 {
        for (y, z) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            v.positions.push([x as f32, y as f32, z as f32]);
        }
    }
    // Point index of (x, y, z) in the order above.
    let id = |x: u32, y: u32, z: u32| {
        x * 4 + [(0, 0), (1, 0), (1, 1), (0, 1)].iter().position(|&c| c == (y, z)).unwrap() as u32
    };
    for x in 0..2 {
        let hex = [
            id(x, 0, 0),
            id(x + 1, 0, 0),
            id(x + 1, 1, 0),
            id(x, 1, 0),
            id(x, 0, 1),
            id(x + 1, 0, 1),
            id(x + 1, 1, 1),
            id(x, 1, 1),
        ];
        assert_eq!(v.add_cell(12, &hex), Some(6));
    }
    assert_eq!(v.source_cell, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
    let values = [vec![0.0; 6], vec![1.0; 6]].concat();
    v.scalars.push(ScalarArray {
        name: "c".into(),
        location: ScalarLocation::Cell,
        components: 1,
        values,
        units: None,
    });
    calculate_volume(&mut v, "c", "p", Some(ScalarLocation::Point)).unwrap();
    let p = &v.scalars.last().unwrap().values;
    for (y, z) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
        assert_eq!(p[id(1, y, z) as usize], 0.5, "shared corner (1, {y}, {z})");
        assert_eq!(p[id(0, y, z) as usize], 0.0);
        assert_eq!(p[id(2, y, z) as usize], 1.0);
    }
}

#[test]
fn hostile_expressions_are_rejected_not_overflowed() {
    let deep = format!("{}1{}", "(".repeat(200), ")".repeat(200));
    assert!(err(&deep).message.contains("nests deeper"), "{}", err(&deep));
    let minus = format!("{}1", "-".repeat(200));
    assert!(err(&minus).message.contains("nests deeper"), "{}", err(&minus));
    let signs = format!("{}1", "-".repeat(100_000));
    assert!(err(&signs).message.contains("longer than"), "{}", err(&signs));
    let long = vec!["1"; 5000].join("+");
    assert!(err(&long).message.contains("longer than"), "{}", err(&long));
    // Ordinary nesting still works.
    assert_eq!(scalar(&format!("{}2{}", "(".repeat(50), ")".repeat(50))), 2.0);
}

#[test]
fn bad_array_lengths_are_reported() {
    let mut m = square();
    m.scalars[0].values.pop();
    let e = calculate_mesh(&mut m, "p", "r", None).unwrap_err();
    assert!(e.message.contains("3 values"), "{e}");
    let mut m = square();
    m.scalars[0].components = 2;
    m.scalars[0].values = vec![0.0; 8];
    let e = calculate_mesh(&mut m, "p", "r", None).unwrap_err();
    assert!(e.message.contains("2 components"), "{e}");
}

// -------------------------------------------------------------------------------------------------------------------
// Vector calculus

/// `n`^3 hexahedra (each split into six tetrahedra) on `[0, 1]^3` with a point vector "U" = `f(x, y, z)`.
fn hex_grid(n: u32, f: impl Fn(f64, f64, f64) -> [f64; 3]) -> VolumeMesh {
    let m = n + 1;
    let id = |i: u32, j: u32, k: u32| i + m * (j + m * k);
    let mut v = VolumeMesh { name: "grid".into(), ..Default::default() };
    for k in 0..m {
        for j in 0..m {
            for i in 0..m {
                v.positions.push([i as f32 / n as f32, j as f32 / n as f32, k as f32 / n as f32]);
            }
        }
    }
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
    let u = v.positions.iter().flat_map(|p| f(p[0].into(), p[1].into(), p[2].into()).map(|c| c as f32)).collect();
    v.scalars.push(ScalarArray {
        name: "U".into(),
        location: ScalarLocation::Point,
        components: 3,
        values: u,
        units: None,
    });
    v
}

fn vol_calc(v: &mut VolumeMesh, expr: &str, loc: Option<ScalarLocation>) -> Vec<f32> {
    let info = calculate_volume(v, expr, "r", loc).unwrap_or_else(|e| panic!("{expr}: {e}"));
    v.scalars.iter().find(|s| s.name == "r" && s.location == info.location).unwrap().values.clone()
}

fn all_near(vals: &[f32], want: &[f32], tol: f32) {
    assert!(!vals.is_empty());
    for (i, t) in vals.chunks_exact(want.len()).enumerate() {
        for (a, b) in t.iter().zip(want) {
            assert!((a - b).abs() <= tol, "tuple {i}: {t:?}, want {want:?}");
        }
    }
}

#[test]
fn grad_of_a_linear_scalar_is_exact_and_constant() {
    let mut v = hex_grid(3, |x, y, z| [2.0 * x + 3.0 * y - z + 1.0, 0.0, 0.0]);
    v.origin = [5.0, -2.0, 1.0];
    for loc in [None, Some(ScalarLocation::Cell)] {
        let g = vol_calc(&mut v, "grad(U.x)", loc);
        assert_eq!(g.len(), if loc.is_none() { 64 * 3 } else { 27 * 6 * 3 });
        all_near(&g, &[2.0, 3.0, -1.0], 1e-5);
    }
    // coordinates (origin included) and an expression inside the call
    all_near(&vol_calc(&mut v, "grad(2*x + 3*y - z)", None), &[2.0, 3.0, -1.0], 1e-5);
    all_near(&vol_calc(&mut v, "grad(U.x * 2 - x)", None), &[3.0, 6.0, -2.0], 1e-5);
    // the curl of a gradient vanishes and nested derivatives work
    all_near(&vol_calc(&mut v, "curl(grad(U.x))", None), &[0.0, 0.0, 0.0], 1e-4);
    let info = calculate_volume(&mut v, "grad(U.x)", "g", None).unwrap();
    assert_eq!((info.components, info.location), (3, ScalarLocation::Point));
}

#[test]
fn rigid_rotation_has_vorticity_and_no_divergence() {
    let mut v = hex_grid(3, |x, y, _| [-y, x, 0.0]);
    for loc in [None, Some(ScalarLocation::Cell)] {
        all_near(&vol_calc(&mut v, "curl(U)", loc), &[0.0, 0.0, 2.0], 1e-5);
        all_near(&vol_calc(&mut v, "div(U)", loc), &[0.0], 1e-5);
        // |Omega|^2 = 2, S = 0
        all_near(&vol_calc(&mut v, "Q(U)", loc), &[1.0], 1e-5);
        // S^2 + Omega^2 = diag(-1, -1, 0): a repeated root, lambda2 = -1
        all_near(&vol_calc(&mut v, "lambda2(U)", loc), &[-1.0], 1e-5);
        all_near(&vol_calc(&mut v, "helicity(U)", loc), &[0.0], 1e-5);
    }
    // a swirl with axial flow has helicity u . curl u = 2 * w
    let mut v = hex_grid(2, |x, y, _| [-y, x, 1.5]);
    all_near(&vol_calc(&mut v, "helicity(U)", None), &[3.0], 1e-5);
    all_near(&vol_calc(&mut v, "helicity(U)", Some(ScalarLocation::Cell)), &[3.0], 1e-5);
}

#[test]
fn pure_strain_has_negative_q() {
    let mut v = hex_grid(2, |x, y, _| [x, -y, 0.0]);
    all_near(&vol_calc(&mut v, "Q(U)", None), &[-1.0], 1e-5);
    all_near(&vol_calc(&mut v, "curl(U)", None), &[0.0, 0.0, 0.0], 1e-5);
    all_near(&vol_calc(&mut v, "div(U)", None), &[0.0], 1e-5);
    // S^2 = diag(1, 1, 0): lambda2 = 1, so not a vortex
    all_near(&vol_calc(&mut v, "lambda2(U)", None), &[1.0], 1e-5);
    // simple shear u = (y, 0, 0): rotation and strain balance
    let mut v = hex_grid(2, |_, y, _| [y, 0.0, 0.0]);
    all_near(&vol_calc(&mut v, "Q(U)", None), &[0.0], 1e-5);
    all_near(&vol_calc(&mut v, "curl(U)", None), &[0.0, 0.0, -1.0], 1e-5);
    // expansion
    let mut v = hex_grid(2, |x, y, z| [x, y, z]);
    all_near(&vol_calc(&mut v, "div(U)", None), &[3.0], 1e-5);
}

#[test]
fn symmetric_eigenvalues_are_robust() {
    use super::vector::sym_eigenvalues;
    // Near a double root the closed form is accurate to about sqrt(machine epsilon), far below the f32 output.
    let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-7);
    assert_eq!(sym_eigenvalues(&[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]), [3.0; 3]);
    assert_eq!(sym_eigenvalues(&[[0.0; 3]; 3]), [0.0; 3]);
    assert!(near(sym_eigenvalues(&[[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]]), [0.0, -1.0, -1.0]));
    assert!(near(sym_eigenvalues(&[[2.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 2.0]]), [5.0, 2.0, 2.0]));
    // [[2, 1, 0], [1, 2, 0], [0, 0, 7]]: 7, 3, 1
    assert!(near(sym_eigenvalues(&[[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 7.0]]), [7.0, 3.0, 1.0]));
    // a general matrix keeps the trace, the sum of the principal minors and the determinant
    let a = [[4.0, -2.0, 1.5], [-2.0, 1.0, 0.3], [1.5, 0.3, -3.0]];
    let e = sym_eigenvalues(&a);
    assert!(e[0] >= e[1] && e[1] >= e[2]);
    let minors = a[0][0] * a[1][1] - a[0][1] * a[0][1] + a[0][0] * a[2][2] - a[0][2] * a[0][2] + a[1][1] * a[2][2]
        - a[1][2] * a[1][2];
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[1][2]) - a[0][1] * (a[0][1] * a[2][2] - a[1][2] * a[0][2])
        + a[0][2] * (a[0][1] * a[1][2] - a[1][1] * a[0][2]);
    assert!((e.iter().sum::<f64>() - 2.0).abs() < 1e-9);
    assert!((e[0] * e[1] + e[0] * e[2] + e[1] * e[2] - minors).abs() < 1e-9);
    assert!((e[0] * e[1] * e[2] - det).abs() < 1e-9);
    // a nearly double root does not produce NaN
    assert!(sym_eigenvalues(&[[1.0, 1e-9, 0.0], [1e-9, 1.0, 0.0], [0.0, 0.0, 1.0]]).iter().all(|x| x.is_finite()));
}

#[test]
fn degenerate_tets_are_skipped() {
    let mut v = VolumeMesh { name: "tets".into(), ..Default::default() };
    // p0..p3 a unit corner tet; p4 lies in the z = 0 plane with p0, p1 and p2.
    v.positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
    v.add_tet([0, 1, 2, 3]);
    v.add_tet([0, 1, 2, 4]); // flat
    v.add_tet([1, 1, 2, 3]); // repeated corner
    // s = x except at p4, where a flat tet counted would pollute p0, p1 and p2
    v.scalars.push(ScalarArray {
        name: "s".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: vec![0.0, 1.0, 0.0, 0.0, 100.0],
        units: None,
    });
    let c = vol_calc(&mut v, "grad(s)", Some(ScalarLocation::Cell));
    assert_eq!(c[..3], [1.0, 0.0, 0.0]);
    assert!(c[3..].iter().all(|x| x.is_nan()), "{c:?}");
    let p = vol_calc(&mut v, "grad(s)", None);
    all_near(&p[..12], &[1.0, 0.0, 0.0], 1e-6);
    assert!(p[12..].iter().all(|x| x.is_nan()), "only the flat tet touches p4: {p:?}");
    // the range ignores the NaN
    let info = calculate_volume(&mut v, "mag(grad(s))", "m", None).unwrap();
    assert_eq!(info.range, Some((1.0, 1.0)));
}

#[test]
fn derivatives_average_once_per_source_cell() {
    // Two unit hexes along x, each split into six tets around its 0-6 diagonal, so the corners on the shared face
    // touch different numbers of tets from each side. s = 0 on the first hex and rises to 2 on the far face, so the
    // gradient is 0 in one hex and (2, 0, 0) in the other; every shared corner must get exactly (1, 0, 0).
    let mut v = VolumeMesh { name: "hexes".into(), ..Default::default() };
    for x in 0..3 {
        for (y, z) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
            v.positions.push([x as f32, y as f32, z as f32]);
        }
    }
    let id = |x: u32, y: u32, z: u32| {
        x * 4 + [(0, 0), (1, 0), (1, 1), (0, 1)].iter().position(|&c| c == (y, z)).unwrap() as u32
    };
    for x in 0..2 {
        let hex = [
            id(x, 0, 0),
            id(x + 1, 0, 0),
            id(x + 1, 1, 0),
            id(x, 1, 0),
            id(x, 0, 1),
            id(x + 1, 0, 1),
            id(x + 1, 1, 1),
            id(x, 1, 1),
        ];
        assert_eq!(v.add_cell(12, &hex), Some(6));
    }
    let s = v.positions.iter().map(|p| if p[0] > 1.5 { 2.0 } else { 0.0 }).collect();
    v.scalars.push(ScalarArray {
        name: "s".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: s,
        units: None,
    });
    let c = vol_calc(&mut v, "grad(s)", Some(ScalarLocation::Cell));
    all_near(&c[..18], &[0.0, 0.0, 0.0], 1e-6);
    all_near(&c[18..], &[2.0, 0.0, 0.0], 1e-6);
    let p = vol_calc(&mut v, "grad(s)", None);
    for (y, z) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
        let at = |x| &p[id(x, y, z) as usize * 3..][..3];
        assert_eq!(at(1), [1.0, 0.0, 0.0], "shared corner (1, {y}, {z})");
        assert_eq!(at(0), [0.0, 0.0, 0.0]);
        assert_eq!(at(2), [2.0, 0.0, 0.0]);
    }

    // A cell array is averaged to the points first: 0 and 1 per hex give 0, 0.5, 1 along x, so the gradient is 0.5.
    let c = [vec![0.0; 6], vec![1.0; 6]].concat();
    v.scalars.push(ScalarArray {
        name: "c".into(),
        location: ScalarLocation::Cell,
        components: 1,
        values: c,
        units: None,
    });
    let info = calculate_volume(&mut v, "grad(c)", "g", None).unwrap();
    assert_eq!((info.location, info.count), (ScalarLocation::Cell, 12), "cell input gives a per-tet result");
    all_near(&v.scalars.last().unwrap().values, &[0.5, 0.0, 0.0], 1e-6);
    all_near(&vol_calc(&mut v, "grad(c)", Some(ScalarLocation::Point)), &[0.5, 0.0, 0.0], 1e-6);
    // mixing a derivative of point data with cell data needs a location, as for any mix
    assert!(calculate_volume(&mut v, "grad(s).x + c", "m", None).is_err());
    let m = vol_calc(&mut v, "grad(s).x + c", Some(ScalarLocation::Cell));
    assert_eq!((m[0], m[11]), (0.0, 3.0));
}

#[test]
fn derivative_errors_point_at_the_function() {
    let mut v = hex_grid(1, |x, y, _| [-y, x, 0.0]);
    v.scalars.push(ScalarArray {
        name: "T".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: vec![1.0; 8],
        units: None,
    });
    let e = calculate_volume(&mut v, "1 + grad(U)", "r", None).unwrap_err();
    assert_eq!(e.position, Some(5), "{e}");
    assert!(e.message.contains("tensor") && e.message.contains("grad(U.x)"), "{e}");
    for (expr, pos) in [("div(T)", 1), ("2*curl(T)", 3), ("Q(T + 1)", 1), ("-lambda2(T)", 2), ("helicity(T)", 1)] {
        let e = calculate_volume(&mut v, expr, "r", None).unwrap_err();
        assert_eq!(e.position, Some(pos), "{expr}: {e}");
        assert!(e.message.contains("needs a vector argument"), "{e}");
    }
    assert!(calculate_volume(&mut v, "grad(T, T)", "r", None).unwrap_err().message.contains("takes 1 argument"));
    // surfaces have no volume gradient
    let e = err("p + mag(curl(U))");
    assert_eq!(e.position, Some(9), "{e}");
    assert!(e.message.contains("curl needs a volume"), "{e}");
    assert!(err("grad(p)").message.contains("needs a volume"));
    // the function list names the new functions
    let e = err("vort(U)");
    assert!(e.message.contains("grad") && e.message.contains("lambda2") && e.message.contains("helicity"), "{e}");
}
