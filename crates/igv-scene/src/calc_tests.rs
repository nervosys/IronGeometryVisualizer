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
