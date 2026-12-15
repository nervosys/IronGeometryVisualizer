use super::*;

/// `n`^3 hexahedra on the box `[lo, hi]^3` with a 3-component point array "U" = `f(x, y, z)` and a scalar "p" = x.
pub(crate) fn grid(n: usize, lo: f32, hi: f32, f: impl Fn(f32, f32, f32) -> [f32; 3]) -> VolumeMesh {
    let m = n + 1;
    let id = |i: usize, j: usize, k: usize| (i + m * (j + m * k)) as u32;
    let mut v = VolumeMesh { name: "box".into(), ..Default::default() };
    let at = |i: usize| lo + (hi - lo) * i as f32 / n as f32;
    for k in 0..m {
        for j in 0..m {
            for i in 0..m {
                v.positions.push([at(i), at(j), at(k)]);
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
    let u: Vec<f32> = v.positions.iter().flat_map(|p| f(p[0], p[1], p[2])).collect();
    v.scalars.push(ScalarArray {
        name: "U".into(),
        location: ScalarLocation::Point,
        components: 3,
        values: u,
        units: Some("m/s".into()),
    });
    v.scalars.push(ScalarArray {
        name: "p".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: v.positions.iter().map(|p| p[0]).collect(),
        units: None,
    });
    v
}

fn uniform() -> VolumeMesh {
    grid(4, 0.0, 1.0, |_, _, _| [1.0, 0.0, 0.0])
}

fn pts(m: &MeshData) -> Vec<DVec3> {
    m.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect()
}

fn arr<'a>(m: &'a MeshData, name: &str) -> &'a ScalarArray {
    m.scalars.iter().find(|a| a.name == name).unwrap_or_else(|| panic!("no array {name}"))
}

fn run(v: &VolumeMesh, seeds: Seeds, o: &StreamOptions) -> Streamlines {
    streamlines(v, "U", &seeds, o).unwrap()
}

#[test]
fn uniform_field_is_a_straight_line_to_the_boundary() {
    let r = run(&uniform(), Seeds::Points(vec![[0.1, 0.5, 0.5]]), &StreamOptions::default());
    assert_eq!((r.seeds, r.seeds_outside, r.lines.len()), (1, 0, 1));
    let p = pts(&r.mesh);
    assert!(p.len() > 3);
    assert!(p.iter().all(|q| (q.y - 0.5).abs() < 1e-6 && (q.z - 0.5).abs() < 1e-6));
    assert!(p.windows(2).all(|w| w[1].x > w[0].x));
    assert!((p.last().unwrap().x - 1.0).abs() < 1e-4, "ends at {}", p.last().unwrap().x);
    assert!((r.lines[0].length - 0.9).abs() < 1e-3);
    assert_eq!(r.lines[0].forward, Some(StopReason::LeftVolume));
    assert_eq!(r.lines[0].backward, None);
    // segments chain the points in order
    assert_eq!(r.mesh.lines.len(), 2 * (p.len() - 1));
    assert_eq!(&r.mesh.lines[..4], &[0, 1, 1, 2]);
    // carried arrays
    let m = &r.mesh;
    assert!(arr(m, "U magnitude").values.iter().all(|v| (v - 1.0).abs() < 1e-6));
    assert_eq!(arr(m, "U magnitude").units.as_deref(), Some("m/s"));
    assert_eq!(arr(m, "U").components, 3);
    // time equals distance at unit speed
    let t = &arr(m, "integration time").values;
    assert_eq!(t[0], 0.0);
    assert!((t[t.len() - 1] - 0.9).abs() < 1e-3);
    // an interpolated point array: p = x
    for (q, v) in p.iter().zip(&arr(m, "p").values) {
        assert!((q.x as f32 - v).abs() < 1e-5);
    }
    assert!(arr(m, "streamline").values.iter().all(|v| *v == 0.0));
}

#[test]
fn rotating_field_stays_on_its_circle() {
    let v = grid(8, -1.0, 1.0, |x, y, _| [-y, x, 0.0]);
    let o = StreamOptions { max_length: Some(std::f64::consts::TAU * 0.5), ..Default::default() };
    let r = run(&v, Seeds::Points(vec![[0.5, 0.0, 0.0]]), &o);
    let p = pts(&r.mesh);
    assert!(p.len() > 50, "{} points", p.len());
    for q in &p {
        assert!(((q.x * q.x + q.y * q.y).sqrt() - 0.5).abs() < 1e-4, "radius {}", (q.x * q.x + q.y * q.y).sqrt());
        assert!(q.z.abs() < 1e-6);
    }
    assert_eq!(r.lines[0].forward, Some(StopReason::MaxLength));
    // one revolution: back near the start (the chords are a little shorter than the arc)
    assert!((*p.last().unwrap() - p[0]).length() < 2e-3);
    // counter-clockwise
    assert!(p[1].y.atan2(p[1].x) > p[0].y.atan2(p[0].x));
}

#[test]
fn backward_and_both_directions() {
    let v = uniform();
    let seed = Seeds::Points(vec![[0.5, 0.5, 0.5]]);
    let back = run(&v, seed.clone(), &StreamOptions { direction: StreamDirection::Backward, ..Default::default() });
    let p = pts(&back.mesh);
    // the polyline is stored in order of increasing time, and the time is negative on the backward part
    assert!(p[0].x.abs() < 1e-4 && (p.last().unwrap().x - 0.5).abs() < 1e-6);
    assert!((back.lines[0].length - 0.5).abs() < 1e-3);
    assert_eq!(back.lines[0].backward, Some(StopReason::LeftVolume));
    assert_eq!(back.lines[0].forward, None);
    let t = &arr(&back.mesh, "integration time").values;
    assert!(t[0] < -0.49 && *t.last().unwrap() == 0.0);

    let both = run(&v, seed, &StreamOptions { direction: StreamDirection::Both, ..Default::default() });
    let p = pts(&both.mesh);
    assert!(p[0].x < 1e-4 && (p.last().unwrap().x - 1.0).abs() < 1e-4);
    assert!((both.lines[0].length - 1.0).abs() < 1e-3);
    assert_eq!(both.lines[0].forward, Some(StopReason::LeftVolume));
    assert_eq!(both.lines[0].backward, Some(StopReason::LeftVolume));
    assert_eq!(both.mesh.lines.len(), 2 * (p.len() - 1));
    assert!(p.windows(2).all(|w| w[1].x > w[0].x));
}

#[test]
fn stop_conditions() {
    let v = uniform();
    let seed = Seeds::Points(vec![[0.1, 0.5, 0.5]]);
    // length cap
    let r = run(&v, seed.clone(), &StreamOptions { max_length: Some(0.3), ..Default::default() });
    assert_eq!(r.lines[0].forward, Some(StopReason::MaxLength));
    assert!((r.lines[0].length - 0.3).abs() < 1e-6);
    // step cap
    let r = run(&v, seed.clone(), &StreamOptions { max_steps: 3, ..Default::default() });
    assert_eq!(r.lines[0].forward, Some(StopReason::MaxSteps));
    assert_eq!(r.lines[0].points, 4);
    // a sink at x = 0.5 slows to a stop
    let sink = grid(4, 0.0, 1.0, |x, _, _| [0.5 - x, 0.0, 0.0]);
    let r = run(&sink, seed.clone(), &StreamOptions::default());
    assert_eq!(r.lines[0].forward, Some(StopReason::ZeroSpeed));
    let p = pts(&r.mesh);
    assert!((p.last().unwrap().x - 0.5).abs() < 1e-3);
    assert!(p.windows(2).all(|w| w[1].x >= w[0].x - 1e-9));
    // a seed in a zero field makes no curve; a seed outside the volume is counted
    let zero = grid(2, 0.0, 1.0, |_, _, _| [0.0; 3]);
    let r = run(&zero, Seeds::Points(vec![[0.5, 0.5, 0.5], [5.0, 0.0, 0.0]]), &StreamOptions::default());
    assert!(r.lines.is_empty() && r.mesh.positions.is_empty());
    assert_eq!((r.seeds, r.seeds_outside), (2, 1));
    // a seed on the outflow face has nowhere to go
    let r = run(&v, Seeds::Points(vec![[1.0, 0.5, 0.5]]), &StreamOptions::default());
    assert!(r.lines.is_empty());
}

#[test]
fn options_and_field_are_validated() {
    let v = uniform();
    let s = Seeds::Points(vec![[0.1, 0.5, 0.5]]);
    let bad = |o: StreamOptions| streamlines(&v, "U", &s, &o).is_err();
    assert!(bad(StreamOptions { step_fraction: 0.0, ..Default::default() }));
    assert!(bad(StreamOptions { max_steps: 0, ..Default::default() }));
    assert!(bad(StreamOptions { max_length: Some(-1.0), ..Default::default() }));
    assert!(bad(StreamOptions { tube_radius: Some(0.0), ..Default::default() }));
    assert!(bad(StreamOptions { tube_radius: Some(0.1), tube_sides: 2, ..Default::default() }));
    assert!(streamlines(&v, "p", &s, &StreamOptions::default()).is_err()); // scalar
    assert!(streamlines(&v, "nope", &s, &StreamOptions::default()).is_err());
}

#[test]
fn seed_generators() {
    let v = uniform();
    let g = |s: Seeds| s.generate(&v, "U").unwrap();
    let line = g(Seeds::Line { a: [0.0, 0.0, 0.0], b: [1.0, 0.0, 0.0], count: 5 });
    assert_eq!(line.len(), 5);
    assert_eq!(line[0], [0.0, 0.0, 0.0]);
    assert_eq!(line[4], [1.0, 0.0, 0.0]);
    assert!((line[1][0] - 0.25).abs() < 1e-12);
    assert_eq!(g(Seeds::Line { a: [0.0; 3], b: [2.0, 0.0, 0.0], count: 1 }), vec![[1.0, 0.0, 0.0]]);

    let disc = g(Seeds::Disc { center: [0.5, 0.5, 0.5], normal: [1.0, 0.0, 0.0], radius: 0.3, count: 40 });
    assert_eq!(disc.len(), 40);
    let radii: Vec<f64> = disc.iter().map(|p| ((p[1] - 0.5).powi(2) + (p[2] - 0.5).powi(2)).sqrt()).collect();
    assert!(disc.iter().all(|p| (p[0] - 0.5).abs() < 1e-12));
    assert!(radii.iter().all(|r| *r > 0.0 && *r <= 0.3));
    // the spiral fills the disc: points exist at both small and large radius
    assert!(radii.iter().any(|r| *r < 0.1) && radii.iter().any(|r| *r > 0.25));

    let rect = g(Seeds::Rect { center: [0.5, 0.5, 0.5], u: [0.0, 0.4, 0.0], v: [0.0, 0.0, 0.2], nu: 3, nv: 2 });
    assert_eq!(rect.len(), 6);
    let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
    assert!(near(rect[0], [0.5, 0.3, 0.4]));
    assert!(near(rect[5], [0.5, 0.7, 0.6]));

    assert!(Seeds::Line { a: [0.0; 3], b: [1.0; 3], count: 0 }.generate(&v, "U").is_err());
    assert!(Seeds::Disc { center: [0.0; 3], normal: [0.0; 3], radius: 1.0, count: 3 }.generate(&v, "U").is_err());
    assert!(
        Seeds::Rect { center: [0.0; 3], u: [1.0, 0.0, 0.0], v: [0.0, 1.0, 0.0], nu: 0, nv: 2 }
            .generate(&v, "U")
            .is_err()
    );
    assert!(Seeds::Points(vec![[f64::NAN, 0.0, 0.0]]).generate(&v, "U").is_err());

    // they integrate: a rectangle of seeds across the flow gives one curve each
    let rect = Seeds::Rect { center: [0.1, 0.5, 0.5], u: [0.0, 0.4, 0.0], v: [0.0, 0.0, 0.2], nu: 3, nv: 3 };
    let r = run(&v, rect, &StreamOptions::default());
    assert_eq!(r.lines.len(), 9);
    let ids = &arr(&r.mesh, "streamline").values;
    assert_eq!(ids.iter().copied().fold(0.0, f32::max), 8.0);
}

#[test]
fn inlet_seeds_are_inward_boundary_faces() {
    let v = uniform();
    let s = Seeds::Inlet { max_count: 1000 }.generate(&v, "U").unwrap();
    // 4x4 quads on the x = 0 face, two triangles each
    assert_eq!(s.len(), 32);
    assert!(s.iter().all(|p| p[0] > 0.0 && p[0] < 0.01));
    let few = Seeds::Inlet { max_count: 5 }.generate(&v, "U").unwrap();
    assert!(!few.is_empty() && few.len() <= 5);
    // reversing the flow moves the inlet to x = 1
    let rev = grid(4, 0.0, 1.0, |_, _, _| [-1.0, 0.0, 0.0]);
    let s = Seeds::Inlet { max_count: 1000 }.generate(&rev, "U").unwrap();
    assert!(s.iter().all(|p| p[0] > 0.99 && p[0] < 1.0));
    // and they integrate to the other side
    let r = run(&v, Seeds::Inlet { max_count: 1000 }, &StreamOptions::default());
    assert_eq!(r.lines.len(), 32);
    assert!(r.lines.iter().all(|l| (l.length - 1.0).abs() < 0.01));
    assert!(Seeds::Inlet { max_count: 0 }.generate(&v, "U").is_err());
}

#[test]
fn origin_is_respected() {
    let mut v = uniform();
    v.origin = [100.0, 0.0, 0.0];
    let r = run(&v, Seeds::Points(vec![[100.1, 0.5, 0.5]]), &StreamOptions::default());
    assert_eq!(r.mesh.origin, [100.0, 0.0, 0.0]);
    assert!((r.lines[0].length - 0.9).abs() < 1e-3);
    let r = run(&v, Seeds::Points(vec![[0.1, 0.5, 0.5]]), &StreamOptions::default());
    assert_eq!(r.seeds_outside, 1);
}

#[test]
fn tubes_surround_the_curve() {
    let o = StreamOptions { tube_radius: Some(0.05), tube_sides: 6, ..Default::default() };
    let r = run(&uniform(), Seeds::Points(vec![[0.1, 0.5, 0.5]]), &o);
    let m = &r.mesh;
    assert!(m.lines.is_empty());
    let rings = r.lines[0].points;
    assert_eq!(m.positions.len(), rings * 6);
    assert_eq!(m.indices.len(), (rings - 1) * 6 * 6);
    assert!(m.positions.iter().all(|p| (((p[1] - 0.5).powi(2) + (p[2] - 0.5).powi(2)).sqrt() - 0.05).abs() < 1e-5));
    // the winding agrees with the radial normals
    let n = m.normals.as_ref().unwrap();
    for t in m.indices.as_chunks::<3>().0 {
        let p = |i: u32| DVec3::from(m.positions[i as usize].map(f64::from));
        let face = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
        let avg: DVec3 = t.iter().map(|&i| DVec3::from(n[i as usize].map(f64::from))).sum();
        assert!(face.dot(avg) > 0.0);
    }
    // data is repeated per ring vertex
    assert_eq!(arr(m, "U").values.len(), m.positions.len() * 3);
    assert_eq!(arr(m, "integration time").values.len(), m.positions.len());
}

#[test]
fn adjacency_is_symmetric() {
    let v = grid(2, 0.0, 1.0, |_, _, _| [1.0, 0.0, 0.0]);
    let adj = adjacency(&v);
    let mut boundary = 0;
    for (c, a) in adj.iter().enumerate() {
        for (f, &n) in a.iter().enumerate() {
            if n == NONE {
                boundary += 1;
            } else {
                assert!(adj[n as usize].contains(&(c as u32)), "cell {c} face {f}");
            }
        }
    }
    // the cube surface: 6 sides x 4 quads x 2 triangles
    assert_eq!(boundary, 48);
}

// -------------------------------------------------------------------------------------------------------------------
// Field lines

#[test]
fn circular_field_lines_close() {
    // B = (-y, x, 0): every field line is a circle about the z axis.
    let v = grid(8, -1.0, 1.0, |x, y, _| [-y, x, 0.0]);
    let seeds = Seeds::Points(vec![[0.5, 0.0, 0.0], [0.0, -0.7, 0.3], [0.25, 0.25, -0.5]]);
    let r = field_lines(&v, "U", &seeds, &StreamOptions::field_lines()).unwrap();
    assert!(!r.averaged_from_cells);
    assert_eq!(r.lines.len(), 3);
    assert_eq!(r.mesh.name, "box field lines");
    let p = pts(&r.mesh);
    let ids = &arr(&r.mesh, "streamline").values;
    for (k, l) in r.lines.iter().enumerate() {
        assert_eq!(l.forward, Some(StopReason::Closed), "line {k}");
        assert_eq!(l.backward, None, "the forward part closed the loop, so the backward part is skipped");
        let mine: Vec<DVec3> = p.iter().zip(ids).filter(|(_, i)| **i == k as f32).map(|(q, _)| *q).collect();
        let r0 = (mine[0].x * mine[0].x + mine[0].y * mine[0].y).sqrt();
        // one turn: the length is the circumference, and the polyline ends on its seed
        assert!((l.length - std::f64::consts::TAU * r0).abs() < 0.02 * r0, "line {k}: length {}", l.length);
        assert!((*mine.last().unwrap() - mine[0]).length() < 1e-6);
        assert!(mine.iter().all(|q| ((q.x * q.x + q.y * q.y).sqrt() - r0).abs() < 1e-3));
    }
    // the arc length runs from 0 at the seed to the loop length
    let s = &arr(&r.mesh, "arc length").values;
    assert_eq!(s[0], 0.0);
    let n0 = r.lines[0].points;
    assert!((f64::from(s[n0 - 1]) - r.lines[0].length).abs() < 1e-4);
    assert!(arr(&r.mesh, "U magnitude").values.iter().all(|m| *m > 0.0));

    // without loop detection the same seed runs to the length cap
    let o = StreamOptions { closed_loops: false, max_length: Some(10.0), ..StreamOptions::field_lines() };
    let r = field_lines(&v, "U", &Seeds::Points(vec![[0.5, 0.0, 0.0]]), &o).unwrap();
    assert_eq!(r.lines[0].forward, Some(StopReason::MaxLength));
    assert_eq!(r.lines[0].backward, Some(StopReason::MaxLength));

    // an open field line is not closed: both directions run to the boundary
    let u = grid(4, 0.0, 1.0, |_, _, _| [1.0, 0.0, 0.0]);
    let r = field_lines(&u, "U", &Seeds::Points(vec![[0.5, 0.5, 0.5]]), &StreamOptions::field_lines()).unwrap();
    assert_eq!((r.lines[0].forward, r.lines[0].backward), (Some(StopReason::LeftVolume), Some(StopReason::LeftVolume)));
    let s = &arr(&r.mesh, "arc length").values;
    assert!((s[0] + 0.5).abs() < 1e-3 && (s.last().unwrap() - 0.5).abs() < 1e-3, "{s:?}");

    // bad loop options are rejected
    let bad = StreamOptions { closed_tolerance: Some(0.0), ..StreamOptions::field_lines() };
    assert!(field_lines(&v, "U", &seeds, &bad).is_err());
    let bad = StreamOptions { min_loop_length: Some(f64::NAN), ..StreamOptions::field_lines() };
    assert!(field_lines(&v, "U", &seeds, &bad).is_err());
}

#[test]
fn field_lines_average_cell_data_to_points() {
    let mut v = grid(6, -1.0, 1.0, |_, _, _| [0.0; 3]);
    v.scalars.retain(|a| a.name != "U");
    // the circular field per tetrahedron, at its centroid
    let b: Vec<f32> = v
        .tets
        .iter()
        .flat_map(|t| {
            let c = t.iter().fold([0.0f32; 3], |s, &i| {
                let p = v.positions[i as usize];
                [s[0] + p[0] / 4.0, s[1] + p[1] / 4.0, s[2] + p[2] / 4.0]
            });
            [-c[1], c[0], 0.0]
        })
        .collect();
    v.scalars.push(ScalarArray {
        name: "B".into(),
        location: ScalarLocation::Cell,
        components: 3,
        values: b,
        units: None,
    });
    let r = field_lines(&v, "B", &Seeds::Points(vec![[0.5, 0.0, 0.0]]), &StreamOptions::field_lines()).unwrap();
    assert!(r.averaged_from_cells);
    assert_eq!(r.lines[0].forward, Some(StopReason::Closed));
    // the lines carry the averaged field as a point array
    let bl = arr(&r.mesh, "B");
    assert_eq!((bl.location, bl.components), (ScalarLocation::Point, 3));
    assert_eq!(bl.values.len(), r.mesh.positions.len() * 3);
    // streamlines still need point data; a wrong component count is an error
    assert!(streamlines(&v, "B", &Seeds::Points(vec![[0.5, 0.0, 0.0]]), &StreamOptions::default()).is_err());
    v.scalars.push(ScalarArray {
        name: "s".into(),
        location: ScalarLocation::Cell,
        components: 1,
        values: vec![0.0; v.tets.len()],
        units: None,
    });
    assert!(field_lines(&v, "s", &Seeds::Points(vec![[0.5, 0.0, 0.0]]), &StreamOptions::field_lines()).is_err());
    assert!(field_lines(&v, "nope", &Seeds::Points(vec![[0.5, 0.0, 0.0]]), &StreamOptions::field_lines()).is_err());
}

#[test]
fn magnitude_seeds_are_deterministic_and_follow_the_field() {
    // |F| = x on [0, 1]: three quarters of the field "mass" lies in x > 0.5.
    let v = grid(4, 0.0, 1.0, |x, _, _| [x, 0.0, 0.0]);
    let seeds = |seed| Seeds::Magnitude { count: 2000, seed }.generate(&v, "U").unwrap();
    let a = seeds(7);
    assert_eq!(a.len(), 2000);
    assert_eq!(a, seeds(7), "the same seed gives the same points");
    assert_ne!(a, seeds(8));
    assert!(a.iter().all(|p| p.iter().all(|c| (0.0..=1.0).contains(c))), "inside the volume");
    let strong = a.iter().filter(|p| p[0] > 0.5).count() as f64 / a.len() as f64;
    assert!((strong - 0.75).abs() < 0.04, "fraction in the strong half: {strong}");
    // uniform inside the cells: the low half is not empty either
    assert!(a.iter().any(|p| p[0] < 0.25));

    // cells where the field vanishes get no seeds
    let v = grid(4, 0.0, 1.0, |x, _, _| [(x - 0.5).max(0.0), 0.0, 0.0]);
    let s = Seeds::Magnitude { count: 500, seed: 1 }.generate(&v, "U").unwrap();
    assert!(s.iter().all(|p| p[0] >= 0.5 - 1e-9));
    // a zero field and a zero count are errors
    let z = grid(2, 0.0, 1.0, |_, _, _| [0.0; 3]);
    assert!(Seeds::Magnitude { count: 5, seed: 1 }.generate(&z, "U").is_err());
    assert!(Seeds::Magnitude { count: 0, seed: 1 }.generate(&v, "U").is_err());

    // field lines from magnitude seeds
    let r = field_lines(&v, "U", &Seeds::Magnitude { count: 20, seed: 3 }, &StreamOptions::field_lines()).unwrap();
    assert_eq!((r.seeds, r.seeds_outside), (20, 0));
    assert!(!r.lines.is_empty());
}

#[test]
fn follow_walls_slides_along_angled_wall_and_corner_until_outlet() {
    // Flow U = (1, -0.5, 0) in [0, 1]^3 hits the bottom wall y = 0 around x = 0.5 when seeded at (0.1, 0.2, 0.5).
    // Without follow_walls it stops at y = 0 near x = 0.5; with follow_walls it slides along y = 0 all the way
    // to the x = 1 outlet where v_tan = 0 on the x = 1 normal face and stops cleanly with LeftVolume.
    let v = grid(6, 0.0, 1.0, |_, _, _| [1.0, -0.5, 0.0]);
    let seed = Seeds::Points(vec![[0.1, 0.2, 0.5]]);

    let plain = streamlines(&v, "U", &seed, &StreamOptions::default()).unwrap();
    let plain_end = plain.mesh.positions.last().unwrap();
    assert!(plain_end[0] < 0.65, "without follow_walls curve should exit bottom wall near x=0.5, got {plain_end:?}");

    let sliding =
        streamlines(&v, "U", &seed, &StreamOptions { follow_walls: true, ..StreamOptions::default() }).unwrap();
    let slide_end = sliding.mesh.positions.last().unwrap();
    assert_eq!(sliding.lines[0].forward, Some(StopReason::LeftVolume));
    assert!(slide_end[0] > 0.98, "follow_walls should slide along y=0 to the x=1 outlet, got {slide_end:?}");
    assert!(slide_end[1] < 0.02, "sliding end should remain near y=0 wall, got {slide_end:?}");
    assert!(sliding.lines[0].length > plain.lines[0].length + 0.4);

    // Concave two-wall corner: U = (1, -0.5, -0.5) slides along y = 0 and z = 0 crease to x = 1.
    let v2 = grid(6, 0.0, 1.0, |_, _, _| [1.0, -0.5, -0.5]);
    let corner = streamlines(
        &v2,
        "U",
        &Seeds::Points(vec![[0.1, 0.15, 0.15]]),
        &StreamOptions { follow_walls: true, ..StreamOptions::default() },
    )
    .unwrap();
    let cend = corner.mesh.positions.last().unwrap();
    assert!(cend[0] > 0.98, "corner follow_walls should slide along crease to x=1, got {cend:?}");
    assert!(cend[1] < 0.02 && cend[2] < 0.02, "corner end should stay near y=0,z=0 crease, got {cend:?}");
}

#[test]
fn patch_seeds_extract_inward_points_regardless_of_winding() {
    let mut v = grid(4, 0.0, 1.0, |_, _, _| [1.0, 0.0, 0.0]);
    v.origin = [10.0, -2.0, 5.0];
    // Named boundary patch on the x = 0 face, with reversed winding to ensure winding-independence.
    let patch = MeshData {
        name: "inlet".into(),
        origin: [10.0, -2.0, 5.0],
        positions: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
        indices: vec![0, 2, 1, 0, 3, 2],
        ..Default::default()
    };
    let pts = patch_seeds(&[&patch], &v, 10).unwrap();
    assert_eq!(pts.len(), 2);
    // Every seed must trace cleanly across the volume to x = 11.
    let r = streamlines(&v, "U", &Seeds::Points(pts), &StreamOptions::default()).unwrap();
    assert_eq!(r.seeds_outside, 0);
    assert_eq!(r.lines.len(), 2);
    assert!(r.lines.iter().all(|l| (l.length - 1.0).abs() < 0.02));
    // Stride cap works.
    let capped = patch_seeds(&[&patch], &v, 1).unwrap();
    assert_eq!(capped.len(), 1);
    assert!(patch_seeds(&[&patch], &v, 0).is_err());
}
