use super::*;
use crate::scene::ScalarArray;
use crate::streamlines::tests::grid;
use crate::streamlines::{StreamOptions, streamlines};
use std::cell::Cell;
use std::rc::Rc;

/// A unit cube of 4^3 hexahedra with the spatially uniform field `u`.
fn uniform(u: [f32; 3]) -> VolumeMesh {
    grid(4, 0.0, 1.0, move |_, _, _| u)
}

/// Snapshots of uniform fields at the given times.
fn series(snaps: &[(f64, [f32; 3])]) -> Vec<(f64, VolumeMesh)> {
    snaps.iter().map(|&(t, u)| (t, uniform(u))).collect()
}

fn run(snaps: &[(f64, VolumeMesh)], seeds: Seeds, o: &PathOptions) -> Result<Pathlines, String> {
    pathlines(snaps.iter().map(|(t, v)| Ok((*t, v))), "U", &seeds, o)
}

fn pts(m: &MeshData) -> Vec<DVec3> {
    m.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect()
}

fn arr<'a>(m: &'a MeshData, name: &str) -> &'a [f32] {
    &m.scalars.iter().find(|a| a.name == name).unwrap_or_else(|| panic!("no array {name}")).values
}

/// Exact displacement over `[t0, t1]` of a spatially uniform field that is linear in time between snapshots.
fn displacement(snaps: &[(f64, [f32; 3])], t0: f64, t1: f64) -> DVec3 {
    let mut d = DVec3::ZERO;
    for w in snaps.windows(2) {
        let ((ta, ua), (tb, ub)) = (w[0], w[1]);
        let (ua, ub) = (DVec3::from(ua.map(f64::from)), DVec3::from(ub.map(f64::from)));
        let u = |t: f64| ua + (ub - ua) * ((t - ta) / (tb - ta));
        let (a, b) = (t0.max(ta), t1.min(tb));
        if b > a {
            // the field is linear in time on [a, b], so the trapezoid rule is exact
            d += (u(a) + u(b)) * (0.5 * (b - a));
        }
    }
    d
}

const UNSTEADY: [(f64, [f32; 3]); 3] = [(0.0, [0.1, 0.05, 0.0]), (1.0, [0.3, 0.05, 0.0]), (2.0, [0.1, -0.05, 0.0])];

#[test]
fn pathline_of_uniform_unsteady_translation_is_exact() {
    let snaps = series(&UNSTEADY);
    let x0 = DVec3::new(0.2, 0.5, 0.5);
    let r = run(&snaps, Seeds::Points(vec![x0.to_array()]), &PathOptions::default()).unwrap();
    assert_eq!((r.seeds, r.seeds_outside, r.particles, r.curves), (1, 0, 1, 1));
    assert_eq!(r.stops, vec![(ParticleStop::EndTime, 1)]);
    assert_eq!((r.start_time, r.end_time, r.snapshots), (0.0, 2.0, 3));
    assert_eq!(r.mesh.name, "box pathlines");
    let p = pts(&r.mesh);
    let time = arr(&r.mesh, "particle time");
    assert!(p.len() > 4);
    for (q, &t) in p.iter().zip(time) {
        let want = x0 + displacement(&UNSTEADY, 0.0, f64::from(t));
        assert!((*q - want).length() < 2e-6, "at t = {t}: {q} vs {want}");
    }
    // the steps land on the snapshot time and the end
    assert!(time.contains(&1.0));
    assert_eq!((time[0], *time.last().unwrap()), (0.0, 2.0));
    assert!(time.windows(2).all(|w| w[1] > w[0]));
    let end = *p.last().unwrap();
    assert!((end - DVec3::new(0.6, 0.55, 0.5)).length() < 2e-6, "{end}");
    assert!(arr(&r.mesh, "release time").iter().all(|&t| t == 0.0));
    assert!(arr(&r.mesh, "particle").iter().all(|&t| t == 0.0));
    // the arrays are interpolated in time: U at t = 0.5 is halfway between the first two snapshots
    let u = arr(&r.mesh, "U");
    let mag = arr(&r.mesh, "U magnitude");
    for (k, &t) in time.iter().enumerate() {
        let t = f64::from(t);
        let w = UNSTEADY.windows(2).find(|w| t <= w[1].0).unwrap();
        let ((ta, ua), (tb, ub)) = (w[0], w[1]);
        let (ua, ub) = (DVec3::from(ua.map(f64::from)), DVec3::from(ub.map(f64::from)));
        let want = ua.lerp(ub, (t - ta) / (tb - ta));
        assert!((f64::from(u[3 * k]) - want.x).abs() < 1e-4, "U.x at {t}");
        assert!((f64::from(mag[k]) - want.length()).abs() < 1e-4);
    }
    assert_eq!(r.mesh.lines.len(), 2 * (p.len() - 1));
}

#[test]
fn steady_pathline_matches_the_streamline() {
    let rot = || grid(8, -1.0, 1.0, |x, y, _| [-y, x, 0.0]);
    let half_turn = std::f64::consts::PI;
    let snaps = vec![(0.0, rot()), (half_turn, rot())];
    let seed = [0.5, 0.0, 0.0];
    let path = run(&snaps, Seeds::Points(vec![seed]), &PathOptions::default()).unwrap();
    let so = StreamOptions { max_length: Some(100.0), ..Default::default() };
    let stream = streamlines(&snaps[0].1, "U", &Seeds::Points(vec![seed]), &so).unwrap();
    let (pp, sp) = (pts(&path.mesh), pts(&stream.mesh));
    let (pt, st) = (arr(&path.mesh, "particle time"), arr(&stream.mesh, "integration time"));
    assert!(pp.len() > 20 && sp.len() > pp.len());
    // the same steps: every pathline vertex but the last (shortened to end at the end time) is a streamline vertex
    for k in 0..pp.len() - 1 {
        assert!((pp[k] - sp[k]).length() < 1e-6, "vertex {k}: {} vs {}", pp[k], sp[k]);
        assert!((pt[k] - st[k]).abs() < 1e-6);
    }
    // after half a turn the particle is opposite its seed, on the circle
    let end = *pp.last().unwrap();
    assert!((end - DVec3::new(-0.5, 0.0, 0.0)).length() < 2e-3, "{end}");
    assert!(pp.iter().all(|q| ((q.x * q.x + q.y * q.y).sqrt() - 0.5).abs() < 1e-4));
}

#[test]
fn streakline_differs_from_pathline_in_unsteady_flow() {
    // The flow turns from +x to +y over two seconds.
    let field = [(0.0, [0.2, 0.0, 0.0]), (2.0, [0.0, 0.2, 0.0])];
    let snaps = series(&field);
    let x0 = DVec3::new(0.2, 0.2, 0.5);
    let seeds = || Seeds::Points(vec![x0.to_array()]);
    let path = run(&snaps, seeds(), &PathOptions::default()).unwrap();
    let so = PathOptions { mode: TraceMode::Streakline, release_interval: Some(0.25), ..Default::default() };
    let streak = run(&snaps, seeds(), &so).unwrap();
    assert_eq!(streak.mesh.name, "box streaklines");
    assert_eq!((streak.particles, streak.curves), (9, 1));
    assert_eq!(streak.stops, vec![(ParticleStop::EndTime, 9)]);
    let sp = pts(&streak.mesh);
    let release = arr(&streak.mesh, "release time");
    assert_eq!(sp.len(), 9);
    // oldest first; every particle is where the exact field carried it since its release
    assert!(release.windows(2).all(|w| w[1] > w[0]));
    for (q, &r) in sp.iter().zip(release) {
        let want = x0 + displacement(&field, f64::from(r), 2.0);
        assert!((*q - want).length() < 2e-6, "released at {r}: {q} vs {want}");
    }
    assert!(arr(&streak.mesh, "particle time").iter().all(|&t| t == 2.0));
    // the youngest is at the seed and the oldest is where the pathline ends
    assert!((sp[8] - x0).length() < 1e-6);
    let pp = pts(&path.mesh);
    assert!((sp[0] - *pp.last().unwrap()).length() < 1e-5);
    // but the curves differ: the middle of the streakline is far from the pathline
    let gap =
        sp.iter().map(|q| pp.iter().map(|p| (*p - *q).length()).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
    assert!(gap > 0.03, "largest distance from the pathline {gap}");
}

#[test]
fn timelines_carry_the_seed_line() {
    let snaps = series(&UNSTEADY);
    let (a, b) = (DVec3::new(0.2, 0.2, 0.5), DVec3::new(0.2, 0.8, 0.5));
    let o = PathOptions { mode: TraceMode::Timeline, times: vec![0.0, 1.0, 2.0], ..Default::default() };
    let r = run(&snaps, Seeds::Line { a: a.to_array(), b: b.to_array(), count: 5 }, &o).unwrap();
    assert_eq!(r.mesh.name, "box timelines");
    assert_eq!((r.curves, r.particles, r.times.clone()), (3, 5, vec![0.0, 1.0, 2.0]));
    let p = pts(&r.mesh);
    let (time, id) = (arr(&r.mesh, "particle time"), arr(&r.mesh, "particle"));
    assert_eq!(p.len(), 15);
    for k in 0..15 {
        let (line, i) = (k / 5, k % 5);
        assert_eq!((time[k], id[k]), (line as f32, line as f32));
        let want = a.lerp(b, i as f64 / 4.0) + displacement(&UNSTEADY, 0.0, line as f64);
        assert!((p[k] - want).length() < 2e-6, "timeline {line} point {i}: {} vs {want}", p[k]);
    }
    assert_eq!(r.mesh.lines.len(), 2 * 3 * 4);

    // a rectangle of seeds gives one curve per row; a later start time moves the release
    let o = PathOptions { mode: TraceMode::Timeline, times: vec![1.5], start_time: Some(0.5), ..Default::default() };
    let rect = Seeds::Rect { center: [0.3, 0.5, 0.5], u: [0.0, 0.4, 0.0], v: [0.0, 0.0, 0.4], nu: 3, nv: 2 };
    let r = run(&snaps, rect, &o).unwrap();
    assert_eq!((r.curves, r.mesh.lines.len()), (2, 2 * 2 * 2));
    assert!(arr(&r.mesh, "release time").iter().all(|&t| t == 0.5));
    let want = 0.3 + displacement(&UNSTEADY, 0.5, 1.5).x;
    assert!(pts(&r.mesh).iter().all(|q| (q.x - want).abs() < 2e-6));
}

#[test]
fn particles_that_leave_break_streaklines_and_timelines() {
    // Fast flow in +x: particles released early leave through x = 1 before the end.
    let snaps = series(&[(0.0, [0.5, 0.0, 0.0]), (2.0, [0.5, 0.0, 0.0])]);
    let o = PathOptions { mode: TraceMode::Streakline, release_interval: Some(0.25), ..Default::default() };
    let r = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &o).unwrap();
    // released at 0 and 0.25 they reach x = 1 by t = 1.6 and 1.85; the other seven are inside
    assert_eq!(r.stops, vec![(ParticleStop::LeftVolume, 2), (ParticleStop::EndTime, 7)]);
    assert_eq!(pts(&r.mesh).len(), 7);

    let o = PathOptions { mode: TraceMode::Timeline, times: vec![1.5], end_time: Some(1.5), ..Default::default() };
    let x = [0.1, 0.2, 0.6, 0.15, 0.22];
    let r = run(&snaps, Seeds::Points(x.map(|x| [x, 0.5, 0.5]).to_vec()), &o).unwrap();
    // at x + 0.75 the particle from 0.6 has left, which splits the timeline in two
    assert_eq!(r.curves, 2);
    let p = pts(&r.mesh);
    assert_eq!(p.len(), 4);
    assert!(p.iter().zip([0.85, 0.95, 0.9, 0.97]).all(|(q, x)| (q.x - x).abs() < 1e-6));
    assert_eq!(r.stops, vec![(ParticleStop::LeftVolume, 1), (ParticleStop::EndTime, 4)]);
    let path = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &PathOptions::default()).unwrap();
    assert_eq!(path.stops, vec![(ParticleStop::LeftVolume, 1)]);
    let end = *pts(&path.mesh).last().unwrap();
    assert!((end.x - 1.0).abs() < 1e-4, "ends at {end}");
    assert!((arr(&path.mesh, "particle time").last().unwrap() - 1.6).abs() < 1e-3);
}

#[test]
fn end_time_stops_the_particles_and_the_reading() {
    let snaps =
        series(&[(0.0, [0.1, 0.0, 0.0]), (1.0, [0.1, 0.0, 0.0]), (2.0, [0.1, 0.0, 0.0]), (3.0, [0.1, 0.0, 0.0])]);
    let o = PathOptions { end_time: Some(1.5), ..Default::default() };
    let r = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &o).unwrap();
    assert_eq!(r.stops, vec![(ParticleStop::EndTime, 1)]);
    assert_eq!((r.end_time, r.snapshots), (1.5, 3), "reading stops at the snapshot after the end time");
    assert_eq!(*arr(&r.mesh, "particle time").last().unwrap(), 1.5);
    assert!((pts(&r.mesh).last().unwrap().x - 0.35).abs() < 1e-6);
    // without an end time the trace runs to the last snapshot
    let r = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &PathOptions::default()).unwrap();
    assert_eq!((r.end_time, r.snapshots), (3.0, 4));
    // and start and end times between snapshots
    let o = PathOptions { start_time: Some(0.5), end_time: Some(2.5), ..Default::default() };
    let r = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &o).unwrap();
    assert_eq!(*arr(&r.mesh, "particle time").first().unwrap(), 0.5);
    assert!((pts(&r.mesh).last().unwrap().x - 0.4).abs() < 1e-6);
}

#[test]
fn stop_conditions_and_seeds_outside() {
    // No flow in two snapshots: the particle stops at once (one vertex, so no curve).
    let still = series(&[(0.0, [0.0; 3]), (1.0, [0.0; 3]), (2.0, [0.1, 0.0, 0.0])]);
    let r = run(&still, Seeds::Points(vec![[0.2, 0.5, 0.5], [5.0, 5.0, 5.0]]), &PathOptions::default()).unwrap();
    assert_eq!(r.stops, vec![(ParticleStop::ZeroSpeed, 1)]);
    assert_eq!((r.seeds, r.seeds_outside, r.curves), (2, 1, 0));
    assert!(r.mesh.lines.is_empty());
    // Starting from rest: the field is zero only in the first snapshot, so the particle moves.
    let start_up = series(&[(0.0, [0.0; 3]), (1.0, [0.2, 0.0, 0.0])]);
    let r = run(&start_up, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &PathOptions::default()).unwrap();
    assert_eq!(r.stops, vec![(ParticleStop::EndTime, 1)]);
    assert!((pts(&r.mesh).last().unwrap().x - 0.3).abs() < 1e-6);
    // The step cap.
    let o = PathOptions { max_steps: 3, ..Default::default() };
    let r = run(&series(&UNSTEADY), Seeds::Points(vec![[0.2, 0.5, 0.5]]), &o).unwrap();
    assert_eq!(r.stops, vec![(ParticleStop::MaxSteps, 1)]);
    assert_eq!(r.mesh.positions.len(), 4);
}

#[test]
fn snapshots_must_share_one_mesh() {
    let mut snaps = series(&UNSTEADY);
    snaps[1].1 = grid(3, 0.0, 1.0, |_, _, _| [0.1, 0.0, 0.0]);
    let e = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &PathOptions::default()).unwrap_err();
    assert!(e.contains("not on the same mesh") && e.contains("tetrahedra"), "{e}");
    let mut snaps = series(&UNSTEADY);
    snaps[2].1.positions[0][0] += 0.01;
    let e = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &PathOptions::default()).unwrap_err();
    assert!(e.contains("t = 2") && e.contains("moved"), "{e}");
    let mut snaps = series(&UNSTEADY);
    snaps[1].1.tets.swap(0, 1);
    let e = run(&snaps, Seeds::Points(vec![[0.2, 0.5, 0.5]]), &PathOptions::default()).unwrap_err();
    assert!(e.contains("tetrahedra differ"), "{e}");
}

#[test]
fn options_and_series_are_validated() {
    let snaps = series(&UNSTEADY);
    let seeds = || Seeds::Points(vec![[0.2, 0.5, 0.5]]);
    let err = |o: PathOptions| run(&snaps, seeds(), &o).unwrap_err();
    assert!(err(PathOptions { mode: TraceMode::Streakline, ..Default::default() }).contains("release_interval"));
    let o = PathOptions { mode: TraceMode::Streakline, release_interval: Some(-1.0), ..Default::default() };
    assert!(err(o).contains("release_interval"));
    assert!(err(PathOptions { mode: TraceMode::Timeline, ..Default::default() }).contains("at least one time"));
    let o = PathOptions { mode: TraceMode::Timeline, times: vec![1.0, 0.5], ..Default::default() };
    assert!(err(o).contains("increase"));
    let o = PathOptions { mode: TraceMode::Timeline, times: vec![0.2], start_time: Some(0.5), ..Default::default() };
    assert!(err(o).contains("before start_time"));
    let o = PathOptions { mode: TraceMode::Timeline, times: vec![1.0], end_time: Some(0.5), ..Default::default() };
    assert!(err(o).contains("after end_time"));
    assert!(err(PathOptions { start_time: Some(1.0), end_time: Some(1.0), ..Default::default() }).contains("after"));
    assert!(err(PathOptions { start_time: Some(-1.0), ..Default::default() }).contains("before the first snapshot"));
    assert!(err(PathOptions { start_time: Some(2.0), ..Default::default() }).contains("before the last snapshot"));
    assert!(err(PathOptions { end_time: Some(9.0), ..Default::default() }).contains("after the last snapshot"));
    assert!(err(PathOptions { step_fraction: 0.0, ..Default::default() }).contains("step_fraction"));
    assert!(err(PathOptions { max_steps: 0, ..Default::default() }).contains("max_steps"));
    assert!(err(PathOptions { tube_radius: Some(0.1), tube_sides: 2, ..Default::default() }).contains("sides"));
    assert!(err(PathOptions { min_speed: Some(f64::NAN), ..Default::default() }).contains("min_speed"));

    assert!(run(&snaps[..1], seeds(), &PathOptions::default()).unwrap_err().contains("two snapshots"));
    assert!(run(&[], seeds(), &PathOptions::default()).unwrap_err().contains("two snapshots"));
    let backwards = vec![(1.0, uniform([0.1, 0.0, 0.0])), (0.0, uniform([0.1, 0.0, 0.0]))];
    assert!(run(&backwards, seeds(), &PathOptions::default()).unwrap_err().contains("increase"));
    let e = pathlines(snaps.iter().map(|(t, v)| Ok((*t, v))), "p", &seeds(), &PathOptions::default()).unwrap_err();
    assert!(e.contains("3-component"), "{e}");
    // an array missing from a later snapshot
    let mut short = series(&UNSTEADY);
    short[2].1.scalars.retain(|a| a.name != "p");
    let e = run(&short, seeds(), &PathOptions::default()).unwrap_err();
    assert!(e.contains("'p'") && e.contains("t = 2"), "{e}");
    // a source error ends the trace with that error
    let failing = vec![Ok((0.0, uniform([0.1, 0.0, 0.0]))), Err("cannot read snapshot 1".to_string())];
    let e = pathlines(failing, "U", &seeds(), &PathOptions::default()).unwrap_err();
    assert_eq!(e, "cannot read snapshot 1");
}

/// A snapshot that counts how many are alive.
struct Counted {
    vol: VolumeMesh,
    live: Rc<Cell<usize>>,
}

impl Borrow<VolumeMesh> for Counted {
    fn borrow(&self) -> &VolumeMesh {
        &self.vol
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.live.set(self.live.get() - 1);
    }
}

#[test]
fn at_most_two_snapshots_are_held() {
    let (live, peak) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
    let source = (0..6).map(|k| {
        live.set(live.get() + 1);
        peak.set(peak.get().max(live.get()));
        let u = [0.05 + 0.01 * k as f32, 0.0, 0.0];
        Ok((k as f64 * 0.5, Counted { vol: uniform(u), live: Rc::clone(&live) }))
    });
    let o = PathOptions { mode: TraceMode::Streakline, release_interval: Some(0.1), ..Default::default() };
    let r = pathlines(source, "U", &Seeds::Points(vec![[0.1, 0.5, 0.5]]), &o).unwrap();
    assert_eq!((r.snapshots, r.particles), (6, 26));
    assert_eq!(peak.get(), 2);
    assert_eq!(live.get(), 0);
}

#[test]
fn tubes_and_extra_arrays() {
    let o = PathOptions { tube_radius: Some(0.02), tube_sides: 5, ..Default::default() };
    let r = run(&series(&UNSTEADY), Seeds::Points(vec![[0.2, 0.5, 0.5]]), &o).unwrap();
    assert!(r.mesh.lines.is_empty() && r.mesh.triangle_count() > 0);
    let names: Vec<&str> = r.mesh.scalars.iter().map(|a: &ScalarArray| a.name.as_str()).collect();
    assert_eq!(names, ["U", "p", "U magnitude", "particle time", "release time", "particle"]);
    assert!(r.mesh.scalars.iter().all(|a| a.values.len() == r.mesh.positions.len() * a.components as usize));
    assert_eq!(r.mesh.scalars[2].units.as_deref(), Some("m/s"));
    assert_eq!(TraceMode::parse("streakline"), Some(TraceMode::Streakline));
    assert_eq!(TraceMode::parse("path"), None);
    assert_eq!(TraceMode::Timeline.name(), "timeline");
    assert_eq!(ParticleStop::EndTime.name(), "end_time");
}

#[test]
fn magnitude_seeds_are_placed_on_the_start_snapshot() {
    let snaps = series(&UNSTEADY);
    let seeds = || Seeds::Magnitude { count: 6, seed: 7 };
    let r = run(&snaps, seeds(), &PathOptions::default()).unwrap();
    assert_eq!((r.seeds, r.seeds_outside, r.particles), (6, 0, 6));
    // deterministic for a seed, and the same points as the generator gives on the first snapshot
    let again = run(&snaps, seeds(), &PathOptions::default()).unwrap();
    assert_eq!(again.mesh.positions, r.mesh.positions);
    let first = seeds().generate(&snaps[0].1, "U").unwrap();
    let starts: Vec<[f32; 3]> = first.iter().map(|p| p.map(|v| v as f32)).collect();
    let time = arr(&r.mesh, "particle time");
    let at_start: Vec<[f32; 3]> =
        r.mesh.positions.iter().zip(time).filter(|(_, t)| **t == 0.0).map(|(p, _)| *p).collect();
    assert_eq!(at_start, starts);
    // a field that is zero everywhere at the start time cannot place them
    let still = series(&[(0.0, [0.0; 3]), (1.0, [0.1, 0.0, 0.0])]);
    assert!(run(&still, seeds(), &PathOptions::default()).unwrap_err().contains("non-zero"));
}

/// `v` with its point field `U` replaced by cell data: the mean of `U` over each tetrahedron's corners.
fn as_cell_data(mut v: VolumeMesh) -> VolumeMesh {
    let u = v.scalars.iter().find(|a| a.name == "U").unwrap().values.clone();
    let cells: Vec<f32> = v
        .tets
        .iter()
        .flat_map(|t| (0..3).map(|c| t.iter().map(|&i| u[i as usize * 3 + c]).sum::<f32>() / 4.0).collect::<Vec<_>>())
        .collect();
    v.scalars.retain(|a| a.name != "U");
    v.scalars.push(ScalarArray {
        name: "U".into(),
        location: crate::scene::ScalarLocation::Cell,
        components: 3,
        values: cells,
        units: Some("m/s".into()),
    });
    v
}

#[test]
fn cell_data_fields_are_averaged_to_the_points_in_every_snapshot() {
    // Uniform fields that change between snapshots: averaging each snapshot's cells to its points is exact, so the
    // trace equals the point-data one (it would fail or differ if only the first snapshot were averaged).
    let points = series(&UNSTEADY);
    let cells: Vec<(f64, VolumeMesh)> = points.iter().map(|(t, v)| (*t, as_cell_data(v.clone()))).collect();
    let seeds = || Seeds::Points(vec![[0.2, 0.5, 0.5], [0.3, 0.3, 0.4]]);
    let a = run(&points, seeds(), &PathOptions::default()).unwrap();
    let b = run(&cells, seeds(), &PathOptions::default()).unwrap();
    assert!(!a.averaged_from_cells && b.averaged_from_cells);
    assert_eq!((b.curves, b.stops.clone()), (2, vec![(ParticleStop::EndTime, 2)]));
    assert_eq!(a.mesh.positions.len(), b.mesh.positions.len());
    for (p, q) in pts(&a.mesh).iter().zip(pts(&b.mesh)) {
        assert!((*p - q).length() < 1e-5, "{p} vs {q}");
    }
    // The curves carry the averaged field, interpolated in time, its magnitude and units, and the point arrays.
    for n in ["U", "U magnitude", "p", "particle time"] {
        for (x, y) in arr(&a.mesh, n).iter().zip(arr(&b.mesh, n)) {
            assert!((x - y).abs() < 1e-5, "{n}: {x} vs {y}");
        }
    }
    let units = |m: &MeshData| m.scalars.iter().find(|s| s.name == "U").and_then(|s| s.units.clone());
    assert_eq!(units(&b.mesh).as_deref(), Some("m/s"));
    // Streaklines and timelines take the same path.
    let streak = PathOptions { mode: TraceMode::Streakline, release_interval: Some(0.5), ..Default::default() };
    assert!(run(&cells, seeds(), &streak).unwrap().averaged_from_cells);
    // Every snapshot needs the cell array, with three components.
    let mut missing = cells.clone();
    missing[1].1.scalars.retain(|s| s.name != "U");
    let e = run(&missing, seeds(), &PathOptions::default()).unwrap_err();
    assert!(e.contains("t = 1") && e.contains("no cell array named 'U'"), "{e}");
    let mut scalar = cells.clone();
    for (_, v) in &mut scalar {
        let a = v.scalars.iter_mut().find(|s| s.name == "U").unwrap();
        a.components = 1;
        a.values.truncate(v.tets.len());
    }
    assert!(run(&scalar, seeds(), &PathOptions::default()).unwrap_err().contains("3-component"));
    // A name that is neither a point nor a cell array is still an error.
    let e = pathlines(cells.iter().map(|(t, v)| Ok((*t, v))), "nope", &seeds(), &PathOptions::default());
    assert!(e.unwrap_err().contains("no point array named 'nope'"));
}
