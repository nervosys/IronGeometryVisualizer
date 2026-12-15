//! The `pathlines` command: unsteady particle tracing (pathlines, streaklines, timelines) over the snapshots of the
//! loaded file series, with [`igv_scene::pathlines`].
//!
//! The command reads the snapshot times from the file groups, loads only the snapshots that bracket
//! `[start_time, end_time]`, in time order and one at a time through the session's loader, and hands them to the
//! integrator as a lazy iterator, so at most two snapshot volumes are in memory. The result is one mesh added to the
//! current scene.

use crate::cfd::{index, seeds_schema, stream_options};
use crate::{CommandError, CommandSpec, Session, obj, str_param};
use igv_scene::{PathOptions, TraceMode, VolumeMesh};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;

/// Streakline releases over the span when `release_interval` is not given.
const DEFAULT_RELEASES: f64 = 50.0;
/// Timelines drawn when `times` is not given.
const DEFAULT_TIMELINES: usize = 5;

pub(crate) fn spec(vec3: &Value) -> CommandSpec {
    CommandSpec {
        name: "pathlines",
        summary: "Trace particles through the time-varying 3-component vector field of the loaded file series (a .series manifest) and add the result as one mesh of line segments, or of tubes with tubes: radius. The field is interpolated linearly in time between the two snapshots around each instant and integrated with RK4 in space and time; a step moves about step_fraction of the local cell and never crosses a snapshot time. Modes: pathline (one particle per seed released at start_time; the curve is its trajectory), streakline (a particle released from every seed every release_interval, default the span / 50; at end_time the curve of a seed joins its particles, oldest first) and timeline (the seeds released together at start_time and joined in seed order at each of times, default 5 evenly spaced times from start_time to end_time; rect seeds give one curve per row). start_time and end_time default to the first and last snapshot. Each vertex carries every point array interpolated in space and time, '<field> magnitude', 'particle time' (the solver time of a pathline vertex, or the time a streakline or timeline shows), 'release time' and 'particle' (the seed number, or the timeline number). A particle ends where it leaves the volume, where the field is below min_speed in both snapshots around it, at end_time or at max_steps; particles that left break streaklines and timelines. Only the snapshots around [start_time, end_time] are loaded, in time order, at most two at a time; every snapshot must be on the same mesh. A cell-data field (used when the first snapshot has no point array of that name) is averaged to the points in every snapshot, each source cell once, and the curves carry the averaged values; the result then has averaged_from_cells: true and a note. Seeds are as for streamlines and are placed on the snapshot at start_time.",
        params: obj(
            json!({
                "mode": {"type": "string", "enum": ["pathline", "streakline", "timeline"], "default": "pathline"},
                "volume": {"type": "integer", "minimum": 0, "default": 0, "description": "Index of the volume in each snapshot."},
                "field": {"type": "string", "description": "Name of a 3-component point array present in every snapshot, or of a cell array (averaged to the points)."},
                "seeds": seeds_schema(vec3),
                "start_time": {"type": "number", "description": "Release time (the first streakline release). Default: the first snapshot time."},
                "end_time": {"type": "number", "description": "Default: the last snapshot time."},
                "release_interval": {"type": "number", "exclusiveMinimum": 0, "description": "Streaklines: time between releases. Default: (end_time - start_time) / 50."},
                "times": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 1000, "description": "Timelines: increasing times inside [start_time, end_time]. Default: 5 evenly spaced times from start_time to end_time."},
                "step_fraction": {"type": "number", "exclusiveMinimum": 0, "default": 0.25, "description": "Step length as a fraction of the local tetrahedron size."},
                "max_steps": {"type": "integer", "minimum": 1, "default": 10000, "description": "Step cap per particle."},
                "min_speed": {"type": "number", "minimum": 0, "description": "Stop below this speed. Default: 1e-6 of the largest field magnitude in the first two snapshots used."},
                "tubes": {"type": "number", "exclusiveMinimum": 0, "description": "Tube radius, in source units. Without it the result is line segments."},
                "tube_sides": {"type": "integer", "minimum": 3, "default": 8},
                "name": {"type": "string"},
            }),
            &["field", "seeds"],
        ),
    }
}

fn time_param(p: &Value, k: &str) -> Result<Option<f64>, CommandError> {
    match p.get(k) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|t| t.is_finite())
            .map(Some)
            .ok_or_else(|| CommandError::params(format!("{k} must be a finite number"))),
    }
}

impl Session {
    /// The snapshots of the series the current file group belongs to, in manifest order: (time, group index).
    fn series_snapshots(&self) -> Result<(PathBuf, Vec<(f64, usize)>), CommandError> {
        let manifest = self.groups.current_frame().map(|f| f.manifest.clone()).ok_or_else(|| {
            CommandError::new("not_found", "pathlines need a loaded file series: open a .series manifest first")
        })?;
        let mut frames: Vec<(usize, f64, usize)> = (0..self.groups.len())
            .filter_map(|g| self.groups.frame(g).filter(|f| f.manifest == manifest).map(|f| (f.index, f.time, g)))
            .collect();
        frames.sort_by_key(|f| f.0);
        Ok((manifest, frames.into_iter().map(|(_, t, g)| (t, g)).collect()))
    }

    pub(crate) fn pathlines_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let mode = match p.get("mode") {
            None => TraceMode::Pathline,
            Some(v) => v
                .as_str()
                .and_then(TraceMode::parse)
                .ok_or_else(|| CommandError::params("mode must be pathline, streakline or timeline"))?,
        };
        let field = str_param(p, "field")?;
        let vi = index(p, "volume")?.unwrap_or(0);
        let seeds = self.resolve_seeds(p, vi)?;
        let stream = stream_options(p, false)?;
        let (manifest, frames) = self.series_snapshots()?;
        let (first, last) = (frames[0].0, frames[frames.len() - 1].0);
        if frames.len() < 2 {
            return Err(CommandError::params("the series has one snapshot; pathlines need at least two"));
        }
        let start = time_param(p, "start_time")?.unwrap_or(first);
        let end = time_param(p, "end_time")?.unwrap_or(last);
        if !(first..last).contains(&start) {
            return Err(CommandError::params(format!(
                "start_time ({start}) must be in [{first}, {last}), the span of the series before its last snapshot"
            )));
        }
        if !(end > start && end <= last) {
            return Err(CommandError::params(format!(
                "end_time ({end}) must be after start_time ({start}) and at most the last snapshot time ({last})"
            )));
        }
        let release_interval = match (mode, time_param(p, "release_interval")?) {
            (_, Some(dr)) if dr <= 0.0 => {
                return Err(CommandError::params("release_interval must be a positive number"));
            }
            (TraceMode::Streakline, None) => Some((end - start) / DEFAULT_RELEASES),
            (_, dr) => dr,
        };
        let times = match p.get("times") {
            Some(v) => {
                let a = v.as_array().ok_or_else(|| CommandError::params("times must be an array of numbers"))?;
                a.iter()
                    .map(|t| t.as_f64().filter(|t| t.is_finite()))
                    .collect::<Option<Vec<f64>>>()
                    .ok_or_else(|| CommandError::params("times must be finite numbers"))?
            }
            None if mode == TraceMode::Timeline => (0..DEFAULT_TIMELINES)
                .map(|k| start + (end - start) * k as f64 / (DEFAULT_TIMELINES - 1) as f64)
                .collect(),
            None => Vec::new(),
        };
        let o = PathOptions {
            mode,
            start_time: Some(start),
            end_time: Some(end),
            release_interval,
            times: if mode == TraceMode::Timeline { times.clone() } else { Vec::new() },
            step_fraction: stream.step_fraction,
            max_steps: stream.max_steps,
            min_speed: stream.min_speed,
            tube_radius: stream.tube_radius,
            tube_sides: stream.tube_sides,
        };
        // Only the snapshots from the last one at or before start_time to the first one at or after end_time.
        let lo = frames.iter().rposition(|f| f.0 <= start).unwrap_or(0);
        let hi = frames.iter().position(|f| f.0 >= end).unwrap_or(frames.len() - 1);
        let failure: RefCell<Option<CommandError>> = RefCell::new(None);
        let snapshots = frames[lo..=hi].iter().map(|&(t, g)| -> Result<(f64, Arc<VolumeMesh>), String> {
            let loaded =
                self.groups.paths(g).ok_or_else(|| CommandError::new("not_found", "missing file group")).and_then(
                    |paths| {
                        let scene = self.load_paths(paths)?;
                        scene.and_then(|s| s.volumes.get(vi).cloned()).ok_or_else(|| {
                            CommandError::new(
                                "not_found",
                                format!("the snapshot at t = {t} ({}) has no volume {vi}", paths[0].display()),
                            )
                        })
                    },
                );
            loaded.map(|v| (t, v)).map_err(|e| {
                let message = e.message.clone();
                *failure.borrow_mut() = Some(e);
                message
            })
        });
        let result = igv_scene::pathlines(snapshots, field, &seeds, &o);
        if let Some(e) = failure.into_inner() {
            return Err(e);
        }
        let r = result.map_err(|e| CommandError::new("invalid_params", e))?;
        let label = manifest.file_name().map_or_else(|| manifest.display().to_string(), |n| n.to_string_lossy().into());
        let mut out = self.add_result(r.mesh, format!("series {label}, volume {vi}"), p);
        out["mode"] = json!(mode.name());
        out["seeds"] = json!(r.seeds);
        out["seeds_outside"] = json!(r.seeds_outside);
        out["particles"] = json!(r.particles);
        out["curves"] = json!(r.curves);
        out["stops"] = Value::Object(r.stops.iter().map(|(why, n)| (why.name().to_string(), json!(n))).collect());
        out["start_time"] = json!(r.start_time);
        out["end_time"] = json!(r.end_time);
        out["snapshots_loaded"] = json!(r.snapshots);
        out["averaged_from_cells"] = json!(r.averaged_from_cells);
        if r.averaged_from_cells {
            out["note"] = json!(format!(
                "'{field}' is cell data; it was averaged to the points (each source cell once) in every snapshot before integrating"
            ));
        }
        match mode {
            TraceMode::Streakline => out["release_interval"] = json!(release_interval),
            TraceMode::Timeline => out["times"] = json!(r.times),
            TraceMode::Pathline => {}
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::Session;
    use crate::tests::TestSeries;
    use igv_scene::{FormatInfo, LoadError, Loader, ScalarArray, ScalarLocation, Scene, VolumeMesh};
    use regex::Regex;
    use serde_json::json;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    /// `n`^3 hexahedra on the unit cube as an ASCII VTK unstructured grid, with the uniform point vector "U", the
    /// point scalar "p" = x and the same uniform vector as cell data, "Uc".
    fn vtu(n: usize, u: [f32; 3]) -> String {
        let m = n + 1;
        let id = |i: usize, j: usize, k: usize| i + m * (j + m * k);
        let mut points = String::new();
        let mut p = String::new();
        let mut uu = String::new();
        for k in 0..m {
            for j in 0..m {
                for i in 0..m {
                    let x = i as f32 / n as f32;
                    points += &format!("{x} {} {} ", j as f32 / n as f32, k as f32 / n as f32);
                    p += &format!("{x} ");
                    uu += &format!("{} {} {} ", u[0], u[1], u[2]);
                }
            }
        }
        let (mut conn, mut offsets, mut types, mut uc) = (String::new(), String::new(), String::new(), String::new());
        let mut c = 0;
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    for (di, dj, dk) in
                        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
                    {
                        conn += &format!("{} ", id(i + di, j + dj, k + dk));
                    }
                    c += 1;
                    offsets += &format!("{} ", 8 * c);
                    types += "12 ";
                    uc += &format!("{} {} {} ", u[0], u[1], u[2]);
                }
            }
        }
        format!(
            r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="{}" NumberOfCells="{c}">
  <PointData>
    <DataArray Name="U" type="Float32" NumberOfComponents="3" format="ascii">{uu}</DataArray>
    <DataArray Name="p" type="Float32" format="ascii">{p}</DataArray>
  </PointData>
  <CellData>
    <DataArray Name="Uc" type="Float32" NumberOfComponents="3" format="ascii">{uc}</DataArray>
  </CellData>
  <Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">{points}</DataArray></Points>
  <Cells>
    <DataArray Name="connectivity" type="Int32" format="ascii">{conn}</DataArray>
    <DataArray Name="offsets" type="Int32" format="ascii">{offsets}</DataArray>
    <DataArray Name="types" type="UInt8" format="ascii">{types}</DataArray>
  </Cells>
</Piece></UnstructuredGrid>
</VTKFile>"#,
            m * m * m
        )
    }

    /// Reads the ASCII `.vtu` files [`vtu`] writes (igv-command does not depend on igv-load) and logs every load.
    struct VtuLoader {
        log: Arc<Mutex<Vec<PathBuf>>>,
    }

    fn parse_vtu(text: &str) -> Option<VolumeMesh> {
        let array = Regex::new(r#"<DataArray([^>]*)>([^<]*)</DataArray>"#).unwrap();
        let name = Regex::new(r#"Name="([^"]*)""#).unwrap();
        let comps = Regex::new(r#"NumberOfComponents="(\d+)""#).unwrap();
        let mut v = VolumeMesh { name: "flow".into(), ..Default::default() };
        let (mut conn, mut offsets, mut types) = (Vec::new(), Vec::new(), Vec::new());
        let cells = text.find("<CellData>").zip(text.find("</CellData>")).map_or(0..0, |(a, b)| a..b);
        let mut cell_arrays = Vec::new();
        for cap in array.captures_iter(text) {
            let nums: Vec<f64> = cap[2].split_whitespace().map(|x| x.parse().ok()).collect::<Option<_>>()?;
            let n = name.captures(&cap[1]).map(|c| c[1].to_string());
            match n.as_deref() {
                None => {
                    v.positions =
                        nums.as_chunks::<3>().0.iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect()
                }
                Some("connectivity") => conn = nums.iter().map(|x| *x as u32).collect(),
                Some("offsets") => offsets = nums.iter().map(|x| *x as usize).collect(),
                Some("types") => types = nums.iter().map(|x| *x as u8).collect(),
                Some(n) if cells.contains(&cap.get(0)?.start()) => cell_arrays.push(ScalarArray {
                    name: n.into(),
                    location: ScalarLocation::Cell,
                    components: comps.captures(&cap[1]).map_or(Some(1), |c| c[1].parse().ok())?,
                    values: nums.iter().map(|x| *x as f32).collect(),
                    units: None,
                }),
                Some(n) => v.scalars.push(ScalarArray {
                    name: n.into(),
                    location: ScalarLocation::Point,
                    components: comps.captures(&cap[1]).map_or(Some(1), |c| c[1].parse().ok())?,
                    values: nums.iter().map(|x| *x as f32).collect(),
                    units: None,
                }),
            }
        }
        let mut begin = 0;
        for (end, ty) in offsets.iter().zip(types) {
            v.add_cell(ty, conn.get(begin..*end)?)?;
            begin = *end;
        }
        // Cell data is per tetrahedron in a VolumeMesh: repeat each cell's tuple for the tetrahedra it was split into.
        for mut a in cell_arrays {
            let k = a.components.max(1) as usize;
            a.values = v.source_cell.iter().flat_map(|&c| a.values[c as usize * k..][..k].to_vec()).collect();
            v.scalars.push(a);
        }
        Some(v)
    }

    impl Loader for VtuLoader {
        fn load(&self, path: &Path) -> Result<Scene, LoadError> {
            self.log.lock().unwrap().push(path.to_path_buf());
            let text = std::fs::read_to_string(path).map_err(|e| LoadError::NotFound(e.to_string()))?;
            let vol = parse_vtu(&text).ok_or_else(|| LoadError::Parse("bad vtu".into()))?;
            let mut s = Scene::new("flow");
            s.add_volume(vol);
            Ok(s)
        }

        fn formats(&self) -> Vec<FormatInfo> {
            Vec::new()
        }
    }

    /// A series of `.vtu` snapshots beside its manifest; the files are removed on drop.
    struct Case {
        manifest: TestSeries,
        files: Vec<PathBuf>,
    }

    impl Drop for Case {
        fn drop(&mut self) {
            for f in &self.files {
                let _ = std::fs::remove_file(f);
            }
        }
    }

    /// Write one snapshot per `(time, grid cells per axis, U)`.
    fn case(test: &str, snaps: &[(f64, usize, [f32; 3])]) -> Case {
        let dir = std::env::temp_dir();
        let mut files = Vec::new();
        let mut entries = Vec::new();
        for (k, (t, n, u)) in snaps.iter().enumerate() {
            let name = format!("igv-{test}-{}-{k}.vtu", std::process::id());
            std::fs::write(dir.join(&name), vtu(*n, *u)).unwrap();
            files.push(dir.join(&name));
            entries.push(json!({"name": name, "time": t}));
        }
        let manifest = TestSeries::write(test, &json!({"file-series-version": "1.0", "files": entries}).to_string());
        Case { manifest, files }
    }

    fn session() -> (Session, Arc<Mutex<Vec<PathBuf>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (Session::new(Arc::new(VtuLoader { log: Arc::clone(&log) })), log)
    }

    fn loaded(log: &Mutex<Vec<PathBuf>>, case: &Case) -> Vec<usize> {
        let mut log = log.lock().unwrap();
        let out = log.iter().map(|p| case.files.iter().position(|f| f == p).unwrap()).collect();
        log.clear();
        out
    }

    const UNSTEADY: [(f64, usize, [f32; 3]); 3] =
        [(0.0, 2, [0.1, 0.05, 0.0]), (1.0, 2, [0.3, 0.05, 0.0]), (2.0, 2, [0.1, -0.05, 0.0])];

    #[test]
    fn pathlines_follow_the_loaded_series() {
        let c = case("pathline-cmd", &UNSTEADY);
        let (mut s, log) = session();
        let p = json!({"field": "U", "seeds": {"type": "points", "points": [[0.2, 0.5, 0.5]]}});
        assert_eq!(s.execute("pathlines", p.clone()).unwrap_err().code, "not_found", "no series yet");
        s.execute("open", json!({"path": c.manifest.0})).unwrap();
        assert_eq!(loaded(&log, &c), [0]);

        let r = s
            .execute(
                "pathlines",
                json!({"field": "U", "name": "path", "seeds": {"type": "points", "points": [[0.2, 0.5, 0.5]]}}),
            )
            .unwrap();
        // every snapshot loaded once, in time order
        assert_eq!(loaded(&log, &c), [0, 1, 2]);
        assert_eq!(
            (r["added"].clone(), r["name"].clone(), r["mode"].clone()),
            (json!(true), json!("path"), json!("pathline"))
        );
        assert!(r["source"].as_str().unwrap().starts_with("series igv-pathline-cmd-"), "{}", r["source"]);
        assert_eq!(
            (r["seeds"].clone(), r["seeds_outside"].clone(), r["curves"].clone()),
            (json!(1), json!(0), json!(1))
        );
        assert_eq!(r["stops"], json!({"end_time": 1}));
        assert_eq!(
            (r["start_time"].clone(), r["end_time"].clone(), r["snapshots_loaded"].clone()),
            (json!(0.0), json!(2.0), json!(3))
        );
        for n in ["U", "p", "U magnitude", "particle time", "release time", "particle"] {
            assert!(r["arrays"].as_array().unwrap().iter().any(|a| a == n), "{n}");
        }
        assert_eq!(r["averaged_from_cells"], false);
        assert!(r.get("note").is_none());
        // the exact pathline of the piecewise-linear-in-time uniform field ends at (0.6, 0.55, 0.5)
        let m = &s.scene.meshes[r["mesh"].as_u64().unwrap() as usize];
        let end = m.positions.last().unwrap();
        assert!((end[0] - 0.6).abs() < 1e-5 && (end[1] - 0.55).abs() < 1e-5 && (end[2] - 0.5).abs() < 1e-6, "{end:?}");
        assert_eq!(s.scene.meshes.len(), 1);

        // recorded for replay: the history opens the series and traces again
        let h = s.execute("history", json!({})).unwrap();
        let (mut replay, _) = session();
        replay.execute("replay", h).unwrap();
        assert_eq!(replay.scene.meshes.len(), 1);
        assert_eq!(replay.scene.meshes[0].positions, s.scene.meshes[0].positions);

        // in the background, with the same result
        let job = s.cfd_job("pathlines", &p).unwrap();
        let prepared = std::thread::spawn(move || job.run()).join().unwrap().unwrap();
        let bg = s.finish_cfd_job(prepared).unwrap();
        assert_eq!(bg["curves"], 1);
        assert_eq!(s.scene.meshes.len(), 2);
        assert_eq!(s.scene.meshes[1].positions, s.scene.meshes[0].positions);
    }

    #[test]
    fn only_the_snapshots_around_the_time_span_are_loaded() {
        let snaps: Vec<(f64, usize, [f32; 3])> = (0..5).map(|k| (k as f64, 2, [0.05, 0.0, 0.0])).collect();
        let c = case("pathline-span", &snaps);
        let (mut s, log) = session();
        s.execute("open", json!({"path": c.manifest.0, "frame": 3})).unwrap();
        loaded(&log, &c);
        let r = s
            .execute("pathlines", json!({"field": "U", "start_time": 1.25, "end_time": 2.5, "seeds": {"type": "points", "points": [[0.2, 0.5, 0.5]]}}))
            .unwrap();
        assert_eq!(loaded(&log, &c), [1, 2, 3]);
        assert_eq!((r["start_time"].clone(), r["end_time"].clone()), (json!(1.25), json!(2.5)));
        let m = s.scene.meshes.last().unwrap();
        assert!((m.positions.last().unwrap()[0] - (0.2 + 0.05 * 1.25)).abs() < 1e-6);
        // the end exactly on a snapshot does not load the one after it
        s.execute(
            "pathlines",
            json!({"field": "U", "end_time": 1, "seeds": {"type": "points", "points": [[0.2, 0.5, 0.5]]}}),
        )
        .unwrap();
        assert_eq!(loaded(&log, &c), [0, 1]);
    }

    #[test]
    fn streaklines_and_timelines_with_their_defaults() {
        let c = case("streak-cmd", &UNSTEADY);
        let (mut s, _) = session();
        s.execute("open", json!({"path": c.manifest.0})).unwrap();
        let line = json!({"type": "line", "a": [0.2, 0.2, 0.5], "b": [0.2, 0.8, 0.5], "count": 3});
        let r = s.execute("pathlines", json!({"mode": "streakline", "field": "U", "seeds": line})).unwrap();
        assert_eq!(r["release_interval"], json!(2.0 / 50.0));
        assert_eq!((r["particles"].clone(), r["curves"].clone()), (json!(3 * 51), json!(3)));
        assert_eq!(r["stops"], json!({"end_time": 153}));
        let r = s
            .execute(
                "pathlines",
                json!({"mode": "streakline", "field": "U", "release_interval": 0.5, "tubes": 0.01, "seeds": line}),
            )
            .unwrap();
        assert_eq!(r["particles"], 3 * 5);
        assert!(r["triangles"].as_u64().unwrap() > 0 && r["line_segments"] == 0);

        let r = s.execute("pathlines", json!({"mode": "timeline", "field": "U", "seeds": line})).unwrap();
        assert_eq!(r["times"], json!([0.0, 0.5, 1.0, 1.5, 2.0]));
        assert_eq!(
            (r["curves"].clone(), r["vertices"].clone(), r["line_segments"].clone()),
            (json!(5), json!(15), json!(10))
        );
        let r = s
            .execute(
                "pathlines",
                json!({"mode": "timeline", "field": "U", "times": [0.5, 2], "start_time": 0.5, "seeds": line}),
            )
            .unwrap();
        assert_eq!((r["times"].clone(), r["curves"].clone()), (json!([0.5, 2.0]), json!(2)));
        // magnitude seeds, as for streamlines and field lines
        let r = s
            .execute("pathlines", json!({"field": "U", "seeds": {"type": "magnitude", "count": 4, "seed": 3}}))
            .unwrap();
        assert_eq!((r["seeds"].clone(), r["curves"].clone()), (json!(4), json!(4)));
        assert_eq!(s.scene.meshes.len(), 5);
    }

    /// A cell-data field is averaged to the points in every snapshot, and the result says so.
    #[test]
    fn cell_data_fields_are_averaged_to_the_points() {
        let c = case("pathline-cells", &UNSTEADY);
        let (mut s, _log) = session();
        s.execute("open", json!({"path": c.manifest.0})).unwrap();
        let p = json!({"field": "Uc", "seeds": {"type": "points", "points": [[0.2, 0.5, 0.5]]}});
        let r = s.execute("pathlines", p).unwrap();
        assert_eq!(r["averaged_from_cells"], true);
        assert!(r["note"].as_str().unwrap().contains("averaged to the points"), "{}", r["note"]);
        for n in ["Uc", "Uc magnitude", "p", "particle time"] {
            assert!(r["arrays"].as_array().unwrap().iter().any(|a| a == n), "{n}");
        }
        // the cells hold the same uniform fields as the points, so the pathline is the point-data one
        let m = &s.scene.meshes[r["mesh"].as_u64().unwrap() as usize];
        let end = m.positions.last().unwrap();
        assert!((end[0] - 0.6).abs() < 1e-5 && (end[1] - 0.55).abs() < 1e-5 && (end[2] - 0.5).abs() < 1e-6, "{end:?}");
    }

    #[test]
    fn pathline_errors() {
        let c = case("pathline-errors", &UNSTEADY);
        let (mut s, _) = session();
        s.execute("open", json!({"path": c.manifest.0})).unwrap();
        let seeds = json!({"type": "points", "points": [[0.2, 0.5, 0.5]]});
        let code = |s: &mut Session, extra: serde_json::Value| {
            let mut p = json!({"field": "U", "seeds": seeds});
            for (k, v) in extra.as_object().unwrap() {
                p[k] = v.clone();
            }
            let e = s.execute("pathlines", p).unwrap_err();
            (e.code, e.message)
        };
        assert_eq!(code(&mut s, json!({"mode": "swirl"})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p"})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "nope"})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"start_time": -1})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"start_time": 2})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"end_time": 3})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"start_time": 1, "end_time": 0.5})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"start_time": "soon"})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"mode": "streakline", "release_interval": 0})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"mode": "timeline", "times": [3]})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"mode": "timeline", "times": "now"})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"max_steps": 0})).0, "invalid_params");
        assert_eq!(code(&mut s, json!({"volume": 2})).0, "not_found");
        assert!(s.scene.meshes.is_empty());

        // a snapshot on a different mesh
        let c = case("pathline-topology", &[(0.0, 2, [0.1, 0.0, 0.0]), (1.0, 3, [0.1, 0.0, 0.0])]);
        s.execute("open", json!({"path": c.manifest.0})).unwrap();
        let (code_, message) = code(&mut s, json!({}));
        assert_eq!(code_, "invalid_params");
        assert!(message.contains("same mesh"), "{message}");

        // a snapshot that cannot be loaded keeps the loader's error
        let c = case("pathline-missing", &UNSTEADY);
        s.execute("open", json!({"path": c.manifest.0})).unwrap();
        std::fs::remove_file(&c.files[2]).unwrap();
        let (code_, message) = code(&mut s, json!({}));
        assert_eq!(code_, "not_found");
        assert!(message.contains("pathline-missing"), "{message}");

        // a single snapshot, and a plain file instead of a series
        let one = case("pathline-one", &UNSTEADY[..1]);
        s.execute("open", json!({"path": one.manifest.0})).unwrap();
        assert!(code(&mut s, json!({})).1.contains("at least two"));
        s.execute("open", json!({"path": one.files[0]})).unwrap();
        assert_eq!(code(&mut s, json!({})).0, "not_found");
    }
}
