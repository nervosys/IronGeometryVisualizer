//! Session tests for the filter pipeline, the colouring range across time and playback over snapshot groups.

use crate::{FileLoad, Session};
use igv_scene::{FormatInfo, LoadError, Loader, MeshData, ScalarArray, ScalarLocation, Scene, VolumeMesh};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Snapshots named `s<k>.vtu` carry a point field `p` = k + vertex index on a tetrahedron and a wall triangle;
/// `nofield.vtu` has the geometry without fields; other names give a plain triangle.
struct FieldLoader;

fn field(values: Vec<f32>) -> Vec<ScalarArray> {
    vec![ScalarArray { name: "p".into(), location: ScalarLocation::Point, components: 1, values, units: None }]
}

impl Loader for FieldLoader {
    fn load(&self, path: &Path) -> Result<Scene, LoadError> {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        if stem == "missing" {
            return Err(LoadError::NotFound(stem));
        }
        let k = stem.strip_prefix('s').and_then(|d| d.parse::<f32>().ok());
        let mut s = Scene::new(stem.clone());
        let fields = |n: usize| k.map(|k| field((0..n).map(|i| k + i as f32).collect())).unwrap_or_default();
        s.add_mesh(
            MeshData {
                name: "wall".into(),
                positions: vec![[0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]],
                indices: vec![0, 1, 2],
                scalars: fields(3),
                ..Default::default()
            },
            None,
        );
        if k.is_some() || stem == "nofield" {
            s.add_volume(VolumeMesh {
                name: "cells".into(),
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                tets: vec![[0, 1, 2, 3]],
                scalars: fields(4),
                ..Default::default()
            });
        }
        Ok(s)
    }

    fn formats(&self) -> Vec<FormatInfo> {
        Vec::new()
    }
}

struct Manifest(PathBuf);

impl Manifest {
    fn write(test: &str, entries: &[(&str, f64)]) -> Self {
        let files: Vec<Value> = entries.iter().map(|(n, t)| json!({"name": n, "time": t})).collect();
        let path = std::env::temp_dir().join(format!("igv-tl-{test}-{}.series", std::process::id()));
        std::fs::write(&path, json!({"file-series-version": "1.0", "files": files}).to_string()).unwrap();
        Self(path)
    }
}

impl Drop for Manifest {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn session() -> Session {
    Session::new(Arc::new(FieldLoader))
}

fn arrays(s: &Session, mesh: usize) -> Vec<String> {
    s.scene.meshes[mesh].scalars.iter().map(|a| a.name.clone()).collect()
}

fn values(s: &Session, mesh: usize, name: &str) -> Vec<f32> {
    s.scene.meshes[mesh].scalars.iter().find(|a| a.name == name).unwrap().values.clone()
}

fn cut() -> Value {
    json!({"origin": [0.25, 0.0, 0.0], "normal": [1, 0, 0], "name": "cut"})
}

#[test]
fn the_pipeline_runs_again_on_every_snapshot_step() {
    let m = Manifest::write("rerun", &[("s1.vtu", 0.0), ("s2.vtu", 1.0), ("s5.vtu", 2.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("calculate", json!({"expression": "2 * p", "result_name": "p2"})).unwrap();
    s.execute("slice", cut()).unwrap();
    assert_eq!(s.scene.meshes.len(), 2);
    let listed = s.execute("list_filters", json!({})).unwrap();
    assert_eq!(listed["count"], 2);
    assert_eq!(listed["filters"][1]["name"], "slice");
    assert_eq!(listed["filters"][1]["params"], cut());

    let next = s.execute("load_next_file_group", json!({"keep_camera": true})).unwrap();
    assert_eq!(next["filters"], json!({"applied": 2, "skipped": []}));
    assert_eq!(s.scene.meshes.len(), 2, "the slice was derived again on the new snapshot");
    assert_eq!(s.scene.meshes[1].name, "cut");
    assert!(arrays(&s, 1).contains(&"p2".to_string()), "the calculated field reached the slice");
    // p on snapshot 2 runs from 2 at the origin; the slice at x = 0.25 interpolates it, so p2 = 2 p.
    let (p, p2) = (values(&s, 1, "p"), values(&s, 1, "p2"));
    assert!(p.iter().zip(&p2).all(|(a, b)| (2.0 * a - b).abs() < 1e-5));
    assert!(p.iter().all(|v| *v >= 2.0));
    assert_eq!(s.scene.instances.len(), 2);

    // A one-off slice is not kept.
    s.execute("slice", json!({"normal": [0, 1, 0], "persist": false})).unwrap();
    assert_eq!(s.scene.meshes.len(), 3);
    assert_eq!(s.filters().len(), 2);
    let stats = s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(stats["filters"]["applied"], 2);
    assert_eq!(s.scene.meshes.len(), 2, "the non-persistent slice did not follow");
    assert!(values(&s, 1, "p").iter().all(|v| *v >= 5.0));
    assert_eq!(s.execute("slice", json!({"normal": [0, 0, 1], "persist": 1})).unwrap_err().code, "invalid_params");
}

#[test]
fn a_filter_whose_field_is_missing_is_skipped_with_a_warning() {
    let m = Manifest::write("missing", &[("s1.vtu", 0.0), ("nofield.vtu", 1.0), ("s3.vtu", 2.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("iso_surface", json!({"field": "p", "value": 3.5, "name": "iso"})).unwrap();
    s.execute("slice", cut()).unwrap();
    let step = s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(step["filters"]["applied"], 1);
    let skipped = &step["filters"]["skipped"];
    assert_eq!(skipped.as_array().unwrap().len(), 1);
    assert_eq!(skipped[0]["index"], 0);
    assert_eq!(skipped[0]["name"], "iso_surface");
    assert_eq!(s.scene.metadata["solver_time"], "1", "the load itself succeeded");
    assert_eq!(s.scene.meshes.len(), 2, "the slice still ran");
    assert_eq!(s.filters().len(), 2, "a skipped filter stays in the pipeline");
    let back = s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(back["filters"]["applied"], 2);
    assert_eq!(s.scene.meshes.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["wall", "iso", "cut"]);
}

#[test]
fn the_pipeline_and_its_edits_replay_from_the_history() {
    let m = Manifest::write("replay", &[("s1.vtu", 0.0), ("s2.vtu", 0.5), ("s3.vtu", 1.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("slice", cut()).unwrap();
    s.execute("contour", json!({"field": "p", "values": [3.5], "name": "iso"})).unwrap();
    s.execute("slice", json!({"normal": [0, 1, 0], "persist": false})).unwrap();
    s.execute("load_next_file_group", json!({})).unwrap();
    s.execute("remove_filter", json!({"index": 0})).unwrap();
    s.execute("calculate", json!({"mesh": 0, "expression": "p + 1", "result_name": "q"})).unwrap();
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.filters().len(), 2);
    s.execute("list_filters", json!({})).unwrap();

    let history = s.execute("history", json!({})).unwrap();
    assert!(!history["commands"].as_array().unwrap().iter().any(|c| c["name"] == "list_filters"));
    let mut replay = session();
    replay.execute("replay", json!({"commands": history["commands"]})).unwrap();
    assert_eq!(replay.filters(), s.filters());
    assert_eq!(replay.scene.meshes.len(), s.scene.meshes.len());
    for (a, b) in replay.scene.meshes.iter().zip(&s.scene.meshes) {
        assert_eq!((a.name.as_str(), a.positions.len()), (b.name.as_str(), b.positions.len()));
        assert_eq!(a.scalars, b.scalars);
    }
    assert_eq!(replay.scene.metadata["solver_time"], "1");

    // Removing rebuilds the current snapshot from its files; clearing leaves only what was loaded.
    let removed = s.execute("remove_filter", json!({"index": 1})).unwrap();
    assert_eq!(removed["rebuilt"], true);
    assert_eq!(removed["removed"][0]["name"], "calculate");
    assert_eq!(arrays(&s, 0), ["p"]);
    assert_eq!(s.scene.meshes.len(), 2, "the contour is still derived");
    assert_eq!(s.execute("remove_filter", json!({"index": 7})).unwrap_err().code, "not_found");
    let cleared = s.execute("clear_filters", json!({"rebuild": false})).unwrap();
    assert_eq!((cleared["count"].clone(), cleared["rebuilt"].clone()), (json!(0), json!(false)));
    assert_eq!(s.scene.meshes.len(), 2, "without rebuild the derived content stays until the next load");
    s.execute("load_previous_file_group", json!({})).unwrap();
    assert_eq!(s.scene.meshes.len(), 1);
}

#[test]
fn appending_a_file_runs_the_pipeline_on_the_whole_group() {
    let mut s = session();
    s.execute("open", json!({"path": "s1.vtu"})).unwrap();
    s.execute("slice", cut()).unwrap();
    let r = s.execute("open", json!({"path": "extra.stl", "append": true})).unwrap();
    assert_eq!(r["filters"]["applied"], 1);
    let names: Vec<&str> = s.scene.meshes.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["wall", "wall", "cut"], "loaded files first, derived content after");
    assert_eq!(s.files.len(), 2);
    s.execute("clear", json!({})).unwrap();
    assert!(s.filters().is_empty());
}

#[test]
fn background_loads_run_the_pipeline_on_the_worker() {
    let m = Manifest::write("worker", &[("s1.vtu", 0.0), ("s2.vtu", 1.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("slice", cut()).unwrap();
    let epoch = s.load_epoch();
    let load = s.file_load();
    let prepared =
        std::thread::spawn(move || load.command("load_file_group", json!({"index": 1, "keep_camera": true})))
            .join()
            .unwrap()
            .unwrap();
    assert_eq!(s.scene.metadata["solver_time"], "0", "nothing changes before the result is installed");
    let out = s.finish_file_load(prepared);
    assert_eq!(out["filters"]["applied"], 1);
    assert_eq!(s.scene.meshes.len(), 2);
    assert_eq!(s.scene.metadata["solver_time"], "1");
    assert_ne!(s.load_epoch(), epoch);
    assert!(FileLoad::supports("seek_time"));
}

#[test]
fn colouring_range_modes_across_snapshots() {
    let m = Manifest::write("range", &[("s1.vtu", 0.0), ("s4.vtu", 1.0), ("s2.vtu", 2.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("set_options", json!({"options": {"scalar_coloring": "p"}})).unwrap();
    assert_eq!(s.execute("coloring_range", json!({})).unwrap()["mode"], "per_snapshot");
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.options.scalar_range, None, "per snapshot leaves the range automatic");

    // Union: starts from the current snapshot (p 4..6) and grows as snapshots load.
    let u = s.execute("coloring_range", json!({"mode": "union"})).unwrap();
    assert_eq!((u["mode"].clone(), u["range"].clone()), (json!("union"), json!([4.0, 6.0])));
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.options.scalar_range, Some([2.0, 6.0]));
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.options.scalar_range, Some([1.0, 6.0]));
    assert_eq!(s.execute("coloring_range", json!({})).unwrap()["snapshots"], 3);
    // Another array starts the union again.
    s.execute("calculate", json!({"mesh": 0, "expression": "10 * p", "result_name": "q"})).unwrap();
    s.execute("set_options", json!({"options": {"scalar_coloring": "q"}})).unwrap();
    assert_eq!(s.options.scalar_range, Some([10.0, 30.0]));

    // Fixed, and setting the range option directly, both leave union mode.
    let f = s.execute("coloring_range", json!({"mode": "fixed", "range": [0, 100]})).unwrap();
    assert_eq!(f["mode"], "fixed");
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.options.scalar_range, Some([0.0, 100.0]));
    s.execute("coloring_range", json!({"mode": "union"})).unwrap();
    s.execute("set_options", json!({"options": {"scalar_range": [1, 2]}})).unwrap();
    assert_eq!(s.execute("coloring_range", json!({})).unwrap()["mode"], "fixed");
    s.execute("coloring_range", json!({"mode": "per_snapshot"})).unwrap();
    assert_eq!(s.options.scalar_range, None);
    let bad = s.execute("coloring_range", json!({"mode": "fixed", "range": [3, 1]})).unwrap_err();
    assert_eq!(bad.code, "invalid_params");

    // Scan: every snapshot of the series at once, with the pipeline (q is calculated on each one).
    let mut fresh = session();
    fresh.execute("open", json!({"path": m.0})).unwrap();
    fresh.execute("calculate", json!({"mesh": 0, "expression": "10 * p", "result_name": "q"})).unwrap();
    fresh.execute("set_options", json!({"options": {"scalar_coloring": "q"}})).unwrap();
    let scan = fresh.execute("coloring_range", json!({"mode": "union", "scan": true})).unwrap();
    assert_eq!(scan["scanned"], 2);
    assert_eq!(scan["range"], json!([10.0, 60.0]));
    assert_eq!(fresh.scene.metadata["solver_time"], "0", "scanning does not change the snapshot shown");

    // The mode replays from the history.
    let history = fresh.execute("history", json!({})).unwrap();
    let mut replay = session();
    replay.execute("replay", json!({"commands": history["commands"]})).unwrap();
    assert_eq!(replay.options.scalar_range, Some([10.0, 60.0]));
}

#[test]
fn playback_commands_follow_solver_time() {
    let m = Manifest::write("play", &[("s1.vtu", 0.0), ("s2.vtu", 1.0), ("s3.vtu", 3.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("slice", cut()).unwrap();
    let st = s.execute("animation_status", json!({})).unwrap();
    assert_eq!((st["frames"].clone(), st["frame"].clone(), st["time"].clone()), (json!(3), json!(0), json!(0.0)));
    assert_eq!(st["range"], json!([0.0, 4.5]));
    assert_eq!(st["solver_time"], true);

    let seek = s.execute("seek_time", json!({"time": 2.0})).unwrap();
    assert_eq!(
        (seek["frame"].clone(), seek["time"].clone(), seek["loaded"].clone()),
        (json!(1), json!(2.0), json!(true))
    );
    assert_eq!(s.scene.metadata["solver_time"], "1");
    assert_eq!(s.scene.meshes.len(), 2, "playback loads run the pipeline too");
    let stay = s.execute("seek_time", json!({"time": 2.5})).unwrap();
    assert_eq!(stay["loaded"], false);

    let adv = s.execute("advance_animation", json!({"seconds": 1.0})).unwrap();
    assert_eq!((adv["frame"].clone(), adv["time"].clone()), (json!(2), json!(3.5)));
    s.execute("set_animation", json!({"speed": 2.0})).unwrap();
    let wrapped = s.execute("advance_animation", json!({"seconds": 1.0})).unwrap();
    assert_eq!((wrapped["frame"].clone(), wrapped["time"].clone()), (json!(1), json!(1.0)), "5.5 wraps to 1");

    s.execute("set_animation", json!({"loop": false, "speed": 1.0})).unwrap();
    let end = s.execute("advance_animation", json!({"seconds": 10.0})).unwrap();
    assert_eq!((end["frame"].clone(), end["ended"].clone()), (json!(2), json!(true)));
    assert_eq!(s.execute("jump_to_frame", json!({"frame": 0})).unwrap()["frame"], 0);
    assert_eq!(s.execute("jump_to_frame", json!({"frame": -1})).unwrap()["frame"], 2);
    assert_eq!(s.execute("jump_to_frame", json!({"frame": 1, "relative": true})).unwrap()["frame"], 2, "clamped");
    s.execute("set_animation", json!({"loop": true})).unwrap();
    assert_eq!(s.execute("jump_to_frame", json!({"frame": 1, "relative": true})).unwrap()["frame"], 0);

    // Stepping by hand moves the clock to the new snapshot.
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.execute("animation_status", json!({})).unwrap()["time"], 1.0);
    assert_eq!(s.execute("toggle_animation", json!({})).unwrap()["playing"], true);
    let back = s.execute("toggle_animation_backward", json!({})).unwrap();
    assert_eq!(back["playing"], false);
    assert_eq!(s.execute("toggle_animation_backward", json!({})).unwrap()["backward"], true);
    assert_eq!(s.execute("set_animation", json!({"frame_rate": 0})).unwrap_err().code, "invalid_params");

    // Playback loads replay as the snapshots they showed.
    let history = s.execute("history", json!({})).unwrap();
    let mut replay = session();
    replay.execute("replay", json!({"commands": history["commands"]})).unwrap();
    assert_eq!(replay.scene.metadata["solver_time"], "1");
    assert_eq!(replay.scene.meshes.len(), 2);
}

#[test]
fn groups_without_times_play_at_the_frame_rate() {
    let mut s = session();
    for f in ["a.stl", "b.stl", "c.stl"] {
        s.add_path(Path::new(f)).unwrap();
    }
    s.execute("load_file_group", json!({"index": 0})).unwrap();
    s.execute("set_animation", json!({"frame_rate": 10})).unwrap();
    let st = s.execute("animation_status", json!({})).unwrap();
    assert_eq!(st["solver_time"], false);
    let r = s.execute("advance_animation", json!({"seconds": 0.15})).unwrap();
    assert_eq!(r["frame"], 1);
    assert!(s.files[0].ends_with("b.stl"));
    assert_eq!(s.execute("advance_animation", json!({"seconds": 0.2})).unwrap()["frame"], 0, "wraps after c");
    let script = s.run_script("jump_to_frame -1\ntoggle_animation\n").unwrap();
    assert_eq!(script["executed"], 2);
    assert!(s.files[0].ends_with("c.stl"));
    assert!(s.playback.playing);
}

#[test]
fn lic_follows_snapshot_steps() {
    let m = Manifest::write("lic", &[("s1.vtu", 0.0), ("s2.vtu", 1.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    s.execute("calculate", json!({"expression": "vec(-z, y, p)", "result_name": "U"})).unwrap();
    s.execute("slice", cut()).unwrap();
    s.execute("lic", json!({"mesh": "cut", "field": "U", "resolution": 32})).unwrap();
    assert_eq!(s.filters().iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["calculate", "slice", "lic"]);
    let step = s.execute("load_next_file_group", json!({"keep_camera": true})).unwrap();
    assert_eq!(step["filters"], json!({"applied": 3, "skipped": []}));
    let names: Vec<&str> = s.scene.meshes.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["wall", "cut", "cut lic"]);
    assert_eq!((s.scene.textures.len(), s.scene.materials.len()), (1, 1), "the new scene has one LIC texture");
    assert!(!s.scene.instances[1].visible && s.scene.instances[2].visible, "the slice is hidden again");
    assert_eq!(s.scene.instances[2].material, Some(0));
}

#[test]
fn volume_rendering_colours_the_volumes_and_widens_the_union() {
    let m = Manifest::write("volume", &[("s1.vtu", 0.0), ("s4.vtu", 1.0)]);
    let mut s = session();
    s.execute("open", json!({"path": m.0})).unwrap();
    // Surfaces only: the wall's p runs 1..3 on the first snapshot.
    s.execute("set_options", json!({"options": {"scalar_coloring": "p"}})).unwrap();
    assert_eq!(s.execute("coloring_range", json!({"mode": "union"})).unwrap()["range"], json!([1.0, 3.0]));
    s.execute("coloring_range", json!({"mode": "per_snapshot"})).unwrap();
    s.execute("set_options", json!({"options": {"scalar_coloring": null}})).unwrap();

    // V: colouring is forced (no array chosen means the first one), the result says so.
    let on = s.execute("toggle_volume_rendering", json!({})).unwrap();
    assert_eq!(on["volume"], true);
    assert!(on.get("warning").is_none());
    assert!(s.options.volume);
    // The array cycle skips "off" while volume rendering is on.
    for _ in 0..3 {
        s.execute("cycle_coloring", json!({"target": "array"})).unwrap();
        assert!(s.options.scalar_coloring.is_some(), "volume rendering keeps a colouring array");
    }
    // The volume's p (1..4 on s1, 4..7 on s4) joins the union range.
    s.execute("set_options", json!({"options": {"scalar_coloring": "p"}})).unwrap();
    assert_eq!(s.execute("coloring_range", json!({"mode": "union"})).unwrap()["range"], json!([1.0, 4.0]));
    s.execute("load_next_file_group", json!({})).unwrap();
    assert_eq!(s.options.scalar_range, Some([1.0, 7.0]));
    // The framing covers the volume cells.
    assert!((s.view_bounds().max[2] - 1.0).abs() < 1e-9);

    let off = s.execute("toggle_volume_rendering", json!({})).unwrap();
    assert_eq!(off["volume"], false);
    // libf3d option names reach the same fields.
    s.execute("set", json!({"option": "model.volume.enable", "value": "true"})).unwrap();
    s.execute("set", json!({"option": "model.volume.inverse", "value": "1"})).unwrap();
    assert!(s.options.volume && s.options.volume_inverse);
    s.execute("set", json!({"option": "model.scivis.opacity_map", "value": "0,1,1,0"})).unwrap();
    assert_eq!(s.options.volume_opacity_map, vec![0.0, 1.0, 1.0, 0.0]);
    s.execute("set", json!({"option": "volume_opacity_file", "value": "ramp.png"})).unwrap();
    assert_eq!(s.options.volume_opacity_file.as_deref(), Some("ramp.png"));

    // No volume cells: a warning.
    let mut plain = session();
    plain.execute("open", json!({"path": "plain.obj"})).unwrap();
    let w = plain.execute("toggle_volume_rendering", json!({})).unwrap();
    assert!(w["warning"].as_str().unwrap().contains("no volume cells"));
}
