//! Derived outputs that follow time.
//!
//! * The filter pipeline: the CFD commands that derived scene content (`slice`, `clip`, `iso_surface`, `contour`,
//!   `glyphs`, `streamlines`, `field_lines`, `lic`, `calculate`), with their params, in order. Every load that replaces the
//!   scene (a snapshot step, a file group, `open`, `reload`) runs them again on the new scene. A filter that fails there
//!   (a missing field, say) is skipped with a warning; the load still succeeds. `"persist": false` keeps a command out.
//! * The colouring range across time: per snapshot (automatic, the default), fixed (`--coloring-range`), or the union
//!   over the snapshots of the series for the active colouring array. The union grows as snapshots load (as F3D
//!   expands the range while an animation plays), or is computed for every snapshot at once with `scan`.

use crate::{CommandError, Session};
use igv_scene::{ColorComponent, ScalarArray, ScalarLocation, Scene};
use serde::Serialize;
use serde_json::{Value, json};

/// Commands that add or change scene content and so join the pipeline.
/// `pathlines` stays out: it already spans the series, so it does not change with the current snapshot.
pub const PIPELINE_COMMANDS: &[&str] =
    &["slice", "clip", "iso_surface", "contour", "glyphs", "streamlines", "field_lines", "lic", "calculate"];

/// One pipeline step: a CFD command and its params (without `persist`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Filter {
    pub name: String,
    pub params: Value,
}

/// The `persist` param of a pipeline command: true unless given as false.
pub(crate) fn persist_param(name: &str, p: &Value) -> Result<bool, CommandError> {
    if !PIPELINE_COMMANDS.contains(&name) {
        return Ok(false);
    }
    match p.get("persist") {
        None => Ok(true),
        Some(v) => v.as_bool().ok_or_else(|| CommandError::params("persist must be a boolean")),
    }
}

/// The array and component the colouring resolves to: the key of a union range.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RangeKey {
    name: String,
    cells: bool,
    component: Option<u32>,
}

/// The union of the colouring ranges seen so far.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct UnionRange {
    key: Option<RangeKey>,
    range: Option<[f32; 2]>,
    /// Snapshots merged into `range` (a reload of the same snapshot counts again).
    snapshots: usize,
}

fn merge(a: Option<[f32; 2]>, b: Option<[f32; 2]>) -> Option<[f32; 2]> {
    match (a, b) {
        (Some(a), Some(b)) => Some([a[0].min(b[0]), a[1].max(b[1])]),
        (a, b) => a.or(b),
    }
}

/// The colouring key of the options on this scene. `None` without colouring, with direct scalars, or when no array of
/// that name exists.
fn range_key(options: &igv_scene::RenderOptions, scene: &Scene) -> Option<RangeKey> {
    let name = options.scalar_coloring.as_deref()?;
    let component = ColorComponent::from_option(options.scalar_component);
    if component == ColorComponent::Direct {
        return None;
    }
    let all = igv_scene::coloring::collect_arrays_with(scene, volumes_drawn(options, scene));
    let array = igv_scene::coloring::resolve(&all, name, options.coloring_by_cells)?;
    Some(RangeKey { name: array.name.clone(), cells: array.cells, component: component.index() })
}

/// Volume rendering draws the volumes, so their arrays and ranges count (the raster backend only).
fn volumes_drawn(options: &igv_scene::RenderOptions, scene: &Scene) -> bool {
    options.volume && !options.raytracing && scene.has_volumes()
}

/// The range of the keyed array over every mesh and point set, as the renderer computes the automatic range.
fn scene_range(scene: &Scene, key: &RangeKey, volumes: bool) -> Option<[f32; 2]> {
    let want = if key.cells { ScalarLocation::Cell } else { ScalarLocation::Point };
    let find = |arrays: &[ScalarArray]| -> Option<[f32; 2]> {
        let a = arrays
            .iter()
            .find(|a| a.name == key.name && a.location == want)
            .or_else(|| arrays.iter().find(|a| a.name == key.name))?;
        a.range(key.component).map(|(lo, hi)| [lo, hi])
    };
    let meshes = scene.meshes.iter().map(|m| find(&m.scalars));
    let points = scene.points.iter().map(|p| find(&p.scalars));
    let vols = scene.volumes.iter().filter(|_| volumes).map(|v| find(&v.scalars));
    let ivols = scene.image_volumes.iter().filter(|_| volumes).map(|v| find(&v.scalars));
    meshes.chain(points).chain(vols).chain(ivols).fold(None, merge)
}

impl Session {
    /// The pipeline, in order.
    pub fn filters(&self) -> &[Filter] {
        &self.filters
    }

    /// Record a successful pipeline command.
    pub(crate) fn push_filter(&mut self, name: &str, params: &Value) {
        let mut params = params.clone();
        if let Some(map) = params.as_object_mut() {
            map.remove("persist");
        }
        self.filters.push(Filter { name: name.into(), params });
        self.load_epoch += 1;
    }

    /// Run the pipeline on the scene just loaded. Returns a report for the load result, or `None` without filters.
    pub(crate) fn apply_filters(&mut self) -> Option<Value> {
        if self.filters.is_empty() || (self.scene.meshes.is_empty() && !self.scene.has_volumes()) {
            return None;
        }
        let filters = self.filters.clone();
        let mut skipped = Vec::new();
        for (index, f) in filters.iter().enumerate() {
            if let Err(e) = self.cfd_command(&f.name, &f.params) {
                log::warn!("filter {index} ({}) skipped on this snapshot: {}", f.name, e.message);
                skipped.push(json!({"index": index, "name": f.name, "code": e.code, "message": e.message}));
            }
        }
        Some(json!({"applied": filters.len() - skipped.len(), "skipped": skipped}))
    }

    /// Work shared by every load that installs a new scene, after the scene and file list are in place: run the
    /// pipeline, move the clock to the new snapshot and grow a union colouring range.
    pub(crate) fn after_load(&mut self, stats: Option<&mut Value>) {
        self.load_epoch += 1;
        self.time_points();
        let report = self.apply_filters();
        let tl = self.timeline();
        let current = self.groups.current();
        self.playback.sync_to(&tl, current);
        self.refresh_union(true);
        if let (Some(stats), Some(report)) = (stats, report) {
            stats["filters"] = report;
        }
    }

    /// After a scene was installed from a background load.
    pub(crate) fn after_install(&mut self) {
        self.load_epoch += 1;
        self.time_points();
        self.refresh_union(true);
    }

    /// With `point_history`, clouds with a time per point play as recordings do. A file series keeps its own clock.
    pub(crate) fn time_points(&mut self) -> bool {
        self.options.point_history.is_some() && self.timeline().len() < 2 && self.scene.sweep_by_time()
    }

    pub(crate) fn list_filters(&self) -> Value {
        let list: Vec<Value> = self
            .filters
            .iter()
            .enumerate()
            .map(|(i, f)| json!({"index": i, "name": f.name, "params": f.params}))
            .collect();
        json!({"count": list.len(), "filters": list})
    }

    /// `remove_filter` and `clear_filters`. With `rebuild` (the default) the loaded files are read again so the
    /// current snapshot shows the remaining pipeline, as stepping to it would; results of non-persistent commands are
    /// dropped too.
    pub(crate) fn edit_filters(&mut self, name: &str, p: &Value) -> Result<Value, CommandError> {
        let rebuild = match p.get("rebuild") {
            None => true,
            Some(v) => v.as_bool().ok_or_else(|| CommandError::params("rebuild must be a boolean"))?,
        };
        let removed = if name == "clear_filters" {
            std::mem::take(&mut self.filters)
        } else {
            let i = p
                .get("index")
                .and_then(Value::as_u64)
                .ok_or_else(|| CommandError::params("index is required and must be a non-negative integer"))?
                as usize;
            if i >= self.filters.len() {
                return Err(CommandError::new(
                    "not_found",
                    format!("no filter {i} (the pipeline has {} filters)", self.filters.len()),
                ));
            }
            vec![self.filters.remove(i)]
        };
        self.load_epoch += 1;
        let mut out = self.list_filters();
        out["removed"] = serde_json::to_value(&removed).unwrap_or(Value::Null);
        let rebuilt = rebuild && !removed.is_empty() && !self.files.is_empty();
        if rebuilt {
            out["stats"] = self.reload_files()?;
        }
        out["rebuilt"] = json!(rebuilt);
        Ok(out)
    }

    /// The colouring range mode in effect.
    fn range_mode(&self) -> &'static str {
        if self.union_range.is_some() {
            "union"
        } else if self.options.scalar_range.is_some() {
            "fixed"
        } else {
            "per_snapshot"
        }
    }

    fn range_info(&self) -> Value {
        let mode = self.range_mode();
        let range = self.options.scalar_range;
        let text = match range {
            Some(r) => format!("coloring range: {mode} [{}, {}]", r[0], r[1]),
            None => format!("coloring range: {mode}"),
        };
        let mut v = json!({"mode": mode, "range": range, "text": text});
        if let Some(u) = &self.union_range {
            v["snapshots"] = json!(u.snapshots);
            v["array"] = json!(u.key.as_ref().map(|k| k.name.clone()));
        }
        v
    }

    /// Update a union range: start again when the colouring key changed, and with `merge_scene` add the current scene.
    pub(crate) fn refresh_union(&mut self, merge_scene: bool) {
        let Some(mut u) = self.union_range.take() else { return };
        let volumes = volumes_drawn(&self.options, &self.scene);
        if let Some(key) = range_key(&self.options, &self.scene) {
            if u.key.as_ref() != Some(&key) {
                u = UnionRange { range: scene_range(&self.scene, &key, volumes), key: Some(key), snapshots: 1 };
            } else if merge_scene {
                u.range = merge(u.range, scene_range(&self.scene, &key, volumes));
                u.snapshots += 1;
            }
        }
        if let Some(r) = u.range {
            self.options.scalar_range = Some(r);
        }
        self.union_range = Some(u);
    }

    /// Setting the range directly (`--coloring-range`, `set model.scivis.range`) leaves union mode.
    pub(crate) fn range_patched(&mut self, patch: &Value) {
        if patch.get("scalar_range").is_some() {
            self.union_range = None;
        }
    }

    /// The `coloring_range` command.
    pub(crate) fn coloring_range(&mut self, p: &Value) -> Result<Value, CommandError> {
        let Some(mode) = p.get("mode") else { return Ok(self.range_info()) };
        let scan = p.get("scan").and_then(Value::as_bool).unwrap_or(false);
        match mode.as_str() {
            Some("per_snapshot") => {
                self.union_range = None;
                self.options.scalar_range = None;
            }
            Some("fixed") => {
                let range = match p.get("range") {
                    Some(r) => {
                        let r = r
                            .as_array()
                            .filter(|a| a.len() == 2)
                            .and_then(|a| Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32]))
                            .filter(|r| r[0].is_finite() && r[1].is_finite() && r[0] <= r[1])
                            .ok_or_else(|| CommandError::params("range must be [min, max] with min <= max"))?;
                        Some(r)
                    }
                    None => self.options.scalar_range,
                };
                let Some(range) = range else {
                    return Err(CommandError::params("fixed needs a range [min, max] (or a range already in effect)"));
                };
                self.union_range = None;
                self.options.scalar_range = Some(range);
            }
            Some("union") => {
                self.union_range = Some(UnionRange::default());
                self.options.scalar_range = None;
                self.refresh_union(false);
                if scan {
                    let scanned = self.scan_union()?;
                    let mut out = self.range_info();
                    out["scanned"] = json!(scanned);
                    return Ok(out);
                }
            }
            _ => return Err(CommandError::params("mode must be per_snapshot, fixed or union")),
        }
        Ok(self.range_info())
    }

    /// Load every other snapshot of the timeline in a scratch session (with the pipeline) and merge its range.
    fn scan_union(&mut self) -> Result<usize, CommandError> {
        let Some(key) = self.union_range.as_ref().and_then(|u| u.key.clone()) else {
            return Ok(0);
        };
        let tl = self.timeline();
        let current = self.groups.current();
        let mut range = self.union_range.as_ref().and_then(|u| u.range);
        let mut scanned = 0;
        for k in 0..tl.len() {
            let group = tl.group(k);
            if Some(group) == current {
                continue;
            }
            let mut scratch = self.file_load().scratch();
            scratch.load_file_group(Some(group), true)?;
            let volumes = volumes_drawn(&self.options, &scratch.scene);
            range = merge(range, scene_range(&scratch.scene, &key, volumes));
            scanned += 1;
        }
        if let Some(u) = self.union_range.as_mut() {
            u.range = range;
            u.snapshots += scanned;
        }
        if range.is_some() {
            self.options.scalar_range = range;
        }
        Ok(scanned)
    }
}
