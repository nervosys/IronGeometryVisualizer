//! Typed command layer.
//!
//! Every feature of the viewer is a command with a name, a JSON-schema for its parameters, and a JSON result. The
//! CLI, the agent server (MCP / JSON-RPC), key bindings and the window all go through [`Session::execute`], so
//! anything a person can do, an agent can do, and the other way round.

mod burn;
mod cfd;
mod cfd_job;
pub mod filegroups;
mod fileload;
pub mod interact_log;
mod optmap;
pub mod overlay;
mod pathlines;
mod pick;
mod pipeline;
pub mod playback;
mod read_ahead;
pub mod reference;
mod script;
mod series;
pub mod shutter;
pub mod template;
pub mod verbose;

use glam::DVec3;
use igv_scene::{
    Camera, FrameMeta, InteractionStyle, Loader, Projection, RenderBackend, RenderOptions, RenderOutput, Scene,
    ViewKind, step_light_intensity,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub use cfd_job::{CfdJob, PreparedCfd};
pub use filegroups::{FileGroups, GroupOptions, MultiFileMode};
pub use fileload::{FileLoad, PreparedFileLoad};
pub use interact_log::{InteractionEntry, InteractionRecorder, PlayReport};
pub use optmap::option_names;
pub use pick::{PickHit, pick};
pub use pipeline::{Filter, PIPELINE_COMMANDS};
pub use playback::{Playback, Timeline};
pub use script::{SCRIPT_COMMANDS, expand_alias_line, tokenize, valid_alias_name};

/// Creates a backend on first use.
pub type BackendFactory = Box<dyn FnOnce() -> Result<Box<dyn RenderBackend>, igv_scene::RenderError> + Send>;

/// Interactive file-open dialog callback returning chosen file paths (empty when cancelled).
pub type FileDialogFn = Arc<dyn Fn() -> Result<Vec<String>, String> + Send + Sync>;

/// A structured error for agents: a stable `code` plus a human message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, thiserror::Error)]
#[error("{code}: {message}")]
pub struct CommandError {
    pub code: String,
    pub message: String,
}

impl CommandError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self { code: code.into(), message: message.into() }
    }
    fn params(message: impl Into<String>) -> Self {
        Self::new("invalid_params", message)
    }
}

/// Description of a command, for discovery (`describe`, MCP `tools/list`).
#[derive(Debug, Clone, Serialize)]
pub struct CommandSpec {
    pub name: &'static str,
    pub summary: &'static str,
    /// JSON Schema of the parameter object.
    pub params: Value,
}

fn obj(props: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}

/// All commands, in a stable order.
pub fn specs() -> Vec<CommandSpec> {
    let vec3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    let mut all = vec![
        CommandSpec {
            name: "describe",
            summary: "Viewer capabilities: version, formats, backends, commands.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "open",
            summary: "Load a file or the chosen frame of a .series manifest. Append merges ordinary files into the scene or adds all frames of a series to the file groups.",
            params: obj(
                json!({
                    "path": {"type": "string"},
                    "append": {"type": "boolean", "default": false},
                    "frame": {"type": "integer", "minimum": 0, "description": "Zero-based snapshot of a .series manifest. Defaults to its first snapshot."},
                }),
                &["path"],
            ),
        },
        CommandSpec {
            name: "reload",
            summary: "Reload every open file (F3D --watch behaviour).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "open_file_dialog",
            summary: "Open the native OS file dialog and add any chosen files according to the current file-grouping mode (F3D open_file_dialog).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "clear",
            summary: "Remove everything from the scene and all file groups, and empty the filter pipeline.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "load_file_group",
            summary: "Load the file group with this index (0-based) and reset the camera unless keep_camera. Groups are built from the files given with open, the CLI and dropped files (multi-file-mode).",
            params: obj(
                json!({"index": {"type": "integer", "minimum": 0}, "keep_camera": {"type": "boolean", "default": false}}),
                &["index"],
            ),
        },
        CommandSpec {
            name: "load_next_file_group",
            summary: "Load the next file group (wraps around). With keep_camera the camera is kept, otherwise reset.",
            params: obj(json!({"keep_camera": {"type": "boolean", "default": false}}), &[]),
        },
        CommandSpec {
            name: "load_previous_file_group",
            summary: "Load the previous file group (wraps around). With keep_camera the camera is kept, otherwise reset.",
            params: obj(json!({"keep_camera": {"type": "boolean", "default": false}}), &[]),
        },
        CommandSpec {
            name: "remove_current_file_group",
            summary: "Remove the current file group and load the next one, if any.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "add_files",
            summary: "Add files or directories according to the current file-grouping options (--multi-file-mode, --multi-file-regex, --recursive-dir-add) and load the last added group (F3D add_files).",
            params: obj(json!({"paths": {"type": "array", "items": {"type": "string"}, "minItems": 1}}), &["paths"]),
        },
        CommandSpec {
            name: "add_files_or_set_hdri",
            summary: "Route each path to the HDRI (.hdr / .exr) or to file groups (F3D add_files_or_set_hdri).",
            params: obj(json!({"paths": {"type": "array", "items": {"type": "string"}, "minItems": 1}}), &["paths"]),
        },
        CommandSpec {
            name: "add_current_directories",
            summary: "Add every file in the directories of the loaded files to the file groups, then reload the current group and reset the camera.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "stats",
            summary: "Counts, bounds and units of the current scene, plus `metadata` (string map: format, import_cad_loss, cad_support_level, brep_skipped_faces...) and `provenance` (list of import notes); values capped at 2000 chars. `open` returns the same fields.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "list_scene",
            summary: "Instances with their geometry, material, visibility and source id.",
            params: obj(json!({"limit": {"type": "integer", "minimum": 1, "default": 200}}), &[]),
        },
        CommandSpec {
            name: "set_visibility",
            summary: "Show or hide instances by index.",
            params: obj(
                json!({"instances": {"type": "array", "items": {"type": "integer"}}, "visible": {"type": "boolean"}}),
                &["instances", "visible"],
            ),
        },
        CommandSpec {
            name: "get_options",
            summary: "Current render options (F3D-compatible names).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "set_options",
            summary: "Patch render options, e.g. {\"edges\": true, \"up\": \"+z\"}. Unknown keys are rejected.",
            params: obj(json!({"options": {"type": "object"}}), &["options"]),
        },
        CommandSpec {
            name: "toggle",
            summary: "Flip a boolean render option (e.g. edges, grid, axes, raytracing) and return its new value.",
            params: obj(json!({"option": {"type": "string"}}), &["option"]),
        },
        CommandSpec {
            name: "set",
            summary: "Set one option by F3D name (render.grid.enable), reader option (OCCT.linear_deflection), or igv key; value is text or JSON, parsed by the option's type.",
            params: obj(json!({"option": {"type": "string"}, "value": {}}), &["option", "value"]),
        },
        CommandSpec {
            name: "set_reader_option",
            summary: "Set a per-reader option using F3D `Reader.option` syntax (e.g. OCCT.linear_deflection, OCCT.angular_deflection, OCCT.relative_deflection, OCCT.read_wire, STL.weld, IGV.surface_samples).",
            params: obj(json!({"option": {"type": "string"}, "value": {}}), &["option", "value"]),
        },
        CommandSpec {
            name: "reset",
            summary: "Reset one option (F3D name or igv key) to its default.",
            params: obj(json!({"option": {"type": "string"}}), &["option"]),
        },
        CommandSpec {
            name: "print",
            summary: "Value of one option (F3D name or igv key); `text` is a printable line.",
            params: obj(json!({"option": {"type": "string"}}), &["option"]),
        },
        CommandSpec {
            name: "print_config_info",
            summary: "Which configuration files are loaded and which options differ from built-in defaults.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "print_mesh_info",
            summary: "Print detailed mesh, point-cloud, splat and volume geometry information (F3D print_mesh_info).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_anti_aliasing",
            summary: "Cycle anti-aliasing none, fxaa, ssaa.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_blending",
            summary: "Cycle translucency blending mode none, ddp, sort, sort_cpu, stochastic (F3D P key). Returns the new mode.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_point_sprites",
            summary: "Cycle the point sprite type none, sphere, gaussian, circle, stddev, bound, cross (F3D O key). Returns the new type.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_verbose_level",
            summary: "Cycle the log verbosity debug, info, warning, error, quiet (F3D Shift + V). Process-wide. Returns the new level.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_coloring",
            summary: "Cycle the scalar colouring (F3D keys C, S, Y): `field` flips point data / cell data, `array` steps through the arrays of the field in alphabetical order and back to no colouring, `component` steps magnitude, 0..n-1, direct scalars (-2). Returns the new settings and a printable `text`.",
            params: obj(json!({"target": {"type": "string", "enum": ["field", "array", "component"]}}), &["target"]),
        },
        CommandSpec {
            name: "toggle_volume_rendering",
            summary: "Toggle volume rendering (F3D V key, `model.volume.enable`): the volumes are resampled and ray marched, coloured by the colouring array (the first one when colouring is off). Returns the new state and the colouring description.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "print_coloring_info",
            summary: "Describe the scalar colouring in effect (field, array, component) and list the arrays available on points and cells; `text` is F3D's one-line wording.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "alias",
            summary: "Define a command alias (`alias name command`: a script or console line starting with name runs command; later words are appended). With only name, show that alias; with neither, list all.",
            params: obj(
                json!({
                    "name": {"type": "string", "description": "One token: letters, digits, _ - . :"},
                    "command": {"type": "string", "description": "Command line to run, e.g. \"toggle render.grid.enable\""},
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "increase_opacity",
            summary: "Opacity +0.05 (unset counts as 1), clamped to [0, 1].",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "decrease_opacity",
            summary: "Opacity -0.05 (unset counts as 1), clamped to [0, 1].",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "increase_light_intensity",
            summary: "Light intensity one F3D step up (+0.01 below 0.5, +0.02 below 1, +0.05 below 5, +0.10 below 10, else +0.25).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "decrease_light_intensity",
            summary: "Light intensity one F3D step down (same steps as increase), never below 0.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_interactor_style",
            summary: "Cycle the interaction style default, trackball, 2d (F3D K key). Returns the new style.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "center_camera",
            summary: "Centre the camera on the surface point under a screen position (F3D middle click) or on a world point. With depth the camera also moves forward or backward (F3D Shift + middle click). A miss changes nothing.",
            params: obj(
                json!({
                    "u": {"type": "number", "minimum": 0, "maximum": 1},
                    "v": {"type": "number", "minimum": 0, "maximum": 1},
                    "point": vec3,
                    "depth": {"type": "boolean", "default": false}
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "azimuth",
            summary: "Rotate the camera about the up axis through the target (degrees; F3D azimuth_camera). Disabled in the 2d interaction style.",
            params: obj(json!({"angle": {"type": "number"}}), &["angle"]),
        },
        CommandSpec {
            name: "elevation",
            summary: "Tilt the camera about the target (degrees; F3D elevation_camera). +90 looks down from above. Disabled in the 2d interaction style.",
            params: obj(json!({"angle": {"type": "number"}}), &["angle"]),
        },
        CommandSpec {
            name: "roll",
            summary: "Roll the camera about its view axis (degrees; F3D roll_camera). Disabled in the 2d interaction style.",
            params: obj(json!({"angle": {"type": "number"}}), &["angle"]),
        },
        CommandSpec {
            name: "rotate_hdri",
            summary: "Rotate the HDRI environment horizontally about the scene up axis by `angle` degrees (F3D Shift + right drag).",
            params: obj(json!({"angle": {"type": "number"}}), &["angle"]),
        },
        CommandSpec {
            name: "camera_view",
            summary: "Named view relative to the up axis (F3D set_camera and keys 1 front, 3 right, 7 top, 9 isometric): front, back, left, right, top, bottom, isometric, fitted to the scene. Disabled in the 2d interaction style.",
            params: obj(
                json!({"view": {"type": "string", "enum": ["front", "back", "left", "right", "top", "bottom", "isometric"]}}),
                &["view"],
            ),
        },
        CommandSpec {
            name: "run_script",
            summary: "Run F3D command-script text (one command per line, # comments, quoting). Errors carry the line number.",
            params: obj(json!({"text": {"type": "string"}}), &["text"]),
        },
        CommandSpec { name: "get_camera", summary: "Current camera.", params: obj(json!({}), &[]) },
        CommandSpec {
            name: "set_camera",
            summary: "Set any of eye, target, up, fov_y_deg, orthographic.",
            params: obj(
                json!({"eye": vec3, "target": vec3, "up": vec3, "fov_y_deg": {"type": "number"}, "orthographic": {"type": "boolean"}}),
                &[],
            ),
        },
        CommandSpec {
            name: "orbit",
            summary: "Rotate the camera about the target (degrees). trackball rotates freely with no pole limit and turns the up vector; it defaults to true when the interaction style is trackball.",
            params: obj(
                json!({
                    "yaw": {"type": "number", "default": 0},
                    "pitch": {"type": "number", "default": 0},
                    "trackball": {"type": "boolean"}
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "pan",
            summary: "Move the view by fractions of the view height.",
            params: obj(json!({"dx": {"type": "number", "default": 0}, "dy": {"type": "number", "default": 0}}), &[]),
        },
        CommandSpec {
            name: "zoom",
            summary: "Zoom by a factor (>1 zooms in). With anchor, zoom to that screen point (F3D Ctrl + wheel / Ctrl + right drag).",
            params: obj(
                json!({
                    "factor": {"type": "number"},
                    "anchor": {
                        "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
                        "minItems": 2, "maxItems": 2,
                        "description": "[u, v] in normalised screen coordinates, origin top-left"
                    }
                }),
                &["factor"],
            ),
        },
        CommandSpec { name: "fit", summary: "Fit the view to the visible scene.", params: obj(json!({}), &[]) },
        CommandSpec {
            name: "reset_camera",
            summary: "Default view for the model and up axis.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "render",
            summary: "Render a frame. Writes a PNG when path is given; returns frame metadata and image hash.",
            params: obj(
                json!({
                    "path": {"type": "string"},
                    "width": {"type": "integer", "minimum": 1},
                    "height": {"type": "integer", "minimum": 1},
                    "backend": {"type": "string", "description": "wgpu or rtx; default follows the raytracing option"},
                    "no_background": {"type": "boolean", "description": "Transparent background (alpha 0 where nothing is drawn); F3D --no-background"},
                    "minimal": {"type": "boolean", "description": "Minimal screenshot (F3D take_minimal_screenshot): no grid, axes or scalar bar, transparent background"}
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "pick",
            summary: "Cast a ray through a pixel (u, v in [0,1], v down) and report the nearest hit.",
            params: obj(json!({"u": {"type": "number"}, "v": {"type": "number"}}), &["u", "v"]),
        },
        CommandSpec {
            name: "burn",
            summary: "Set gaussian splats on fire where a ray through a pixel (u, v in [0,1], v down) meets them, or at a world position. The fire spreads; behind it splats become outlines and then embers, and after five seconds they come back. The window plays it; elsewhere `age` picks the moment to render. `reach` is how far it spreads (default: half the size of the scan). The last two are drawn; set the option `burns` to [] to end them. Not in the RTX backend.",
            params: obj(
                json!({"u": {"type": "number"}, "v": {"type": "number"}, "at": vec3, "reach": {"type": "number"}, "age": {"type": "number", "minimum": 0}}),
                &[],
            ),
        },
        CommandSpec {
            name: "measure",
            summary: "Distance between two world points, or the bounds of an instance.",
            params: obj(json!({"a": vec3, "b": vec3, "instance": {"type": "integer"}}), &[]),
        },
        CommandSpec {
            name: "list_filters",
            summary: "The filter pipeline: the CFD commands (slice, clip, iso_surface, contour, glyphs, streamlines, calculate) that derived scene content, with their params, in order. Every load that replaces the scene (a snapshot step, a file group, open, reload) runs them again; a filter that fails on the new scene is skipped with a warning in the load result's `filters`. Give a CFD command \"persist\": false to keep it out.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "remove_filter",
            summary: "Remove one filter from the pipeline. With rebuild (the default) the loaded files are read again so the current snapshot shows the remaining pipeline; results of non-persistent commands are dropped too.",
            params: obj(
                json!({"index": {"type": "integer", "minimum": 0}, "rebuild": {"type": "boolean", "default": true}}),
                &["index"],
            ),
        },
        CommandSpec {
            name: "clear_filters",
            summary: "Empty the filter pipeline. With rebuild (the default) the loaded files are read again without the derived content.",
            params: obj(json!({"rebuild": {"type": "boolean", "default": true}}), &[]),
        },
        CommandSpec {
            name: "coloring_range",
            summary: "Colouring range across time steps. per_snapshot: automatic for each snapshot (the default). fixed: range [min, max] for every snapshot (F3D --coloring-range; setting the range option directly also selects it). union: the min and max of the active colouring array over the snapshots of the series, grown as snapshots load (as F3D does while an animation plays); with scan, every snapshot of the series is loaded now (with the filter pipeline) to compute it. Without mode, report the current mode and range.",
            params: obj(
                json!({
                    "mode": {"type": "string", "enum": ["per_snapshot", "fixed", "union"]},
                    "range": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "scan": {"type": "boolean", "default": false},
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "animation_status",
            summary: "Playback state over the file groups: playing, direction, speed, loop, frame_rate, the clock time and the snapshot shown. The snapshots of a .series are keyed to their solver time; other groups are one frame each at frame_rate.",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "set_animation",
            summary: "Set playback state: playing, backward, speed (F3D --animation-speed-factor: solver time per second of wall time; negative plays backward), loop (wrap at the ends; default true, as F3D), frame_rate (F3D --frame-rate: ticks per second, and the frame duration of groups without solver times).",
            params: obj(
                json!({
                    "playing": {"type": "boolean"},
                    "backward": {"type": "boolean"},
                    "speed": {"type": "number"},
                    "loop": {"type": "boolean"},
                    "frame_rate": {"type": "number", "exclusiveMinimum": 0},
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "toggle_animation",
            summary: "Start playing forward, or stop (F3D toggle_animation, Space).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "toggle_animation_backward",
            summary: "Start playing backward, or stop (F3D toggle_animation_backward, Ctrl + Shift + Space).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "cycle_animation",
            summary: "Cycle active document animations 0..N-1, all (-1), none (F3D cycle_animation, W key).",
            params: obj(json!({}), &[]),
        },
        CommandSpec {
            name: "seek_time",
            summary: "Show the snapshot or document animation pose at this time, clamped to the timeline (F3D --animation-time). Keeps the camera.",
            params: obj(json!({"time": {"type": "number"}}), &["time"]),
        },
        CommandSpec {
            name: "jump_to_frame",
            summary: "Show a snapshot or animation frame by index (F3D jump_to_frame): relative steps from the current one (wrapping when looping), otherwise from the start, or from the end when negative (-1 is the last). Keeps the camera.",
            params: obj(
                json!({"frame": {"type": "integer"}, "relative": {"type": "boolean", "default": false}}),
                &["frame"],
            ),
        },
        CommandSpec {
            name: "camera_walk",
            summary: "Add a camera walk as an animation and look through it: waypoints [[x,y,z],...] the eye passes, speed (units/s), looks [{time, target, hold, turn}], hold [before, after] in seconds, fov (degrees), up, steps (0 glides, 1 is a person walking in a scene in metres). Give it inline as walk, or as the path of a JSON file. Play it with set_animation, seek_time or advance_animation.",
            params: obj(json!({"path": {"type": "string"}, "walk": {"type": "object"}}), &[]),
        },
        CommandSpec {
            name: "jump_to_keyframe",
            summary: "Jump to a keyframe timestamp of the active document animation clip(s) (F3D jump_to_keyframe): relative steps from the current keyframe, or absolute (negative counts from the end).",
            params: obj(
                json!({"keyframe": {"type": "integer"}, "relative": {"type": "boolean", "default": false}}),
                &["keyframe"],
            ),
        },
        CommandSpec {
            name: "advance_animation",
            summary: "Advance the playback clock by seconds of wall time, as playing would (speed, direction, loop), and show the snapshot it reaches. Keeps the camera. `ended` is true when a non-looping playback reached its end.",
            params: obj(json!({"seconds": {"type": "number", "minimum": 0}}), &["seconds"]),
        },
        CommandSpec { name: "history", summary: "Commands executed so far (replayable).", params: obj(json!({}), &[]) },
        CommandSpec {
            name: "replay",
            summary: "Execute a list of {name, params} commands in order.",
            params: obj(json!({"commands": {"type": "array", "items": {"type": "object"}}}), &["commands"]),
        },
    ];
    all.extend(cfd::specs());
    all
}

/// Viewer state plus the command interpreter.
pub struct Session {
    pub scene: Scene,
    pub camera: Camera,
    pub options: RenderOptions,
    pub files: Vec<PathBuf>,
    /// File groups (`--multi-file-mode`): the loaded files are the current group.
    pub groups: FileGroups,
    pub group_opts: GroupOptions,
    pub last_frame: Option<RenderOutput>,
    loader: Arc<dyn Loader>,
    ahead: Arc<read_ahead::ReadAhead>,
    /// The file groups are being gone through in order, without playing: read ahead all the same.
    pub stepping: bool,
    backends: BTreeMap<String, Box<dyn RenderBackend>>,
    /// Backends created on first use (GPU and RTX start-up is paid only when a frame is needed).
    factories: BTreeMap<String, BackendFactory>,
    /// Backends that failed to initialise, with the reason, so agents can see why RTX is missing.
    unavailable: BTreeMap<String, String>,
    history: Vec<Value>,
    /// Command aliases (`alias name command`), expanded by `run_script` and the console.
    aliases: BTreeMap<String, String>,
    /// (revision, content hash) of the last hashed scene.
    hash_cache: Option<(u64, u64)>,
    /// (content revision, hash of its geometry), for scenes that only move.
    geometry_hash: Option<(u64, igv_scene::scene::GeometryHash)>,
    /// (scene revision, with volumes, bounds), for cameras that move while the scene stays.
    bounds_cache: Option<(u64, bool, igv_scene::Aabb)>,
    /// CFD commands re-run on every load that replaces the scene.
    filters: Vec<Filter>,
    /// The union colouring range, when that mode is on.
    union_range: Option<pipeline::UnionRange>,
    /// Time playback over the file groups.
    pub playback: Playback,
    /// Config files loaded by the CLI (reported by `print_config_info`).
    config_sources: Vec<String>,
    /// Native file picker installed by the window front-end (or test double) for `open_file_dialog`.
    file_dialog: Option<FileDialogFn>,
    /// See [`Session::load_epoch`].
    load_epoch: u64,
}

impl Session {
    pub fn new(loader: Arc<dyn Loader>) -> Self {
        Self {
            scene: Scene::new("empty"),
            camera: Camera::default(),
            options: RenderOptions::default(),
            files: Vec::new(),
            groups: FileGroups::default(),
            group_opts: GroupOptions::default(),
            last_frame: None,
            loader,
            ahead: Arc::default(),
            stepping: false,
            backends: BTreeMap::new(),
            factories: BTreeMap::new(),
            unavailable: BTreeMap::new(),
            history: Vec::new(),
            aliases: BTreeMap::new(),
            hash_cache: None,
            geometry_hash: None,
            bounds_cache: None,
            filters: Vec::new(),
            union_range: None,
            playback: Playback::default(),
            config_sources: Vec::new(),
            file_dialog: None,
            load_epoch: 0,
        }
    }

    /// Record the configuration sources loaded at start-up so `print_config_info` reports them.
    pub fn set_config_sources(&mut self, sources: Vec<String>) {
        self.config_sources = sources;
    }

    /// Register the file dialog callback used by `open_file_dialog`.
    pub fn set_file_dialog(&mut self, dialog: FileDialogFn) {
        self.file_dialog = Some(dialog);
    }

    /// Command aliases defined so far (`alias` command).
    pub fn aliases(&self) -> &BTreeMap<String, String> {
        &self.aliases
    }

    /// Register a backend under `name` (e.g. `wgpu`, `rtx`).
    pub fn add_backend(&mut self, name: &str, backend: Box<dyn RenderBackend>) {
        self.backends.insert(name.to_string(), backend);
    }

    /// Register a backend that is created on first use. A failing factory marks the backend unavailable.
    pub fn add_backend_factory(&mut self, name: &str, factory: BackendFactory) {
        self.factories.insert(name.to_string(), factory);
    }

    /// Instantiate a lazily registered backend now (no-op if already created or unknown).
    pub fn ensure_backend(&mut self, name: &str) {
        if self.backends.contains_key(name) {
            return;
        }
        if let Some(f) = self.factories.remove(name) {
            match f() {
                Ok(b) => {
                    self.backends.insert(name.to_string(), b);
                }
                Err(e) => {
                    self.unavailable.insert(name.to_string(), e.to_string());
                }
            }
        }
    }

    /// Record that a backend could not be created, and why.
    pub fn mark_unavailable(&mut self, name: &str, reason: impl Into<String>) {
        self.unavailable.insert(name.to_string(), reason.into());
    }

    /// Created and lazily available backends.
    pub fn backend_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.backends.keys().chain(self.factories.keys()).cloned().collect();
        v.sort();
        v.dedup();
        v
    }

    /// Have every created backend write its on-disk caches, as dropping them would.
    pub fn save_caches(&mut self) {
        for b in self.backends.values_mut() {
            b.save_caches();
        }
    }

    /// Mutable access to a created backend (e.g. for the window to share it).
    pub fn backend_mut(&mut self, name: &str) -> Option<&mut Box<dyn RenderBackend>> {
        self.ensure_backend(name);
        self.backends.get_mut(name)
    }

    /// Execute a command by name. All front-ends call this.
    pub fn execute(&mut self, name: &str, params: Value) -> Result<Value, CommandError> {
        let params = if params.is_null() { json!({}) } else { params };
        if !params.is_object() {
            return Err(CommandError::params("params must be a JSON object"));
        }
        let persist = pipeline::persist_param(name, &params)?;
        let result = self.dispatch(name, &params);
        if persist && result.is_ok() {
            self.push_filter(name, &params);
            self.refresh_union(false);
        }
        if result.is_ok() && matches!(name, "cycle_coloring" | "set_options" | "set" | "reset" | "toggle") {
            self.refresh_union(false);
        }
        // Group navigation depends on state a replay does not have, so it is recorded as the `open` commands that
        // rebuild the scene it produced. Playback commands that stayed on the same snapshot loaded nothing.
        let playback_load = matches!(name, "seek_time" | "jump_to_frame" | "advance_animation");
        if playback_load && result.as_ref().is_ok_and(|r| r["loaded"] != true) {
            return result;
        }
        if result.is_ok()
            && (playback_load
                || matches!(
                    name,
                    "load_file_group"
                        | "load_next_file_group"
                        | "load_previous_file_group"
                        | "remove_current_file_group"
                        | "add_current_directories"
                ))
        {
            if self.files.is_empty() {
                self.history.push(json!({"name": "clear", "params": {}}));
            }
            let start = if let Some(frame) = self.groups.current_frame().filter(|_| !self.files.is_empty()) {
                self.history.push(json!({"name": "open", "params": {"path": frame.manifest, "frame": frame.index}}));
                1
            } else {
                0
            };
            for (i, f) in self.files.iter().enumerate().skip(start) {
                self.history.push(json!({"name": "open", "params": {"path": f, "append": i > 0}}));
            }
            return result;
        }
        if result.is_ok()
            && !matches!(
                name,
                "history"
                    | "describe"
                    | "replay"
                    | "run_script"
                    | "print"
                    | "print_config_info"
                    | "print_coloring_info"
                    | "print_mesh_info"
                    | "stats"
                    | "get_options"
                    | "get_camera"
                    | "list_scene"
                    | "probe"
                    | "line_plot"
                    | "boundary_plot"
                    | "report"
                    | "list_filters"
                    | "animation_status"
            )
            && !(name == "coloring_range" && params.get("mode").is_none())
        {
            self.history.push(json!({"name": name, "params": params}));
        }
        result
    }

    fn dispatch(&mut self, name: &str, p: &Value) -> Result<Value, CommandError> {
        match name {
            "describe" => Ok(self.describe()),
            "open" => {
                let path = str_param(p, "path")?;
                let append = p.get("append").and_then(Value::as_bool).unwrap_or(false);
                let frame = p
                    .get("frame")
                    .map(|v| {
                        v.as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| CommandError::params("frame must be a non-negative integer"))
                    })
                    .transpose()?;
                self.open_at(Path::new(path), append, frame)
            }
            "reload" => self.reload_files(),
            "clear" => {
                self.scene = Scene::new("empty");
                self.files.clear();
                self.groups.clear();
                self.filters.clear();
                if self.union_range.is_some() {
                    self.union_range = Some(pipeline::UnionRange::default());
                }
                self.playback.time = None;
                self.load_epoch += 1;
                Ok(json!({"cleared": true}))
            }
            "load_file_group" => {
                let i = p
                    .get("index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| CommandError::params("index is required and must be a non-negative integer"))?;
                if i as usize >= self.groups.len() {
                    return Err(CommandError::new(
                        "not_found",
                        format!("file group {i} does not exist ({} groups)", self.groups.len()),
                    ));
                }
                let keep = p.get("keep_camera").and_then(Value::as_bool).unwrap_or(false);
                self.load_file_group(Some(i as usize), keep)
            }
            "load_next_file_group" | "load_previous_file_group" => {
                let keep = p.get("keep_camera").and_then(Value::as_bool).unwrap_or(false);
                let delta = if name == "load_next_file_group" { 1 } else { -1 };
                let target = self.groups.relative(delta);
                self.load_file_group(target, keep)
            }
            "remove_current_file_group" => {
                self.groups.remove_current();
                let target = self.groups.current();
                self.load_file_group(target, false)
            }
            "open_file_dialog" => {
                let Some(dialog) = self.file_dialog.clone() else {
                    return Err(CommandError::new("unsupported", "open_file_dialog requires an interactive window"));
                };
                let paths = dialog().map_err(|e| CommandError::new("io_error", e))?;
                if paths.is_empty() {
                    return Ok(json!({"cancelled": true, "paths": []}));
                }
                let mut last = None;
                for raw in &paths {
                    last = self.add_path(Path::new(raw))?.or(last);
                }
                let loaded = match last {
                    Some(index) => self.load_file_group(Some(index), false)?,
                    None => json!({"loaded": false, "groups": self.groups.len()}),
                };
                Ok(json!({"cancelled": false, "paths": paths, "loaded": loaded}))
            }
            "add_files" => {
                let paths = string_list_param(p, "paths")?;
                let mut last = None;
                for raw in &paths {
                    last = self.add_path(Path::new(raw))?.or(last);
                }
                match last {
                    Some(index) => self.load_file_group(Some(index), false),
                    None => Ok(json!({"loaded": false, "groups": self.groups.len()})),
                }
            }
            "add_files_or_set_hdri" => {
                let paths = string_list_param(p, "paths")?;
                let mut hdri_set: Option<String> = None;
                let mut scene_paths = Vec::new();
                for raw in paths {
                    let ext = Path::new(&raw)
                        .extension()
                        .map(|e| e.to_string_lossy().to_ascii_lowercase())
                        .unwrap_or_default();
                    if ext == "hdr" || ext == "exr" {
                        hdri_set = Some(raw);
                    } else {
                        scene_paths.push(raw);
                    }
                }
                if let Some(h) = &hdri_set {
                    self.options.hdri_file = Some(h.clone());
                }
                let mut out = if !scene_paths.is_empty() {
                    let mut last = None;
                    for raw in &scene_paths {
                        last = self.add_path(Path::new(raw))?.or(last);
                    }
                    match last {
                        Some(index) => self.load_file_group(Some(index), false)?,
                        None => json!({"loaded": false, "groups": self.groups.len()}),
                    }
                } else {
                    json!({"loaded": false})
                };
                if let Some(h) = hdri_set {
                    out["hdri_file"] = json!(h);
                }
                Ok(out)
            }
            "add_current_directories" => {
                if self.files.is_empty() {
                    return Ok(json!({"added_directories": 0, "groups": self.groups.len()}));
                }
                let mut added = 0usize;
                for dir in filegroups::parent_dirs(&self.files) {
                    if let Ok(Some(_)) = self.groups.add_path(&dir, &self.group_opts) {
                        added += 1;
                    }
                }
                let target = self.groups.current();
                let mut r = self.load_file_group(target, false)?;
                r["added_directories"] = json!(added);
                Ok(r)
            }
            "stats" => Ok(self.scene.stats()),
            "list_scene" => {
                let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(200) as usize;
                let items: Vec<Value> = self
                    .scene
                    .instances
                    .iter()
                    .enumerate()
                    .take(limit)
                    .map(|(i, inst)| {
                        json!({"index": i, "name": inst.name, "geometry": inst.geometry, "material": inst.material,
                               "visible": inst.visible, "source_id": inst.source_id})
                    })
                    .collect();
                Ok(json!({"total": self.scene.instances.len(), "instances": items}))
            }
            "set_visibility" => {
                let visible = p
                    .get("visible")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| CommandError::params("visible is required"))?;
                let list = p
                    .get("instances")
                    .and_then(Value::as_array)
                    .ok_or_else(|| CommandError::params("instances is required"))?;
                for v in list {
                    let i =
                        v.as_u64().ok_or_else(|| CommandError::params("instance indices must be integers"))? as usize;
                    let inst = self
                        .scene
                        .instances
                        .get_mut(i)
                        .ok_or_else(|| CommandError::new("not_found", format!("no instance {i}")))?;
                    inst.visible = visible;
                }
                self.scene.touch();
                Ok(json!({"updated": list.len()}))
            }
            "get_options" => Ok(serde_json::to_value(&self.options).unwrap_or(Value::Null)),
            "set_options" => {
                let patch = p.get("options").ok_or_else(|| CommandError::params("options is required"))?;
                self.patch_options(patch)
            }
            "set" => {
                let name = str_param(p, "option")?;
                let raw = p.get("value").ok_or_else(|| CommandError::params("value is required"))?;
                let cur = self.options_json();
                match optmap::resolve(name, &cur) {
                    Ok((key, conv)) => {
                        let v = match raw {
                            Value::String(t) => optmap::convert(&key, conv, t, &cur[&key])?,
                            other => other.clone(),
                        };
                        self.patch_options(&json!({key.clone(): v}))?;
                        Ok(json!({"option": name, "key": key, "value": self.options_json()[&key]}))
                    }
                    Err(_) if optmap::is_reader_option_name(name) => self.set_reader_option(name, raw),
                    Err(e) => Err(e),
                }
            }
            "set_reader_option" => {
                let name = str_param(p, "option")?;
                let raw = p.get("value").ok_or_else(|| CommandError::params("value is required"))?;
                self.set_reader_option(name, raw)
            }
            "reset" => {
                let name = str_param(p, "option")?;
                let (key, _) = optmap::resolve(name, &self.options_json())?;
                let default = serde_json::to_value(RenderOptions::default()).unwrap_or(Value::Null)[&key].clone();
                self.patch_options(&json!({key.clone(): default}))?;
                Ok(json!({"option": name, "key": key, "value": self.options_json()[&key]}))
            }
            "print" => {
                let name = str_param(p, "option")?;
                let cur = self.options_json();
                let (key, _) = optmap::resolve(name, &cur)?;
                Ok(json!({"option": name, "key": key, "value": cur[&key], "text": format!("{name}: {}", cur[&key])}))
            }
            "print_config_info" => {
                let now = self.options_json();
                let defaults = serde_json::to_value(RenderOptions::default()).unwrap_or(Value::Null);
                let changed: Vec<String> = now
                    .as_object()
                    .map(|m| m.iter().filter(|(k, v)| defaults.get(*k) != Some(*v)).map(|(k, _)| k.clone()).collect())
                    .unwrap_or_default();
                let list = if changed.is_empty() { "none".to_string() } else { changed.join(", ") };
                let (config_file, source, text) = if self.config_sources.is_empty() {
                    (
                        Value::Null,
                        "built-in defaults".to_string(),
                        format!(
                            "config file: none (built-in defaults are in effect); options changed from defaults: {list}"
                        ),
                    )
                } else {
                    let joined = self.config_sources.join(", ");
                    (
                        json!(self.config_sources[0]),
                        joined.clone(),
                        format!("config file: {joined}; options changed from defaults: {list}"),
                    )
                };
                Ok(json!({
                    "config_file": config_file,
                    "config_files": self.config_sources,
                    "source": source,
                    "changed": changed,
                    "text": text,
                }))
            }
            "print_mesh_info" => Ok(self.mesh_info()),
            "cycle_anti_aliasing" => {
                use igv_scene::AntiAliasing as Aa;
                self.options.anti_aliasing = match self.options.anti_aliasing {
                    Aa::None => Aa::Fxaa,
                    Aa::Fxaa => Aa::Ssaa,
                    Aa::Ssaa => Aa::Taa,
                    Aa::Taa => Aa::None,
                };
                Ok(json!({"anti_aliasing": self.options_json()["anti_aliasing"]}))
            }
            "increase_opacity" | "decrease_opacity" => {
                let cur = f64::from(self.options.opacity.unwrap_or(1.0));
                let mut next = cur + if name == "increase_opacity" { 0.05 } else { -0.05 };
                if (0.0..=1.0).contains(&cur) {
                    next = next.clamp(0.0, 1.0);
                }
                self.options.opacity = Some(next as f32);
                Ok(json!({"opacity": self.options.opacity}))
            }
            "cycle_verbose_level" => Ok(json!({"verbose": verbose::cycle()})),
            "cycle_point_sprites" => {
                self.options.point_sprites = self.options.point_sprites.next();
                Ok(json!({"point_sprites": self.options.point_sprites.name()}))
            }
            "cycle_blending" => {
                self.options.blending = self.options.blending.next();
                Ok(json!({"blending": self.options.blending.name()}))
            }
            "cycle_coloring" => {
                let t = str_param(p, "target")?;
                let target = igv_scene::ColoringTarget::parse(t).ok_or_else(|| {
                    CommandError::params(format!("cycle_coloring takes field, array or component, got '{t}'"))
                })?;
                let all = self.coloring_arrays();
                let mut next =
                    igv_scene::coloring::cycle(&all, &igv_scene::ColoringState::from_options(&self.options), target);
                // F3D: the array cycle loops back to no colouring, unless volume rendering forces colouring.
                if self.volume_rendering() && target == igv_scene::ColoringTarget::Array && next.array.is_none() {
                    next = igv_scene::coloring::cycle(&all, &next, target);
                }
                next.apply_to(&mut self.options);
                Ok(self.coloring_info(&all))
            }
            "print_coloring_info" => {
                let all = self.coloring_arrays();
                Ok(self.coloring_info(&all))
            }
            "toggle_volume_rendering" => {
                self.options.volume = !self.options.volume;
                let all = self.coloring_arrays();
                let mut out = self.coloring_info(&all);
                out["volume"] = json!(self.options.volume);
                if self.options.volume && !self.scene.has_volumes() {
                    // F3D logs "Cannot use volume with this data".
                    out["warning"] = json!("the scene has no volume cells; volume rendering draws nothing");
                }
                Ok(out)
            }
            "alias" => {
                let name = p.get("name").and_then(Value::as_str);
                let command = p.get("command").and_then(Value::as_str);
                match (name, command) {
                    (None, None) => Ok(json!({"aliases": self.aliases})),
                    (Some(n), None) => self
                        .aliases
                        .get(n)
                        .map(|c| json!({"name": n, "command": c}))
                        .ok_or_else(|| CommandError::new("not_found", format!("no alias '{n}'"))),
                    (None, Some(_)) => Err(CommandError::params("command needs a name")),
                    (Some(n), Some(c)) => {
                        if !script::valid_alias_name(n) {
                            return Err(CommandError::params(format!(
                                "'{n}' is not a valid alias name (one token of letters, digits, _ - . :, not 'alias')"
                            )));
                        }
                        if c.trim().is_empty() {
                            return Err(CommandError::params("command is empty"));
                        }
                        self.aliases.insert(n.to_string(), c.trim().to_string());
                        Ok(json!({"name": n, "command": c.trim()}))
                    }
                }
            }
            "cycle_interactor_style" => {
                self.options.interaction_style = self.options.interaction_style.next();
                Ok(json!({"interaction_style": self.options.interaction_style}))
            }
            "center_camera" => {
                let depth = p.get("depth").and_then(Value::as_bool).unwrap_or(false);
                let (point, hit) = if let Some(pt) = vec3_param(p, "point")? {
                    (DVec3::from(pt), Value::Null)
                } else {
                    let u = p
                        .get("u")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| CommandError::params("u and v, or point, is required"))?;
                    let v = p
                        .get("v")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| CommandError::params("u and v, or point, is required"))?;
                    if !(u.is_finite() && v.is_finite()) {
                        return Err(CommandError::params("u and v must be numbers"));
                    }
                    let (o, d) = self.camera.ray(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0), self.aspect());
                    match pick(&self.scene, o, d) {
                        Some(h) => (DVec3::from(h.position), serde_json::to_value(&h).unwrap_or(Value::Null)),
                        None => return Ok(json!({"hit": false})),
                    }
                };
                self.camera.center_on(point, depth);
                Ok(json!({"hit": true, "point": point.to_array(), "pick": hit, "camera": self.camera}))
            }
            "azimuth" => {
                self.require_rotation(name)?;
                let a = p.get("angle").and_then(Value::as_f64).filter(|v| v.is_finite());
                let a = a.ok_or_else(|| CommandError::params("angle is required"))?;
                self.camera.orbit(a, 0.0);
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "roll" | "elevation" => {
                self.require_rotation(name)?;
                let a = p.get("angle").and_then(Value::as_f64).filter(|v| v.is_finite());
                let a = a.ok_or_else(|| CommandError::params("angle is required"))?;
                if (self.camera.target() - self.camera.eye()).try_normalize().is_none() {
                    return Err(CommandError::params("eye and target coincide"));
                }
                if name == "roll" {
                    self.camera.roll(a);
                } else {
                    self.camera.elevation(a);
                }
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "increase_light_intensity" | "decrease_light_intensity" => {
                let next = step_light_intensity(f64::from(self.options.light_intensity), name.starts_with("increase"));
                self.options.light_intensity = next as f32;
                Ok(json!({"light_intensity": self.options.light_intensity}))
            }
            "rotate_hdri" => {
                let a = p
                    .get("angle")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| CommandError::params("angle is required"))?;
                let next = (f64::from(self.options.hdri_rotation) + a).rem_euclid(360.0);
                self.options.hdri_rotation = next as f32;
                Ok(json!({"hdri_rotation": self.options.hdri_rotation}))
            }
            "camera_view" => {
                let name = str_param(p, "view")?;
                self.require_rotation("camera_view")?;
                let view =
                    ViewKind::parse(name).ok_or_else(|| CommandError::params(format!("unknown view '{name}'")))?;
                let up = DVec3::from(self.options.up.vector());
                let aspect = self.aspect();
                self.camera.set_view_frac(view, up, &self.view_bounds(), aspect, self.options.fit_fraction());
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "run_script" => self.run_script(str_param(p, "text")?),
            "toggle" => {
                let name = str_param(p, "option")?;
                let current = self.options_json();
                let (key, _) = optmap::resolve(name, &current)?;
                let b = current[&key]
                    .as_bool()
                    .ok_or_else(|| CommandError::params(format!("option '{name}' is not a boolean")))?;
                self.options.apply_json(&json!({key.clone(): !b})).map_err(CommandError::params)?;
                Ok(json!({"option": name, "value": !b}))
            }
            "get_camera" => Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null)),
            "set_camera" => {
                if let Some(v) = vec3_param(p, "eye")? {
                    self.camera.eye = v;
                }
                if let Some(v) = vec3_param(p, "target")? {
                    self.camera.target = v;
                }
                if let Some(v) = vec3_param(p, "up")? {
                    self.camera.up = v;
                }
                let ortho = p.get("orthographic").and_then(Value::as_bool);
                let fov = p.get("fov_y_deg").and_then(Value::as_f64);
                match (ortho, self.camera.projection) {
                    (Some(true), Projection::Perspective { fov_y_deg }) => {
                        let h = 2.0 * self.camera.distance() * (fov_y_deg.to_radians() * 0.5).tan();
                        self.camera.projection = Projection::Orthographic { height: h };
                    }
                    (Some(false), Projection::Orthographic { .. }) => {
                        self.camera.projection = Projection::Perspective { fov_y_deg: fov.unwrap_or(30.0) };
                    }
                    _ => {}
                }
                if let (Some(f), Projection::Perspective { fov_y_deg }) = (fov, &mut self.camera.projection) {
                    if !(1.0..=179.0).contains(&f) {
                        return Err(CommandError::params("fov_y_deg must be in [1, 179]"));
                    }
                    *fov_y_deg = f;
                }
                if (self.camera.eye() - self.camera.target()).length() <= 0.0 {
                    return Err(CommandError::params("eye and target must differ"));
                }
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "orbit" => {
                let trackball = p
                    .get("trackball")
                    .and_then(Value::as_bool)
                    .unwrap_or(self.options.interaction_style == InteractionStyle::Trackball);
                if trackball {
                    self.camera.orbit_trackball(num(p, "yaw", 0.0), num(p, "pitch", 0.0));
                } else {
                    self.camera.orbit(num(p, "yaw", 0.0), num(p, "pitch", 0.0));
                }
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "pan" => {
                self.camera.pan(num(p, "dx", 0.0), num(p, "dy", 0.0));
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "zoom" => {
                let f = p
                    .get("factor")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| CommandError::params("factor is required"))?;
                if !(f.is_finite() && f > 0.0) {
                    return Err(CommandError::params("factor must be positive"));
                }
                match p.get("anchor") {
                    None | Some(Value::Null) => self.camera.zoom(f),
                    Some(a) => {
                        let uv =
                            a.as_array().filter(|a| a.len() == 2).and_then(|a| Some((a[0].as_f64()?, a[1].as_f64()?)));
                        let (u, v) = uv
                            .filter(|(u, v)| u.is_finite() && v.is_finite())
                            .ok_or_else(|| CommandError::params("anchor must be [u, v] numbers"))?;
                        let aspect = self.aspect();
                        self.camera.zoom_at(f, u.clamp(0.0, 1.0), v.clamp(0.0, 1.0), aspect);
                    }
                }
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "fit" => {
                self.camera.fit_aspect_frac(&self.view_bounds(), self.aspect(), self.options.fit_fraction());
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "reset_camera" => {
                self.reset_camera();
                Ok(serde_json::to_value(self.camera).unwrap_or(Value::Null))
            }
            "render" => self.render_cmd(p),
            "pick" => {
                let u = p.get("u").and_then(Value::as_f64).ok_or_else(|| CommandError::params("u is required"))?;
                let v = p.get("v").and_then(Value::as_f64).ok_or_else(|| CommandError::params("v is required"))?;
                let (o, d) = self.camera.ray(u, v, self.aspect());
                Ok(match pick(&self.scene, o, d) {
                    Some(hit) => serde_json::to_value(hit).unwrap_or(Value::Null),
                    None => json!({"hit": false}),
                })
            }
            "burn" => self.burn(p),
            "measure" => {
                if let Some(i) = p.get("instance").and_then(Value::as_u64) {
                    let inst = self
                        .scene
                        .instances
                        .get(i as usize)
                        .ok_or_else(|| CommandError::new("not_found", format!("no instance {i}")))?;
                    let local = match inst.geometry {
                        igv_scene::Geometry::Mesh(m) => self.scene.meshes[m].bounds(),
                        igv_scene::Geometry::Points(m) => self.scene.points[m].bounds(),
                        igv_scene::Geometry::Splats(m) => self.scene.splats[m].bounds(),
                        igv_scene::Geometry::Field(m) => self.scene.fields[m].focus,
                    };
                    let b = local.transformed(&inst.matrix());
                    let size = DVec3::from(b.max) - DVec3::from(b.min);
                    return Ok(json!({"min": b.min, "max": b.max, "size": size.to_array(), "units": self.scene.units}));
                }
                let a = vec3_param(p, "a")?.ok_or_else(|| CommandError::params("give a and b, or instance"))?;
                let b = vec3_param(p, "b")?.ok_or_else(|| CommandError::params("give a and b, or instance"))?;
                Ok(json!({"distance": (DVec3::from(a) - DVec3::from(b)).length(), "units": self.scene.units}))
            }
            "slice" | "clip" | "iso_surface" | "contour" | "glyphs" | "streamlines" | "field_lines" | "pathlines"
            | "probe" | "line_plot" | "boundary_plot" | "calculate" | "report" | "lic" => self.cfd_command(name, p),
            "list_filters" => Ok(self.list_filters()),
            "remove_filter" | "clear_filters" => self.edit_filters(name, p),
            "coloring_range" => self.coloring_range(p),
            "animation_status" => Ok(self.animation_status()),
            "set_animation" => self.set_animation(p),
            "toggle_animation" => Ok(self.toggle_animation(false)),
            "toggle_animation_backward" => Ok(self.toggle_animation(true)),
            "cycle_animation" => Ok(self.cycle_animation()),
            "seek_time" => self.seek_time(p),
            "jump_to_frame" => self.jump_to_frame(p),
            "jump_to_keyframe" => self.jump_to_keyframe(p),
            "camera_walk" => self.camera_walk(p),
            "advance_animation" => self.advance_animation(p),
            "history" => Ok(json!({"commands": self.history})),
            "replay" => {
                let cmds = p
                    .get("commands")
                    .and_then(Value::as_array)
                    .cloned()
                    .ok_or_else(|| CommandError::params("commands is required"))?;
                let mut results = Vec::new();
                for c in cmds {
                    let n = c
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| CommandError::params("each command needs a name"))?
                        .to_string();
                    let params = c.get("params").cloned().unwrap_or(json!({}));
                    results.push(self.execute(&n, params)?);
                }
                Ok(json!({"results": results}))
            }
            other => Err(CommandError::new("unknown_command", format!("unknown command '{other}'"))),
        }
    }

    /// Whether volume rendering is on for this session (the raster backend; F3D gives ray tracing precedence).
    fn volume_rendering(&self) -> bool {
        self.options.volume && !self.options.raytracing && self.scene.has_volumes()
    }

    /// The arrays colouring can use: those of the meshes and point sets, and of the volumes while they are drawn.
    fn coloring_arrays(&self) -> Vec<igv_scene::ColorArray> {
        igv_scene::coloring::collect_arrays_with(&self.scene, self.volume_rendering())
    }

    /// The colouring settings and the available arrays, as `print_coloring_info` and `cycle_coloring` report them.
    fn coloring_info(&self, all: &[igv_scene::ColorArray]) -> Value {
        use igv_scene::coloring::{arrays_at, describe, resolve};
        let mut st = igv_scene::ColoringState::from_options(&self.options);
        if self.volume_rendering() && st.array.is_none() {
            // Volume rendering forces colouring with the first array.
            st.array = Some(String::new());
        }
        let cur = st.array.as_deref().and_then(|n| resolve(all, n, st.by_cells));
        let list = |cells: bool| -> Vec<Value> {
            arrays_at(all, cells).iter().map(|a| json!({"name": a.name, "components": a.components})).collect()
        };
        let mut text = describe(all, &st);
        if self.options.scalar_coloring.is_some()
            && let Some(r) = self.options.scalar_range
        {
            text += &format!(", range [{}, {}]", r[0], r[1]);
        }
        json!({
            "enabled": st.array.is_some(),
            "field": if cur.map_or(st.by_cells, |a| a.cells) { "cells" } else { "points" },
            "array": cur.map(|a| a.name.clone()),
            "components": cur.map(|a| a.components),
            "component": st.component.unwrap_or(-1),
            "direct": st.component == Some(-2),
            "range": self.options.scalar_range,
            "point_arrays": list(false),
            "cell_arrays": list(true),
            "text": text,
        })
    }

    fn mesh_info(&self) -> Value {
        let mut lines = Vec::new();
        let mut meshes = Vec::new();
        let mut total_vertices = 0usize;
        let mut total_triangles = 0usize;
        let mut total_lines = 0usize;
        for (i, m) in self.scene.meshes.iter().enumerate() {
            let verts = m.positions.len();
            let tris = m.indices.len() / 3;
            let segs = m.lines.len() / 2;
            total_vertices += verts;
            total_triangles += tris;
            total_lines += segs;
            let arrays: Vec<Value> = m
                .scalars
                .iter()
                .map(|a| {
                    json!({
                        "name": a.name,
                        "location": match a.location {
                            igv_scene::ScalarLocation::Point => "point",
                            igv_scene::ScalarLocation::Cell => "cell",
                        },
                        "components": a.components,
                    })
                })
                .collect();
            let name = if m.name.is_empty() { format!("mesh[{i}]") } else { m.name.clone() };
            lines.push(format!(
                "mesh {i}: {name} ({verts} points, {tris} triangles, {segs} lines, {} arrays)",
                arrays.len()
            ));
            meshes.push(json!({
                "index": i,
                "name": name,
                "vertices": verts,
                "triangles": tris,
                "lines": segs,
                "has_normals": m.normals.is_some(),
                "has_uvs": m.uvs.is_some(),
                "arrays": arrays,
            }));
        }
        let points: Vec<Value> = self
            .scene
            .points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let name = if p.name.is_empty() { format!("points[{i}]") } else { p.name.clone() };
                lines.push(format!("points {i}: {name} ({} points)", p.positions.len()));
                json!({"index": i, "name": name, "points": p.positions.len()})
            })
            .collect();
        let splats: Vec<Value> = self
            .scene
            .splats
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let name = if s.name.is_empty() { format!("splats[{i}]") } else { s.name.clone() };
                lines.push(format!("splats {i}: {name} ({} splats)", s.len()));
                json!({"index": i, "name": name, "splats": s.len()})
            })
            .collect();
        let volumes: Vec<Value> = self
            .scene
            .volumes
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let name = if v.name.is_empty() { format!("volume[{i}]") } else { v.name.clone() };
                lines.push(format!(
                    "volume {i}: {name} ({} points, {} tets, {} arrays)",
                    v.positions.len(),
                    v.tets.len(),
                    v.scalars.len()
                ));
                json!({
                    "index": i,
                    "name": name,
                    "points": v.positions.len(),
                    "tets": v.tets.len(),
                    "arrays": v.scalars.len(),
                })
            })
            .collect();
        let header = format!(
            "Number of meshes: {}, points: {}, triangles: {}, lines: {}, point sets: {}, splat sets: {}, volumes: {}",
            meshes.len(),
            total_vertices,
            total_triangles,
            total_lines,
            points.len(),
            splats.len(),
            volumes.len()
        );
        let text = if lines.is_empty() { header } else { format!("{header}\n{}", lines.join("\n")) };
        json!({
            "meshes": meshes,
            "points": points,
            "splats": splats,
            "volumes": volumes,
            "totals": {
                "meshes": self.scene.meshes.len(),
                "vertices": total_vertices,
                "triangles": total_triangles,
                "lines": total_lines,
                "instances": self.scene.instances.len(),
            },
            "text": text,
        })
    }

    fn options_json(&self) -> Value {
        serde_json::to_value(&self.options).unwrap_or(Value::Null)
    }

    fn set_reader_option(&mut self, name: &str, raw: &Value) -> Result<Value, CommandError> {
        let Some((reader, opt)) = name.trim().split_once('.') else {
            return Err(CommandError::params(format!(
                "reader option must use Reader.option syntax (e.g. OCCT.linear_deflection), got '{name}'"
            )));
        };
        if reader.is_empty() || opt.is_empty() {
            return Err(CommandError::params(format!("invalid reader option '{name}'")));
        }
        let val_str = match raw {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        };
        let key = format!("{reader}.{opt}");
        self.options.reader_options.insert(key.clone(), val_str.clone());
        Ok(json!({
            "option": key,
            "value": val_str,
            "reader_options": self.options.reader_options,
            "text": format!("{key} = {val_str}"),
        }))
    }

    /// Apply an options patch; a changed up axis or camera_index resets the camera. Returns the new options.
    fn patch_options(&mut self, patch: &Value) -> Result<Value, CommandError> {
        let old_up = self.options.up;
        let old_cam = self.options.camera_index;
        let old_anim = self.options.animation_indices.clone();
        let mut next = self.options.clone();
        next.apply_json(patch).map_err(CommandError::params)?;
        if !(next.light_intensity.is_finite() && next.light_intensity >= 0.0) {
            return Err(CommandError::params("light_intensity must be a number >= 0"));
        }
        if next.base_ior.is_some_and(|v| !(v.is_finite() && (1.0..=2.5).contains(&v))) {
            return Err(CommandError::params("base_ior must be a number in [1, 2.5]"));
        }
        if next.normal_scale.is_some_and(|v| !v.is_finite()) {
            return Err(CommandError::params("normal_scale must be a number"));
        }
        if next.emissive_factor.is_some_and(|c| c.iter().any(|v| !v.is_finite() || *v < 0.0)) {
            return Err(CommandError::params("emissive_factor must be three numbers >= 0"));
        }
        if !next.blur_coc.is_finite() {
            return Err(CommandError::params("blur_coc must be a finite number"));
        }
        if !next.hdri_rotation.is_finite() {
            return Err(CommandError::params("hdri_rotation must be a finite number"));
        }
        self.options = next;
        self.range_patched(patch);
        let timed = self.time_points();
        if (timed || self.options.animation_indices != old_anim) && self.scene.has_animations() {
            let t = self.playback.time.unwrap_or(0.0);
            self.apply_scene_animation(t);
        }
        if self.options.up != old_up || self.options.camera_index != old_cam {
            self.reset_camera();
        }
        Ok(self.options_json())
    }

    /// Run an F3D command script (see the `script` module). The whole script is parsed and every command name
    /// checked before anything runs, so syntax errors and unknown commands fail up front with their line number;
    /// runtime errors stop the script and carry the line number too. `exit` stops the script early.
    pub fn run_script(&mut self, text: &str) -> Result<Value, CommandError> {
        let mut plan = Vec::new();
        // Aliases defined earlier in the script apply to later lines, before anything has run.
        let mut aliases = self.aliases.clone();
        for (i, raw) in text.lines().enumerate() {
            let line = i + 1;
            let syntax = |m: String| CommandError::new("script_syntax", format!("line {line}: {m}"));
            let mut toks = script::tokenize(raw).map_err(syntax)?;
            if toks.is_empty() {
                continue;
            }
            if aliases.contains_key(&toks[0]) {
                // Expand on the text of the line, then tokenize again.
                let expanded = script::expand_alias_line(&aliases, raw)
                    .map_err(|m| CommandError::params(format!("line {line}: {m}")))?;
                toks = script::tokenize(&expanded).map_err(syntax)?;
                if toks.is_empty() {
                    continue;
                }
            }
            let name = toks.remove(0);
            let args = toks;
            if name == "alias" && args.len() >= 2 && script::valid_alias_name(&args[0]) {
                aliases.insert(args[0].clone(), args[1..].join(" "));
            }
            match script::translate(&name, &args) {
                Ok(step) => plan.push((line, step)),
                Err(None) => {
                    return Err(CommandError::new("unknown_command", format!("line {line}: unknown command '{name}'")));
                }
                Err(Some(m)) => return Err(CommandError::params(format!("line {line}: {m}"))),
            }
        }
        let (mut results, mut output, mut exit) = (Vec::new(), Vec::new(), false);
        for (line, step) in plan {
            match step {
                script::Step::Exit => {
                    exit = true;
                    break;
                }
                script::Step::Run(cmds) => {
                    for (n, params) in cmds {
                        let r = self
                            .execute(&n, params)
                            .map_err(|e| CommandError::new(e.code, format!("line {line}: {}", e.message)))?;
                        if let Some(t) = r.get("text").and_then(Value::as_str) {
                            output.push(t.to_string());
                        } else if matches!(n.as_str(), "stats" | "get_options") {
                            output.push(r.to_string());
                        }
                        results.push(json!({"line": line, "command": n, "result": r}));
                    }
                }
            }
        }
        Ok(json!({"executed": results.len(), "results": results, "output": output, "exit": exit}))
    }

    fn describe(&self) -> Value {
        let mut formats = self.loader.formats();
        formats.push(igv_scene::FormatInfo {
            name: "ParaView file series".into(),
            extensions: vec!["series".into()],
            carries: "Ordered snapshots with physical times".into(),
            animation_support: igv_scene::AnimationSupport::Unique,
        });
        json!({
            "name": "IronGeometryVisualizer",
            "version": env!("CARGO_PKG_VERSION"),
            "formats": formats,
            "backends": self.backend_names(),
            "unavailable_backends": self.unavailable,
            "commands": specs(),
        })
    }

    /// Load a file or the first snapshot of a series. Opening a new group resets the camera.
    pub fn open(&mut self, path: &Path, append: bool) -> Result<Value, CommandError> {
        self.open_at(path, append, None)
    }

    fn open_at(&mut self, path: &Path, append: bool, frame: Option<usize>) -> Result<Value, CommandError> {
        if series::is_manifest(path) {
            let mut groups = if append { self.groups.clone() } else { FileGroups::default() };
            let selected =
                groups.add_series(path, frame, |_| true).map_err(|e| group_error(path, e))?.ok_or_else(|| {
                    CommandError::new("not_found", format!("{} has no frame {}", path.display(), frame.unwrap_or(0)))
                })?;
            let previous = std::mem::replace(&mut self.groups, groups);
            let result = self.load_file_group(Some(selected), false);
            if result.is_err() {
                self.groups = previous;
            }
            return result;
        }
        if frame.is_some() {
            return Err(CommandError::params("frame requires a .series manifest"));
        }
        let t = Instant::now();
        // Another file: let go of what was read ahead for a sequence.
        self.ahead.follow(&self.loader, &[], None, &self.options.reader_options);
        if append && !self.filters.is_empty() {
            // The pipeline applies on top of the loaded files: read them all again with the new one, then filter.
            let previous = (self.files.clone(), self.groups.clone());
            self.files.push(path.to_path_buf());
            self.register_open(path, true);
            let result = self.reload_files();
            if result.is_err() {
                (self.files, self.groups) = previous;
            }
            return result.map(|mut stats| {
                stats["load_ms"] = json!(t.elapsed().as_secs_f64() * 1000.0);
                stats
            });
        }
        let loaded = self
            .loader
            .load_with_options(path, self.options.force_reader.as_deref(), &self.options.reader_options)
            .map_err(|e| CommandError::new(e.code(), e.to_string()))?;
        if append {
            self.scene.merge(loaded);
        } else {
            self.scene = loaded;
            self.files.clear();
        }
        self.files.push(path.to_path_buf());
        self.register_open(path, append);
        let anim_warn = igv_scene::mixed_animation_support_warning(&self.files);
        if let Some(ref w) = anim_warn {
            log::warn!("{w}");
            self.scene.provenance.push(format!("warning: {w}"));
        }
        let mut stats = Value::Null;
        if !append {
            self.after_load(Some(&mut stats));
            self.reset_camera();
        } else {
            self.time_points();
        }
        let filters = stats.get("filters").cloned();
        let mut stats = self.scene.stats();
        if let Some(filters) = filters {
            stats["filters"] = filters;
        }
        if let Some(w) = anim_warn {
            stats["animation_warning"] = json!(w);
        }
        stats["load_ms"] = json!(t.elapsed().as_secs_f64() * 1000.0);
        Ok(stats)
    }

    /// Read the loaded files again into a fresh scene and run the pipeline on it. On failure the current scene and
    /// file list stay intact.
    fn reload_files(&mut self) -> Result<Value, CommandError> {
        let files = self.files.clone();
        let mut fresh = Scene::new("empty");
        for (i, f) in files.iter().enumerate() {
            let loaded = self
                .loader
                .load_with_options(f, self.options.force_reader.as_deref(), &self.options.reader_options)
                .map_err(|e| CommandError::new(e.code(), e.to_string()))?;
            if i == 0 {
                fresh = loaded;
            } else {
                fresh.merge(loaded);
            }
        }
        add_frame_metadata(&mut fresh, self.groups.current_frame());
        self.scene = fresh;
        let mut report = Value::Null;
        self.after_load(Some(&mut report));
        let mut stats = self.scene.stats();
        if let Some(filters) = report.get("filters") {
            stats["filters"] = filters.clone();
        }
        Ok(stats)
    }

    /// Keep the file groups in step with `open`: a plain open is a group of its own, an append joins the current one.
    fn register_open(&mut self, path: &Path, append: bool) {
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        if !append {
            self.groups.clear();
        }
        match self.groups.current() {
            Some(c) if append => self.groups.add_to_group(c, &abs),
            _ => {
                let i = self.groups.add_file(&abs, &GroupOptions::default());
                self.groups.set_current(Some(i));
            }
        }
    }

    /// Add a file or directory without loading it. Returns the group to load for the last input, or `None`
    /// for an empty directory.
    pub fn add_path(&mut self, path: &Path) -> Result<Option<usize>, CommandError> {
        self.add_path_filtered(path, |_| true)
    }

    /// Add groups while applying an input filter to each file, including each snapshot named by a series.
    pub fn add_path_filtered(
        &mut self,
        path: &Path,
        include: impl FnMut(&Path) -> bool,
    ) -> Result<Option<usize>, CommandError> {
        self.groups.add_path_filtered(path, &self.group_opts, include).map_err(|e| group_error(path, e))
    }

    /// While playing or stepping through a sequence, have the files after group `cur` read in the background.
    fn read_ahead(&self, cur: usize) {
        let mut upcoming = Vec::new();
        let tl = self.timeline();
        if (self.playback.playing || self.stepping)
            && tl.len() >= 2
            && let Some(first) = tl.position(cur)
        {
            let (backward, looping) = (self.playback.rate() < 0.0, self.playback.looping && !self.stepping);
            let mut at = Some(first);
            while let Some(k) = at {
                upcoming.extend_from_slice(self.groups.paths(tl.group(k)).unwrap_or_default());
                at = tl.step(k, backward, looping).filter(|&next| next != first);
            }
        }
        let options = &self.options;
        self.ahead.follow(&self.loader, &upcoming, options.force_reader.as_deref(), &options.reader_options);
    }

    /// Load the files of one group and merge them into one scene (`None` for no files). The first failure is the
    /// error, naming the file.
    pub(crate) fn load_paths(&self, paths: &[PathBuf]) -> Result<Option<Scene>, CommandError> {
        let mut scene: Option<Scene> = None;
        for f in paths {
            let s = self
                .ahead
                .load(&*self.loader, f, self.options.force_reader.as_deref(), &self.options.reader_options)
                .map_err(|e| CommandError::new(e.code(), format!("{}: {e}", f.display())))?;
            match scene.as_mut() {
                Some(acc) => acc.merge(s),
                None => scene = Some(s),
            }
        }
        Ok(scene)
    }

    /// Load file group `index` (`None`: nothing left, so the scene is emptied), keeping or resetting the camera. A
    /// group that fails to load is an error, or with `--remove-empty-file-groups` is dropped and the next group
    /// is tried.
    pub fn load_file_group(&mut self, index: Option<usize>, keep_camera: bool) -> Result<Value, CommandError> {
        let previous = self.groups.current();
        self.groups.set_current(index);
        loop {
            let Some(cur) = self.groups.current() else {
                self.scene = Scene::new("empty");
                self.files.clear();
                self.playback.time = None;
                self.load_epoch += 1;
                return Ok(json!({"cleared": true, "groups": self.groups.len()}));
            };
            let paths = self.groups.paths(cur).map(<[PathBuf]>::to_vec).unwrap_or_default();
            let t = Instant::now();
            self.read_ahead(cur);
            let (failure, scene) = match self.load_paths(&paths) {
                Ok(scene) => (None, scene),
                Err(e) => (Some(e), None),
            };
            match (failure, scene) {
                (None, Some(mut scene)) => {
                    add_frame_metadata(&mut scene, self.groups.frame(cur));
                    let anim_warn = igv_scene::mixed_animation_support_warning(&paths);
                    if let Some(ref w) = anim_warn {
                        log::warn!("{w}");
                        scene.provenance.push(format!("warning: {w}"));
                    }
                    let cam = self.camera;
                    self.scene = scene;
                    self.files = paths;
                    let mut report = Value::Null;
                    self.after_load(Some(&mut report));
                    if keep_camera {
                        self.camera = cam;
                    } else {
                        self.reset_camera();
                    }
                    let mut stats = self.scene.stats();
                    if let Some(filters) = report.get("filters") {
                        stats["filters"] = filters.clone();
                    }
                    if let Some(w) = anim_warn {
                        stats["animation_warning"] = json!(w);
                    }
                    stats["load_ms"] = json!(t.elapsed().as_secs_f64() * 1000.0);
                    stats["file_group"] = json!({"index": cur, "count": self.groups.len()});
                    if let Some(frame) = self.groups.frame(cur) {
                        stats["file_group"]["series"] =
                            json!({"manifest": frame.manifest, "frame": frame.index, "time": frame.time});
                    }
                    return Ok(stats);
                }
                (failure, _) => {
                    if self.group_opts.remove_empty {
                        log::warn!("file group {} is empty, removing it", cur + 1);
                        self.groups.remove_current();
                        continue;
                    }
                    self.groups.set_current(previous);
                    return Err(failure.unwrap_or_else(|| CommandError::new("not_found", "the file group is empty")));
                }
            }
        }
    }

    /// Content hash of the current scene, cached per revision.
    pub fn scene_hash(&mut self) -> u64 {
        match self.hash_cache {
            Some((rev, h)) if rev == self.scene.revision => h,
            _ => {
                let content = self.scene.content_revision;
                let geometry = match self.geometry_hash {
                    Some((rev, g)) if rev == content => g,
                    _ => self.scene.geometry_hash(),
                };
                self.geometry_hash = Some((content, geometry));
                let h = self.scene.content_hash_from(geometry);
                self.hash_cache = Some((self.scene.revision, h));
                h
            }
        }
    }

    /// The bounds the camera frames: the visible instances, plus the volumes while volume rendering draws them.
    pub fn view_bounds(&self) -> igv_scene::Aabb {
        self.scene.view_bounds(self.options.volume && !self.options.raytracing)
    }

    pub fn reset_camera(&mut self) {
        // A radiance field looks right from where it was photographed, and starts at the view it was saved with.
        let first = (!self.scene.fields.is_empty()).then_some(0);
        if let Some(idx) = self.options.camera_index.or(first)
            && let Some(sc) = self.scene.cameras.get(idx as usize)
        {
            let bounds = self.view_bounds();
            self.camera = sc.to_camera(&bounds);
            return;
        }
        let proj = self.camera.projection;
        let fraction = self.options.fit_fraction();
        self.camera =
            Camera::default_for_aspect_frac(&self.view_bounds(), self.options.up.vector(), self.aspect(), fraction);
        if let Projection::Orthographic { .. } = proj {
            self.camera.projection = Projection::Orthographic { height: 1.0 };
            self.camera.fit_aspect_frac(&self.view_bounds(), self.aspect(), fraction);
        }
    }

    /// F3D disables the rotating camera commands in the 2d interaction style.
    fn require_rotation(&self, command: &str) -> Result<(), CommandError> {
        if self.options.interaction_style == InteractionStyle::TwoD {
            return Err(CommandError::new(
                "invalid_state",
                format!("{command} is disabled in the 2d interaction style (cycle_interactor_style to leave it)"),
            ));
        }
        Ok(())
    }

    /// Viewport aspect ratio (width / height) used to fit the camera.
    fn aspect(&self) -> f64 {
        f64::from(self.options.width.max(1)) / f64::from(self.options.height.max(1))
    }

    /// Choose the backend for this frame: explicit, else `rtx` when ray tracing is on and available, else `wgpu`.
    fn pick_backend(&mut self, requested: Option<&str>) -> Result<String, CommandError> {
        if let Some(r) = requested {
            self.ensure_backend(r);
            if self.backends.contains_key(r) {
                return Ok(r.to_string());
            }
            let why = self.unavailable.get(r).cloned().unwrap_or_else(|| "not built into this binary".into());
            return Err(CommandError::new("backend_unavailable", format!("backend '{r}' is unavailable: {why}")));
        }
        if self.options.raytracing {
            self.ensure_backend("rtx");
            if self.backends.contains_key("rtx") {
                return Ok("rtx".into());
            }
            let why = self.unavailable.get("rtx").cloned().unwrap_or_else(|| "not built into this binary".into());
            return Err(CommandError::new(
                "backend_unavailable",
                format!("raytracing requested but rtx is unavailable: {why}"),
            ));
        }
        let raster: Vec<String> = self.factories.keys().filter(|k| k.as_str() != "rtx").cloned().collect();
        for name in raster {
            self.ensure_backend(&name);
        }
        self.backends.keys().find(|k| k.as_str() != "rtx").or_else(|| self.backends.keys().next()).cloned().ok_or_else(
            || {
                let why: Vec<String> = self.unavailable.iter().map(|(k, v)| format!("{k}: {v}")).collect();
                CommandError::new("backend_unavailable", format!("no render backend is available ({})", why.join("; ")))
            },
        )
    }

    /// `--final-shader` for ray-traced output: the RTX backend has no wgpu, so the finished (display-referred) image is
    /// run through the first other backend that has a final-shader pass. Without one the pass is skipped with a warning.
    fn final_shader_over_rtx(&mut self, out: &mut RenderOutput) -> Result<(), CommandError> {
        let Some(src) = self.options.final_shader.clone().filter(|c| !c.trim().is_empty()) else { return Ok(()) };
        if !src.contains("pixel") {
            // As on the raster path, F3D ignores a source without `pixel`.
            log::warn!("Final shader must define a function named \"pixel\"");
            return Ok(());
        }
        let names: Vec<String> = self.factories.keys().filter(|k| k.as_str() != "rtx").cloned().collect();
        for n in &names {
            self.ensure_backend(n);
        }
        let time = self.options.final_shader_time;
        let mut result = None;
        for (n, b) in self.backends.iter_mut().filter(|(n, _)| n.as_str() != "rtx") {
            if let Some(r) = b.apply_final_shader(&out.image, &src, time) {
                result = Some((n.clone(), r));
                break;
            }
        }
        match result {
            Some((_, Ok(img))) => {
                out.image = img;
                out.meta.approximations.push("final shader applied to the ray-traced image on the GPU".into());
            }
            Some((n, Err(e))) => return Err(CommandError::new(e.code(), format!("final shader ({n}): {e}"))),
            None => {
                let msg = "final shader skipped for ray-traced output: no wgpu device is available";
                log::warn!("{msg}");
                out.meta.approximations.push(msg.into());
            }
        }
        Ok(())
    }

    /// Render with the chosen backend and keep the frame in `last_frame`. The frame carries the overlay text an
    /// offscreen render shows (`--filename` here; the backend adds the scalar bar and `--axes-grid` labels).
    pub fn render_frame(&mut self, backend: Option<&str>) -> Result<&RenderOutput, CommandError> {
        let name = self.pick_backend(backend)?;
        let b = self.backends.get_mut(&name).expect("checked");
        let mut out = b
            .render(&self.scene, &self.camera, &self.options)
            .map_err(|e| CommandError::new(e.code(), e.to_string()))?;
        if name == "rtx" {
            self.final_shader_over_rtx(&mut out)?;
        }
        // `--filename` text, which the window draws itself (after any final shader, like the backend's own text).
        if self.options.filename {
            overlay::stamp_filename(&mut out.image, &overlay::filename_text(&self.files), &self.options);
        }
        self.last_frame = Some(out);
        Ok(self.last_frame.as_ref().expect("just set"))
    }

    fn render_cmd(&mut self, p: &Value) -> Result<Value, CommandError> {
        let saved = (self.options.width, self.options.height);
        let saved_opts = self.options.clone();
        let minimal = p.get("minimal").and_then(Value::as_bool).unwrap_or(false);
        if minimal {
            self.options.grid = false;
            self.options.axes = false;
            self.options.scalar_bar = false;
            self.options.filename = false;
        }
        // The HDRI skybox overrides the transparent background, as in F3D.
        if (minimal || p.get("no_background").and_then(Value::as_bool).unwrap_or(false)) && !self.options.hdri_skybox {
            self.options.background[3] = 0.0;
        }
        if let Some(w) = p.get("width").and_then(Value::as_u64) {
            self.options.width = (w as u32).clamp(1, 16384);
        }
        if let Some(h) = p.get("height").and_then(Value::as_u64) {
            self.options.height = (h as u32).clamp(1, 16384);
        }
        let backend = p.get("backend").and_then(Value::as_str).map(str::to_string);
        let result = self
            .render_frame(backend.as_deref())
            .map(|o| (o.meta.clone(), o.image.hash(), o.image.width, o.image.height));
        self.options = saved_opts;
        self.options.width = saved.0;
        self.options.height = saved.1;
        let (meta, hash, w, h) = result?;
        let mut out = frame_json(&meta, hash, w, h);
        out["scene_hash"] = json!(format!("{:016x}", self.scene_hash()));
        out["camera"] = serde_json::to_value(self.camera).unwrap_or(Value::Null);
        if let Some(path) = p.get("path").and_then(Value::as_str) {
            let img = &self.last_frame.as_ref().expect("rendered").image;
            write_png(Path::new(path), img)?;
            out["path"] = json!(path);
        }
        Ok(out)
    }
}

fn frame_json(meta: &FrameMeta, hash: u64, w: u32, h: u32) -> Value {
    json!({"width": w, "height": h, "image_hash": format!("{hash:016x}"), "meta": meta})
}

/// Encode an image as PNG at `path`.
pub fn write_png(path: &Path, img: &igv_scene::Image) -> Result<(), CommandError> {
    let io = |e: &dyn std::fmt::Display| CommandError::new("io_error", format!("cannot write {}: {e}", path.display()));
    let file = std::fs::File::create(path).map_err(|e| io(&e))?;
    png_fast(std::io::BufWriter::new(file), img).map_err(|e| io(&e))
}

/// PNG with fast compression: screenshots are large and written often; size matters less than latency.
fn png_fast<W: std::io::Write>(w: W, img: &igv_scene::Image) -> image::ImageResult<()> {
    use image::ImageEncoder;
    image::codecs::png::PngEncoder::new_with_quality(
        w,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    )
    .write_image(&img.rgba8, img.width, img.height, image::ExtendedColorType::Rgba8)
}

/// Encode an image as PNG bytes in memory.
pub fn encode_png(img: &igv_scene::Image) -> Result<Vec<u8>, CommandError> {
    let mut buf = Vec::new();
    png_fast(&mut buf, img).map_err(|e| CommandError::new("encode_error", e.to_string()))?;
    Ok(buf)
}

fn str_param<'a>(p: &'a Value, k: &str) -> Result<&'a str, CommandError> {
    p.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| CommandError::params(format!("{k} is required and must be a string")))
}

fn string_list_param(p: &Value, k: &str) -> Result<Vec<String>, CommandError> {
    let arr = p
        .get(k)
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| CommandError::params(format!("{k} is required and must be a non-empty array of strings")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let s = v.as_str().ok_or_else(|| CommandError::params(format!("{k} entries must be strings")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn group_error(path: &Path, error: std::io::Error) -> CommandError {
    let code = match error.kind() {
        std::io::ErrorKind::InvalidData => "parse_error",
        std::io::ErrorKind::NotFound => "not_found",
        _ => "io_error",
    };
    CommandError::new(code, format!("{}: {error}", path.display()))
}

fn add_frame_metadata(scene: &mut Scene, frame: Option<&filegroups::SeriesFrame>) {
    if let Some(frame) = frame {
        scene.metadata.insert("solver_time".into(), frame.time.to_string());
        scene.metadata.insert("series_manifest".into(), frame.manifest.to_string_lossy().into_owned());
        scene.metadata.insert("series_frame".into(), frame.index.to_string());
    }
}

fn num(p: &Value, k: &str, default: f64) -> f64 {
    p.get(k).and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(default)
}

fn vec3_param(p: &Value, k: &str) -> Result<Option<[f64; 3]>, CommandError> {
    let Some(v) = p.get(k) else { return Ok(None) };
    let a =
        v.as_array().filter(|a| a.len() == 3).ok_or_else(|| CommandError::params(format!("{k} must be [x, y, z]")))?;
    let mut out = [0.0; 3];
    for (i, x) in a.iter().enumerate() {
        out[i] = x
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or_else(|| CommandError::params(format!("{k} must be finite numbers")))?;
    }
    Ok(Some(out))
}

#[cfg(test)]
mod timeline_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::{FormatInfo, Image, LoadError, MeshData, RenderError};

    struct CubeLoader;
    impl Loader for CubeLoader {
        fn load(&self, path: &Path) -> Result<Scene, LoadError> {
            if path.to_str() == Some("missing") || path.file_name().is_some_and(|n| n == "bad.stl") {
                return Err(LoadError::NotFound("missing".into()));
            }
            let mut s = Scene::new("tri");
            s.add_mesh(
                MeshData {
                    name: "tri".into(),
                    positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                },
                None,
            );
            Ok(s)
        }
        fn formats(&self) -> Vec<FormatInfo> {
            vec![]
        }
    }

    struct Flat;
    impl RenderBackend for Flat {
        fn name(&self) -> &str {
            "flat"
        }
        fn render(&mut self, _s: &Scene, _c: &Camera, o: &RenderOptions) -> Result<RenderOutput, RenderError> {
            Ok(RenderOutput {
                image: Image::new(o.width, o.height),
                meta: FrameMeta { backend: "flat".into(), samples: 1, ..Default::default() },
            })
        }
    }

    pub(crate) fn session() -> Session {
        let mut s = Session::new(Arc::new(CubeLoader));
        s.add_backend("wgpu", Box::new(Flat));
        s.mark_unavailable("rtx", "no RTX GPU in test");
        s
    }

    #[test]
    fn open_render_pick() {
        let mut s = session();
        let stats = s.execute("open", json!({"path": "x.stl"})).unwrap();
        assert_eq!(stats["triangles"], 1);
        assert!(stats["metadata"].is_object() && stats["provenance"].is_array());
        s.scene.metadata.insert("import_cad_loss".into(), "x".repeat(5000));
        let st = s.execute("stats", json!({})).unwrap();
        assert_eq!(st["metadata"]["import_cad_loss"].as_str().unwrap().len(), 2003);
        let r = s.execute("render", json!({"width": 8, "height": 4})).unwrap();
        assert_eq!(r["width"], 8);
        assert_eq!(s.options.width, 1280, "render size override is temporary");
        s.execute("set_camera", json!({"eye": [0, 0, 5], "target": [0, 0, 0], "up": [0, 1, 0]})).unwrap();
        let hit = s.execute("pick", json!({"u": 0.5, "v": 0.5})).unwrap();
        assert_eq!(hit["hit"], true);
        assert!((hit["distance"].as_f64().unwrap() - 5.0).abs() < 1e-6);
    }

    fn group_session(mode: &str, remove_empty: bool) -> Session {
        let mut s = session();
        s.group_opts = GroupOptions::from_strings(Some(mode), None, false, remove_empty).0;
        s
    }

    fn names(s: &Session) -> Vec<String> {
        s.files.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect()
    }

    pub(crate) struct TestSeries(pub(crate) PathBuf);

    impl TestSeries {
        pub(crate) fn write(test: &str, text: &str) -> Self {
            let path = std::env::temp_dir().join(format!("igv-{test}-{}.vtm.series", std::process::id()));
            std::fs::write(&path, text).unwrap();
            Self(path)
        }
    }

    impl Drop for TestSeries {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn file_series_keep_time_across_navigation_reload_and_replay() {
        let manifest = TestSeries::write(
            "timeline",
            r#"{"file-series-version":"1.0","files":[
                {"name":"init.vtu","time":0.125},
                {"name":"snapshot/step.vtm","time":3},
                {"name":"snapshot/step.vtm","time":9.5}
            ]}"#,
        );
        let mut s = group_session("all", false);
        let first = s.execute("open", json!({"path": manifest.0})).unwrap();
        assert_eq!(first["file_group"]["count"], 3);
        assert_eq!(first["metadata"]["solver_time"], "0.125");
        assert_eq!(names(&s), ["init.vtu"]);

        s.execute("set_camera", json!({"eye": [0, 0, 9], "target": [0, 0, 0], "up": [0, 1, 0]})).unwrap();
        let second = s.execute("load_next_file_group", json!({"keep_camera": true})).unwrap();
        assert_eq!(second["file_group"]["series"]["time"], 3.0);
        assert!(s.files[0].ends_with(Path::new("snapshot").join("step.vtm")));
        assert_eq!(s.camera.eye[2], 9.0);
        let third = s.execute("load_next_file_group", json!({})).unwrap();
        assert_eq!(third["file_group"]["series"]["frame"], 2);
        assert_eq!(third["metadata"]["solver_time"], "9.5");
        assert_eq!(s.execute("reload", json!({})).unwrap()["metadata"]["solver_time"], "9.5");

        let history = s.execute("history", json!({})).unwrap();
        let mut replay = session();
        replay.execute("replay", json!({"commands": history["commands"]})).unwrap();
        assert_eq!(replay.scene.metadata["solver_time"], "9.5");
        assert_eq!(replay.groups.len(), 3);
        let previous = replay.execute("load_previous_file_group", json!({})).unwrap();
        assert_eq!(previous["metadata"]["solver_time"], "3");

        let mut filtered = session();
        let first = filtered.add_path_filtered(&manifest.0, |p| !p.ends_with("init.vtu")).unwrap();
        assert_eq!(filtered.groups.len(), 2);
        let stats = filtered.load_file_group(first, false).unwrap();
        assert_eq!(stats["file_group"]["series"]["frame"], 1);
    }

    #[test]
    fn failed_file_series_steps_leave_the_current_snapshot_loaded() {
        let manifest = TestSeries::write(
            "failure",
            r#"{"file-series-version":"1.0","files":[{"name":"good.vtu","time":0},{"name":"bad.stl","time":1}]}"#,
        );
        let mut s = session();
        s.open(&manifest.0, false).unwrap();
        assert_eq!(s.execute("load_next_file_group", json!({})).unwrap_err().code, "not_found");
        assert_eq!(s.groups.current(), Some(0));
        assert_eq!(s.scene.metadata["solver_time"], "0");
        assert_eq!(s.execute("open", json!({"path": manifest.0, "frame": 4})).unwrap_err().code, "not_found");
        let empty = TestSeries::write("empty", r#"{"file-series-version":"1.0","files":[]}"#);
        assert_eq!(s.open(&empty.0, false).unwrap_err().code, "parse_error");
        assert_eq!(s.groups.len(), 2);
        assert_eq!(names(&s), ["good.vtu"]);
    }

    #[test]
    fn file_groups_step_wrap_and_keep_camera() {
        let mut s = group_session("single", false);
        for f in ["a.stl", "b.stl", "c.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        let r = s.execute("load_file_group", json!({"index": 0})).unwrap();
        assert_eq!(r["file_group"], json!({"index": 0, "count": 3}));
        assert_eq!(names(&s), ["a.stl"]);
        s.execute("load_next_file_group", json!({})).unwrap();
        assert_eq!(names(&s), ["b.stl"]);
        s.execute("load_previous_file_group", json!({})).unwrap();
        s.execute("load_previous_file_group", json!({})).unwrap();
        assert_eq!(names(&s), ["c.stl"], "previous wraps to the last group");
        // Next resets the camera, keep_camera does not.
        s.execute("set_camera", json!({"eye": [0, 0, 9], "target": [0, 0, 0], "up": [0, 1, 0]})).unwrap();
        s.execute("load_next_file_group", json!({"keep_camera": true})).unwrap();
        assert_eq!(s.camera.eye[2], 9.0);
        s.execute("load_next_file_group", json!({})).unwrap();
        assert_ne!(s.camera.eye[2], 9.0);
        let e = s.execute("load_file_group", json!({"index": 7})).unwrap_err();
        assert_eq!(e.code, "not_found");
    }

    #[test]
    fn all_mode_loads_one_group_with_every_file() {
        let mut s = group_session("all", false);
        for f in ["a.stl", "b.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        let r = s.execute("load_next_file_group", json!({})).unwrap();
        assert_eq!(r["triangles"], 2);
        assert_eq!(names(&s), ["a.stl", "b.stl"]);
    }

    #[test]
    fn remove_current_group_and_remove_empty_groups() {
        let mut s = group_session("single", false);
        for f in ["a.stl", "b.stl", "c.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        s.execute("load_file_group", json!({"index": 1})).unwrap();
        s.execute("remove_current_file_group", json!({})).unwrap();
        assert_eq!((s.groups.len(), names(&s)), (2, vec!["c.stl".to_string()]));
        s.execute("remove_current_file_group", json!({})).unwrap();
        s.execute("remove_current_file_group", json!({})).unwrap();
        assert!(s.files.is_empty() && s.groups.is_empty(), "removing the last group empties the scene");

        // A bad group is an error by default, and is skipped and removed with remove_empty.
        let mut s = group_session("single", false);
        for f in ["bad.stl", "ok.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        assert_eq!(s.execute("load_file_group", json!({"index": 0})).unwrap_err().code, "not_found");
        let mut s = group_session("single", true);
        for f in ["bad.stl", "ok.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        s.execute("load_file_group", json!({"index": 0})).unwrap();
        assert_eq!((s.groups.len(), names(&s)), (1, vec!["ok.stl".to_string()]));
        // Only bad groups: everything is removed and the scene is empty rather than an error.
        let mut s = group_session("single", true);
        s.add_path(Path::new("bad.stl")).unwrap();
        let r = s.execute("load_file_group", json!({"index": 0})).unwrap();
        assert_eq!(r["cleared"], true);
    }

    #[test]
    fn add_current_directories_adds_siblings_and_clear_drops_groups() {
        let d = std::env::temp_dir().join(format!("igv-fg-session-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for f in ["a.stl", "b.stl", "c.stl"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        let mut s = group_session("single", false);
        s.execute("open", json!({"path": d.join("b.stl").to_string_lossy()})).unwrap();
        assert_eq!(s.groups.len(), 1);
        let r = s.execute("add_current_directories", json!({})).unwrap();
        assert_eq!(r["added_directories"], 1);
        assert_eq!(s.groups.len(), 3, "the open file is not added twice");
        assert_eq!(names(&s), ["b.stl"]);
        s.execute("load_next_file_group", json!({})).unwrap();
        assert_eq!(names(&s), ["a.stl"], "added files follow the opened one");
        s.execute("clear", json!({})).unwrap();
        assert!(s.groups.is_empty());
        assert_eq!(s.execute("add_current_directories", json!({})).unwrap()["added_directories"], 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn group_commands_are_recorded_as_opens() {
        let mut s = group_session("all", false);
        for f in ["a.stl", "b.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        s.execute("load_file_group", json!({"index": 0})).unwrap();
        let h = s.execute("history", json!({})).unwrap();
        let cmds = h["commands"].as_array().unwrap();
        assert_eq!(cmds.len(), 2);
        assert!(cmds.iter().all(|c| c["name"] == "open"));
        assert_eq!(
            (cmds[0]["params"]["append"].clone(), cmds[1]["params"]["append"].clone()),
            (json!(false), json!(true))
        );
        let mut fresh = session();
        fresh.execute("replay", json!({"commands": cmds})).unwrap();
        assert_eq!(fresh.scene.stats()["triangles"], 2);
    }

    #[test]
    fn file_group_script_commands() {
        let mut s = group_session("single", false);
        for f in ["a.stl", "b.stl"] {
            s.add_path(Path::new(f)).unwrap();
        }
        s.run_script("load_next_file_group\nload_next_file_group true\nload_previous_file_group false\n").unwrap();
        assert_eq!(names(&s), ["a.stl"]);
        s.run_script("remove_current_file_group\n").unwrap();
        assert_eq!((s.groups.len(), names(&s)), (1, vec!["b.stl".to_string()]));
        assert!(s.run_script("load_next_file_group maybe\n").is_err());
        s.run_script("remove_file_groups\n").unwrap();
        assert!(s.groups.is_empty());
    }

    #[test]
    fn errors_are_structured() {
        let mut s = session();
        assert_eq!(s.execute("nope", json!({})).unwrap_err().code, "unknown_command");
        assert_eq!(s.execute("open", json!({"path": "missing"})).unwrap_err().code, "not_found");
        s.options.raytracing = true;
        let e = s.execute("render", json!({})).unwrap_err();
        assert_eq!(e.code, "backend_unavailable");
        assert!(e.message.contains("no RTX GPU"));
        assert_eq!(s.execute("set_options", json!({"options": {"bogus": 1}})).unwrap_err().code, "invalid_params");
    }

    #[test]
    fn failed_reload_keeps_state() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        s.files.push(PathBuf::from("missing"));
        let before = s.scene.revision;
        assert_eq!(s.execute("reload", json!({})).unwrap_err().code, "not_found");
        assert_eq!(s.files.len(), 2);
        assert_eq!(s.scene.revision, before);
    }

    #[test]
    fn toggle_flips_booleans_only() {
        let mut s = session();
        assert_eq!(s.execute("toggle", json!({"option": "edges"})).unwrap()["value"], true);
        assert!(s.options.edges);
        assert_eq!(s.execute("toggle", json!({"option": "width"})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("toggle", json!({"option": "nope"})).unwrap_err().code, "invalid_params");
    }

    /// Stands in for the RTX backend: a constant image.
    struct FakeRtx;
    impl RenderBackend for FakeRtx {
        fn name(&self) -> &str {
            "rtx"
        }
        fn render(&mut self, _s: &Scene, _c: &Camera, o: &RenderOptions) -> Result<RenderOutput, RenderError> {
            let mut image = Image::new(o.width, o.height);
            image.rgba8.iter_mut().for_each(|b| *b = 10);
            Ok(RenderOutput { image, meta: FrameMeta { backend: "rtx".into(), samples: 1, ..Default::default() } })
        }
    }

    /// A raster backend whose final-shader pass inverts the colour channels and records the time it was given.
    struct Inverting(Arc<std::sync::Mutex<Vec<(String, f32)>>>);
    impl RenderBackend for Inverting {
        fn name(&self) -> &str {
            "wgpu"
        }
        fn render(&mut self, s: &Scene, c: &Camera, o: &RenderOptions) -> Result<RenderOutput, RenderError> {
            Flat.render(s, c, o)
        }
        fn apply_final_shader(&mut self, i: &Image, src: &str, t: f32) -> Option<Result<Image, RenderError>> {
            self.0.lock().unwrap().push((src.to_string(), t));
            let mut out = i.clone();
            out.rgba8.iter_mut().for_each(|b| *b = 255 - *b);
            Some(Ok(out))
        }
    }

    #[test]
    fn final_shader_is_applied_to_rtx_output() {
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut s = Session::new(Arc::new(CubeLoader));
        s.add_backend("rtx", Box::new(FakeRtx));
        s.add_backend("wgpu", Box::new(Inverting(calls.clone())));
        s.options.raytracing = true;
        s.options.width = 4;
        s.options.height = 2;

        // No final shader: the RTX image is untouched and the pass is not called.
        let out = s.render_frame(None).unwrap();
        assert_eq!(out.image.rgba8[0], 10);
        assert!(calls.lock().unwrap().is_empty());

        // With one it goes through the raster backend's pass, with the shader text and time.
        s.options.final_shader = Some("vec4 pixel(vec2 uv) { return vec4(1.0); }".into());
        s.options.final_shader_time = 1.5;
        let out = s.render_frame(None).unwrap();
        assert_eq!(out.image.rgba8[0], 245);
        assert!(out.meta.approximations.iter().any(|a| a.contains("final shader")));
        assert_eq!(calls.lock().unwrap().as_slice(), &[(s.options.final_shader.clone().unwrap(), 1.5)]);

        // A source without `pixel` is ignored, as on the raster path.
        s.options.final_shader = Some("float x;".into());
        assert_eq!(s.render_frame(None).unwrap().image.rgba8[0], 10);
        assert_eq!(calls.lock().unwrap().len(), 1);
    }

    #[test]
    fn final_shader_without_a_gpu_backend_is_skipped() {
        let mut s = Session::new(Arc::new(CubeLoader));
        s.add_backend("rtx", Box::new(FakeRtx));
        s.add_backend_factory("wgpu", Box::new(|| Err(RenderError::NoAdapter("none".into()))));
        s.options.raytracing = true;
        s.options.final_shader = Some("vec4 pixel(vec2 uv) { return vec4(1.0); }".into());
        let out = s.render_frame(None).unwrap();
        assert_eq!(out.image.rgba8[0], 10);
        assert!(out.meta.approximations.iter().any(|a| a.contains("skipped")));
    }

    /// `--filename` is burnt into offscreen frames (any backend) at the top centre, and left out of minimal
    /// screenshots.
    #[test]
    fn offscreen_frames_carry_the_file_name() {
        let mut s = session();
        s.options.width = 200;
        s.options.height = 100;
        let ink = |img: &Image| img.rgba8.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
        assert_eq!(ink(&s.render_frame(None).unwrap().image), 0);
        s.options.filename = true;
        let named = s.render_frame(None).unwrap().image.clone();
        assert!(ink(&named) > 100);
        let mut expect = Image::new(200, 100);
        overlay::stamp_filename(&mut expect, "(no file)", &s.options);
        assert_eq!(named.rgba8, expect.rgba8);
        s.files = vec![PathBuf::from("dir/part.stl"), PathBuf::from("other.stl")];
        let two = s.render_frame(None).unwrap().image.clone();
        let mut expect = Image::new(200, 100);
        overlay::stamp_filename(&mut expect, "part.stl (+1 more)", &s.options);
        assert_eq!(two.rgba8, expect.rgba8);
        let full = s.execute("render", json!({})).unwrap();
        let minimal = s.execute("render", json!({"minimal": true})).unwrap();
        assert_ne!(full["image_hash"], minimal["image_hash"]);
        assert_eq!(ink(&s.last_frame.as_ref().unwrap().image), 0);
        assert!(s.options.filename, "the minimal render restores the options");
    }

    #[test]
    fn lazy_backends() {
        let mut s = Session::new(Arc::new(CubeLoader));
        s.add_backend_factory("wgpu", Box::new(|| Ok(Box::new(Flat) as Box<dyn RenderBackend>)));
        s.add_backend_factory("rtx", Box::new(|| Err(igv_scene::RenderError::Unavailable("no RT cores".into()))));
        assert_eq!(s.backend_names(), vec!["rtx".to_string(), "wgpu".to_string()]);
        s.execute("render", json!({"width": 2, "height": 2})).unwrap();
        let e = s.execute("render", json!({"backend": "rtx"})).unwrap_err();
        assert!(e.message.contains("no RT cores"), "{}", e.message);
    }

    #[test]
    fn history_replays() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        s.execute("orbit", json!({"yaw": 30})).unwrap();
        let cam = s.camera;
        let h = s.execute("history", json!({})).unwrap();
        let mut s2 = session();
        s2.execute("replay", h).unwrap();
        assert_eq!(s2.camera, cam);
    }

    #[test]
    fn cycle_point_sprites_walks_all_types() {
        let mut s = session();
        let mut seen = Vec::new();
        for _ in 0..7 {
            seen.push(
                s.execute("cycle_point_sprites", json!({})).unwrap()["point_sprites"].as_str().unwrap().to_string(),
            );
        }
        assert_eq!(seen, ["sphere", "gaussian", "circle", "stddev", "bound", "cross", "none"]);
    }

    /// A session whose scene carries point arrays `p` (1 component) and `v` (3) and cell arrays `c` (1) and `w` (4).
    fn scivis_session() -> Session {
        use igv_scene::{ScalarArray, ScalarLocation};
        let mut s = session();
        let mk = |n: &str, comps: u32, loc, len: usize| ScalarArray {
            name: n.into(),
            location: loc,
            components: comps,
            values: vec![0.5; len * comps as usize],
            units: None,
        };
        let mut m = MeshData {
            name: "tri".into(),
            positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        m.scalars = vec![
            mk("v", 3, ScalarLocation::Point, 3),
            mk("p", 1, ScalarLocation::Point, 3),
            mk("w", 4, ScalarLocation::Cell, 1),
            mk("c", 1, ScalarLocation::Cell, 1),
        ];
        s.scene = Scene::new("sv");
        s.scene.add_mesh(m, None);
        s
    }

    #[test]
    fn cycle_coloring_array_field_and_component() {
        let mut s = scivis_session();
        let r = s.execute("cycle_coloring", json!({"target": "array"})).unwrap();
        assert_eq!(r["array"], "p", "arrays cycle in alphabetical order");
        assert_eq!(r["field"], "points");
        assert_eq!(s.options.scalar_coloring.as_deref(), Some("p"));
        let r = s.execute("cycle_coloring", json!({"target": "array"})).unwrap();
        assert_eq!(r["array"], "v");
        assert_eq!(r["components"], 3);
        // Component: magnitude -> 0 -> 1 -> 2 -> direct -> magnitude.
        let mut seen = Vec::new();
        for _ in 0..5 {
            let r = s.execute("cycle_coloring", json!({"target": "component"})).unwrap();
            seen.push(r["component"].as_i64().unwrap());
        }
        assert_eq!(seen, [0, 1, 2, -2, -1]);
        // Field: point array index 1 (v) -> cell index 1 (w); the component (magnitude) stays valid.
        let r = s.execute("cycle_coloring", json!({"target": "field"})).unwrap();
        assert_eq!(r["field"], "cells");
        assert_eq!(r["array"], "w");
        assert!(s.options.coloring_by_cells);
        // Past the last cell array colouring turns off.
        let r = s.execute("cycle_coloring", json!({"target": "array"})).unwrap();
        assert_eq!(r["enabled"], false);
        assert_eq!(s.options.scalar_coloring, None);
        assert!(s.execute("cycle_coloring", json!({"target": "nope"})).is_err());
    }

    #[test]
    fn print_coloring_info_lists_arrays_and_describes_the_state() {
        let mut s = scivis_session();
        let r = s.execute("print_coloring_info", json!({})).unwrap();
        assert_eq!(r["text"], "Not coloring");
        assert_eq!(r["point_arrays"].as_array().unwrap().len(), 2);
        assert_eq!(r["cell_arrays"][0]["name"], "c");
        s.execute("set_options", json!({"options": {"scalar_coloring": "", "scalar_component": -2}})).unwrap();
        let r = s.execute("print_coloring_info", json!({})).unwrap();
        assert_eq!(r["text"], "Coloring using point array named p, Direct Scalars");
        assert_eq!(r["direct"], true);
        s.execute("set_options", json!({"options": {"coloring_by_cells": true, "scalar_component": null}})).unwrap();
        let r = s.execute("print_coloring_info", json!({})).unwrap();
        assert_eq!(r["text"], "Coloring using cell array named c, Magnitude");
        // Info commands are not recorded in the history.
        assert!(s.history.iter().all(|h| h["name"] != "print_coloring_info"));
    }

    #[test]
    fn coloring_options_by_f3d_name() {
        let mut s = scivis_session();
        s.execute("set", json!({"option": "model.scivis.cells", "value": "true"})).unwrap();
        assert!(s.options.coloring_by_cells);
        s.execute("set", json!({"option": "model.scivis.component", "value": "-2"})).unwrap();
        assert_eq!(s.options.scalar_component, Some(-2));
        s.execute("set", json!({"option": "model.scivis.component", "value": "-1"})).unwrap();
        assert_eq!(s.options.scalar_component, None);
        s.execute("set", json!({"option": "model.scivis.component", "value": "2"})).unwrap();
        assert_eq!(s.options.scalar_component, Some(2));
        // The igv key accepts -2 as well.
        s.execute("set", json!({"option": "scalar_component", "value": "-2"})).unwrap();
        assert_eq!(s.options.scalar_component, Some(-2));
    }

    #[test]
    fn alias_command_defines_shows_and_lists() {
        let mut s = session();
        s.execute("alias", json!({"name": "grid", "command": "toggle render.grid.enable"})).unwrap();
        assert_eq!(s.aliases().get("grid").unwrap(), "toggle render.grid.enable");
        assert_eq!(s.execute("alias", json!({"name": "grid"})).unwrap()["command"], "toggle render.grid.enable");
        assert_eq!(s.execute("alias", json!({})).unwrap()["aliases"]["grid"], "toggle render.grid.enable");
        assert_eq!(s.execute("alias", json!({"name": "nope"})).unwrap_err().code, "not_found");
        assert_eq!(s.execute("alias", json!({"name": "a b", "command": "fit"})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("alias", json!({"name": "alias", "command": "fit"})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("alias", json!({"name": "x", "command": "  "})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("alias", json!({"command": "fit"})).unwrap_err().code, "invalid_params");
    }

    #[test]
    fn scripts_expand_aliases_defined_earlier() {
        let mut s = session();
        assert!(!s.options.edges);
        s.run_script("alias e \"toggle edges\"\nalias ee e\ne\nee\ne\n").unwrap();
        assert!(s.options.edges, "three toggles");
        // Arguments after the alias are appended.
        s.run_script("alias r roll_camera\nr 30\n").unwrap();
        // A self-referencing alias fails up front, before anything runs.
        let before = s.options.edges;
        let e = s.run_script("toggle edges\nalias loop loop\nloop\n").unwrap_err();
        assert!(e.message.contains("line 3") && e.message.contains("too deep"), "{}", e.message);
        assert_eq!(s.options.edges, before);
        // `clear` in a script is the console clear: a no-op, not an empty scene.
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        s.run_script("clear\n").unwrap();
        assert!(!s.scene.instances.is_empty());
        s.run_script("remove_file_groups\n").unwrap();
        assert!(s.scene.instances.is_empty());
    }

    #[test]
    fn script_command_list_is_translatable() {
        for name in crate::SCRIPT_COMMANDS {
            assert!(!matches!(crate::script::translate(name, &[]), Err(None)), "{name} is listed but unknown");
        }
    }

    #[test]
    fn alias_line_expansion() {
        use crate::script::expand_alias_line;
        let a: BTreeMap<String, String> = [("g", "toggle ui.grid"), ("gg", "g"), ("loop", "loop x")]
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .into();
        assert_eq!(expand_alias_line(&a, "fit").unwrap(), "fit");
        assert_eq!(expand_alias_line(&a, "  g ").unwrap(), "toggle ui.grid");
        assert_eq!(expand_alias_line(&a, "gg extra  words").unwrap(), "toggle ui.grid extra  words");
        assert!(expand_alias_line(&a, "loop").is_err());
        // Only the first word is replaced.
        assert_eq!(expand_alias_line(&a, "print g").unwrap(), "print g");
    }

    #[test]
    fn option_names_lists_f3d_and_native() {
        let s = session();
        let names = crate::option_names(&serde_json::to_value(&s.options).unwrap());
        assert!(names.contains(&"render.grid.enable".to_string()) || names.iter().any(|n| n.starts_with("render.")));
        assert!(names.contains(&"edges".to_string()));
        assert!(names.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn tokenizer_quotes_comments_escapes() {
        use crate::script::tokenize;
        let t = |s: &str| tokenize(s).unwrap();
        assert_eq!(t("set a.b +Z"), ["set", "a.b", "+Z"]);
        assert_eq!(t("  set   x   \"a b\"  "), ["set", "x", "a b"]);
        assert_eq!(t("set x 'a \"b\" c'"), ["set", "x", "a \"b\" c"]);
        assert_eq!(t("set x `a b`"), ["set", "x", "a b"]);
        assert_eq!(t("print_scene_info # trailing"), ["print_scene_info"]);
        assert_eq!(t("# only a comment"), Vec::<String>::new());
        assert_eq!(t("set x a\\ b\\#c"), ["set", "x", "a b#c"]);
        assert_eq!(t("set x \"a # b\""), ["set", "x", "a # b"]);
        assert_eq!(t("set x C:\\\\dir\\\\f.png"), ["set", "x", "C:\\dir\\f.png"]);
        assert_eq!(t("set x \"\""), ["set", "x", ""]);
        assert!(tokenize("set x \"abc").is_err());
        assert!(tokenize("set x abc\\").is_err());
    }

    #[test]
    fn script_runs_and_reports_line_numbers() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        let script = "# comment\n\nset render.grid.enable true\ntoggle render.show_edges # c\nroll_camera 15\nset_camera top\n\
                      azimuth_camera 10\nreset render.grid.enable\nprint scene.up_direction\nset render.background.color 1,1,1\nexit\ntoggle ui.axis\n";
        let r = s.run_script(script).unwrap();
        assert_eq!(r["exit"], true);
        assert!(!s.options.grid, "reset restored the default");
        assert!(s.options.edges);
        assert!(!s.options.axes, "commands after exit do not run");
        assert_eq!(r["output"][0], "scene.up_direction: \"+y\"");
        assert!((s.options.background[0] - 1.0).abs() < 1e-6);
        assert_eq!(r["results"][0]["line"], 3);
    }

    #[test]
    fn minimal_screenshot_command_and_new_grid_options() {
        use std::sync::Mutex;
        type Log = Arc<Mutex<Vec<(bool, bool, bool, f32)>>>;
        struct Spy(Log);
        impl RenderBackend for Spy {
            fn name(&self) -> &str {
                "spy"
            }
            fn render(&mut self, _s: &Scene, _c: &Camera, o: &RenderOptions) -> Result<RenderOutput, RenderError> {
                self.0.lock().unwrap().push((o.grid, o.axes, o.axes_grid, o.background[3]));
                Ok(RenderOutput {
                    image: Image::new(o.width, o.height),
                    meta: FrameMeta { backend: "spy".into(), samples: 1, ..Default::default() },
                })
            }
        }
        let log: Log = Arc::new(Mutex::new(Vec::new()));
        let mut s = Session::new(Arc::new(CubeLoader));
        s.add_backend("wgpu", Box::new(Spy(log.clone())));
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        s.run_script(
            "set render.grid.enable true
set ui.axis true
set render.grid.reflection 0.5
set render.axes_grid true
",
        )
        .unwrap();
        assert!((s.options.grid_reflection - 0.5).abs() < 1e-6 && s.options.axes_grid);
        s.run_script(
            "take_screenshot
take_minimal_screenshot
take_minimal_screenshot \"\"
",
        )
        .ok();
        let l = log.lock().unwrap().clone();
        assert_eq!(l[0], (true, true, true, 1.0), "plain screenshot keeps the overlays");
        assert!(!l[1].0 && !l[1].1 && l[1].3 == 0.0, "minimal screenshot: no grid or axes, transparent: {:?}", l[1]);
        assert!(s.options.grid && s.options.axes && s.options.background[3] == 1.0, "options restored afterwards");
        let e = s
            .run_script(
                "take_minimal_screenshot a b
",
            )
            .unwrap_err();
        assert_eq!(e.code, "invalid_params");
    }

    #[test]
    fn script_errors_are_structured_with_line_numbers() {
        let mut s = session();
        let e = s.run_script("toggle ui.axis\n\nfrobnicate 1\n").unwrap_err();
        assert_eq!((e.code.as_str(), e.message.as_str()), ("unknown_command", "line 3: unknown command 'frobnicate'"));
        assert!(!s.options.axes, "nothing runs when a later line is unknown");
        let e = s.run_script("print a.b\nset x \"oops\n").unwrap_err();
        assert_eq!(e.code, "script_syntax");
        assert!(e.message.starts_with("line 2:"), "{}", e.message);
        let e = s.run_script("roll_camera\n").unwrap_err();
        assert!(e.message.starts_with("line 1:"), "{}", e.message);
        let e = s.run_script("# x\nprint no.such.option\n").unwrap_err();
        assert_eq!((e.code.as_str(), e.message.starts_with("line 2:")), ("invalid_params", true));
        let e = s.run_script("open missing_file_is_not_a_command_here\n").unwrap_err();
        assert_eq!(e.code, "unknown_command");
    }

    #[test]
    fn reset_and_print_options() {
        let mut s = session();
        s.execute("set", json!({"option": "render.line_width", "value": "3.5"})).unwrap();
        assert_eq!(s.options.line_width, 3.5);
        let p = s.execute("print", json!({"option": "render.line_width"})).unwrap();
        assert_eq!(p["value"], 3.5);
        assert_eq!(p["key"], "line_width");
        let r = s.execute("reset", json!({"option": "render.line_width"})).unwrap();
        assert_eq!(r["value"], 1.0);
        // native key, optional option, enum-ish
        s.execute("set", json!({"option": "opacity", "value": "0.5"})).unwrap();
        assert_eq!(s.options.opacity, Some(0.5));
        s.execute("reset", json!({"option": "opacity"})).unwrap();
        assert_eq!(s.options.opacity, None);
        s.execute("set", json!({"option": "scene.up_direction", "value": "+Z"})).unwrap();
        assert_eq!(s.options.up, igv_scene::UpAxis::PosZ);
        s.execute("reset", json!({"option": "up"})).unwrap();
        assert_eq!(s.options.up, igv_scene::UpAxis::PosY);
        s.execute("set", json!({"option": "render.effect.tone_mapping", "value": "false"})).unwrap();
        assert_eq!(s.options.tone_mapping, igv_scene::ToneMapping::None);
        assert_eq!(s.execute("reset", json!({"option": "bogus"})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("print", json!({"option": "bogus"})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("set", json!({"option": "grid", "value": "maybe"})).unwrap_err().code, "invalid_params");
        let c = s.execute("print_config_info", json!({})).unwrap();
        assert!(c["config_file"].is_null());
        assert!(c["changed"].as_array().unwrap().iter().any(|k| k == "tone_mapping"));
    }

    #[test]
    fn camera_helpers() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        s.execute("camera_view", json!({"view": "top"})).unwrap();
        assert!(s.camera.eye()[1] > 0.0 && s.camera.eye()[0].abs() < 1e-6);
        s.execute("camera_view", json!({"view": "front"})).unwrap();
        assert!(s.camera.eye()[2] > 0.0);
        assert_eq!(s.execute("camera_view", json!({"view": "up"})).unwrap_err().code, "invalid_params");
        let up0 = s.camera.up();
        s.execute("roll", json!({"angle": 90})).unwrap();
        assert!(s.camera.up().dot(up0).abs() < 1e-9);
        s.execute("cycle_anti_aliasing", json!({})).unwrap();
        assert_eq!(s.options.anti_aliasing, igv_scene::AntiAliasing::Ssaa);
        s.execute("cycle_anti_aliasing", json!({})).unwrap();
        assert_eq!(s.options.anti_aliasing, igv_scene::AntiAliasing::Taa);
        s.execute("cycle_anti_aliasing", json!({})).unwrap();
        assert_eq!(s.options.anti_aliasing, igv_scene::AntiAliasing::None);
        s.execute("decrease_opacity", json!({})).unwrap();
        assert!((s.options.opacity.unwrap() - 0.95).abs() < 1e-6);
    }

    #[test]
    fn named_views_and_elevation_follow_f3d() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        let dir = |s: &Session| (s.camera.eye() - s.camera.target()).normalize();
        // +Y up (default): front looks from +Z, right from +X, top from +Y with -Z up, isometric from (-1, 1, 1).
        for (view, eye, up) in [
            ("front", DVec3::Z, DVec3::Y),
            ("right", DVec3::X, DVec3::Y),
            ("top", DVec3::Y, -DVec3::Z),
            ("isometric", DVec3::new(-1.0, 1.0, 1.0).normalize(), DVec3::Y),
        ] {
            s.execute("camera_view", json!({"view": view})).unwrap();
            assert!((dir(&s) - eye).length() < 1e-9, "{view}: {:?}", dir(&s));
            assert!((s.camera.up() - up).length() < 1e-9, "{view}: {:?}", s.camera.up());
        }
        // +Z up: front looks from -Y.
        s.execute("set_options", json!({"options": {"up": "+z"}})).unwrap();
        s.execute("camera_view", json!({"view": "front"})).unwrap();
        assert!((dir(&s) + DVec3::Y).length() < 1e-9);
        s.execute("camera_view", json!({"view": "top"})).unwrap();
        assert!((dir(&s) - DVec3::Z).length() < 1e-9 && (s.camera.up() - DVec3::Y).length() < 1e-9);
        // Keys 2 / 8: elevation -90 / +90 from the front view.
        s.execute("camera_view", json!({"view": "front"})).unwrap();
        s.execute("elevation", json!({"angle": 90})).unwrap();
        assert!((dir(&s) - DVec3::Z).length() < 1e-9, "elevation +90 looks down from above");
        s.execute("elevation", json!({"angle": -180})).unwrap();
        assert!((dir(&s) + DVec3::Z).length() < 1e-9);
        // The F3D console names go through the script translator.
        s.run_script("set_camera right\nelevation_camera 90\nroll_camera -90\n").unwrap();
        assert!((dir(&s) - DVec3::Z).length() < 1e-9);
        assert_eq!(s.execute("elevation", json!({})).unwrap_err().code, "invalid_params");
    }

    #[test]
    fn material_override_options_via_set() {
        let mut s = session();
        s.run_script(
            "set model.material.texture.base_color a.png\nset model.emissive.factor 1,0,0.5\nset model.normal.scale 0.25\n\
             set model.material.base_ior 2\nset model.checkerboard true\nset render.backface_type hidden\n\
             set model.matcap.texture m.png\n",
        )
        .unwrap();
        let o = &s.options;
        assert_eq!(o.texture_base_color.as_deref(), Some("a.png"));
        assert_eq!(o.texture_matcap.as_deref(), Some("m.png"));
        assert_eq!(o.emissive_factor, Some([1.0, 0.0, 0.5]));
        assert_eq!(o.normal_scale, Some(0.25));
        assert_eq!(o.base_ior, Some(2.0));
        assert!(o.checkerboard);
        assert_eq!(o.backface_type, Some(igv_scene::BackfaceType::Hidden));
        let e = s.execute("set_options", json!({"options": {"base_ior": 3.0}})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert_eq!(s.options.base_ior, Some(2.0), "a rejected patch changes nothing");
        assert!(s.run_script("set render.backface_type sideways\n").is_err());
    }

    #[test]
    fn light_intensity_commands() {
        let mut s = session();
        assert_eq!(s.options.light_intensity, 1.0);
        s.execute("increase_light_intensity", json!({})).unwrap();
        assert!((s.options.light_intensity - 1.05).abs() < 1e-6);
        s.execute("decrease_light_intensity", json!({})).unwrap();
        s.execute("decrease_light_intensity", json!({})).unwrap();
        assert!((s.options.light_intensity - 0.98).abs() < 1e-6, "{}", s.options.light_intensity);
        s.run_script("set render.light.intensity 0.01\ndecrease_light_intensity\ndecrease_light_intensity\n").unwrap();
        assert_eq!(s.options.light_intensity, 0.0, "clamped at zero");
        s.execute("set_options", json!({"options": {"light_intensity": 2.5}})).unwrap();
        assert_eq!(s.options.light_intensity, 2.5);
        let e = s.execute("set_options", json!({"options": {"light_intensity": -1.0}})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert_eq!(s.options.light_intensity, 2.5, "a rejected patch changes nothing");
    }

    #[test]
    fn zoom_anchor_schema_and_effect() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        let spec = specs().into_iter().find(|c| c.name == "zoom").unwrap();
        assert!(spec.params["properties"]["anchor"].is_object());
        let before = s.camera;
        s.execute("zoom", json!({"factor": 2.0, "anchor": [0.5, 0.5]})).unwrap();
        // Centre anchor: the eye moves towards the target, the target moves with it (F3D dolly to position).
        let fwd = (before.target() - before.eye()).normalize();
        assert!((s.camera.eye() - before.eye()).dot(fwd) > 0.0);
        assert!((s.camera.distance() - before.distance()).abs() < 1e-9);
        for bad in [json!([0.5]), json!("x"), json!([null, 1])] {
            assert_eq!(s.execute("zoom", json!({"factor": 2.0, "anchor": bad})).unwrap_err().code, "invalid_params");
        }
        let c = s.camera;
        s.execute("zoom", json!({"factor": 2.0})).unwrap();
        assert!(s.camera.distance() < c.distance(), "no anchor: plain zoom about the target");
    }

    #[test]
    fn center_camera_moves_focal_point_to_surface() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        let spec = specs().into_iter().find(|c| c.name == "center_camera").unwrap();
        assert!(spec.params["properties"]["depth"].is_object());
        let fwd = (s.camera.target() - s.camera.eye()).normalize();
        let before = s.camera;
        // Centre pixel: the hit is already in the middle, so the view-plane shift is ~0.
        let r = s.execute("center_camera", json!({"u": 0.5, "v": 0.5})).unwrap();
        assert_eq!(r["hit"], true);
        let hit = DVec3::from(
            r["pick"]["position"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>()[..]
                .try_into()
                .map(|a: [f64; 3]| a)
                .unwrap(),
        );
        assert!((s.camera.target() - before.target()).dot(fwd).abs() < 1e-9, "no depth change without depth");
        // The picked point is on the view axis afterwards.
        let (o, d) = s.camera.ray(0.5, 0.5, 1280.0 / 720.0);
        assert!(((hit - o) - d * (hit - o).dot(d)).length() < 1e-6);
        // Off-centre pixel with depth: the focal point becomes the hit.
        let r = s.execute("center_camera", json!({"u": 0.55, "v": 0.45, "depth": true})).unwrap();
        if r["hit"] == true {
            let p = r["point"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>();
            assert!((s.camera.target() - DVec3::new(p[0], p[1], p[2])).length() < 1e-9);
        }
        // A miss and bad params.
        let c = s.camera;
        let r = s.execute("center_camera", json!({"u": 0.0, "v": 0.0})).unwrap();
        assert_eq!(r["hit"], false);
        assert_eq!(s.camera, c, "a miss changes nothing");
        assert_eq!(s.execute("center_camera", json!({"u": 0.5})).unwrap_err().code, "invalid_params");
        let r = s.execute("center_camera", json!({"point": [1.0, 2.0, 3.0], "depth": true})).unwrap();
        assert_eq!(s.camera.target, [1.0, 2.0, 3.0]);
        assert_eq!(r["point"], json!([1.0, 2.0, 3.0]));
    }

    #[test]
    fn interaction_styles_and_zoom_factor() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        assert_eq!(s.options.interaction_style, InteractionStyle::Default);
        // The option is reachable by key, F3D-style names and set_options.
        s.execute("set", json!({"option": "interaction_style", "value": "TrackBall"})).unwrap();
        assert_eq!(s.options.interaction_style, InteractionStyle::Trackball);
        s.execute("set", json!({"option": "interactor.invert_zoom", "value": "true"})).unwrap();
        assert!(s.options.invert_zoom);
        s.execute("set", json!({"option": "scene.camera.index", "value": "2"})).unwrap();
        assert_eq!(s.options.camera_index, Some(2));
        // Trackball orbit goes over the pole, the default style stops short of it.
        s.execute("reset_camera", json!({})).unwrap();
        s.execute("orbit", json!({"pitch": 180})).unwrap();
        assert!(s.camera.up().y < -0.9, "trackball: upside down");
        s.execute("reset_camera", json!({})).unwrap();
        s.execute("orbit", json!({"pitch": 180, "trackball": false})).unwrap();
        assert!(s.camera.up().y > 0.9, "explicit trackball false keeps up fixed");
        // Cycling: trackball -> 2d -> default.
        let r = s.execute("cycle_interactor_style", json!({})).unwrap();
        assert_eq!(r["interaction_style"], "2d");
        // 2D disables rotation commands, not panning or zoom.
        for (name, params) in [
            ("roll", json!({"angle": 5})),
            ("elevation", json!({"angle": 5})),
            ("azimuth", json!({"angle": 5})),
            ("camera_view", json!({"view": "top"})),
        ] {
            assert_eq!(s.execute(name, params).unwrap_err().code, "invalid_state", "{name}");
        }
        s.execute("pan", json!({"dx": 0.1})).unwrap();
        s.execute("zoom", json!({"factor": 1.5})).unwrap();
        s.run_script("azimuth_camera 10").unwrap_err();
        let r = s.execute("cycle_interactor_style", json!({})).unwrap();
        assert_eq!(r["interaction_style"], "default");
        s.run_script("azimuth_camera 10\ncycle_interactor_style\n").unwrap();
        assert_eq!(s.options.interaction_style, InteractionStyle::Trackball);
        let e = s.execute("set_options", json!({"options": {"interaction_style": "bogus"}})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
    }

    #[test]
    fn camera_zoom_factor_sets_fit_fraction() {
        let mut s = session();
        s.execute("open", json!({"path": "x.stl"})).unwrap();
        let d0 = s.camera.distance();
        s.execute("set", json!({"option": "camera_zoom_factor", "value": "0.45"})).unwrap();
        s.execute("reset_camera", json!({})).unwrap();
        let d1 = s.camera.distance();
        assert!(d1 > 1.8 * d0 && d1 < 2.2 * d0, "{d0} {d1}");
        s.execute("fit", json!({})).unwrap();
        assert!((s.camera.distance() - d1).abs() < 1e-6 * d1);
        s.execute("camera_view", json!({"view": "front"})).unwrap();
        let front_small = s.camera.distance();
        s.execute("reset", json!({"option": "camera_zoom_factor"})).unwrap();
        s.execute("camera_view", json!({"view": "front"})).unwrap();
        assert!(front_small > 1.5 * s.camera.distance(), "camera_view honours the fill fraction");
        s.execute("reset_camera", json!({})).unwrap();
        assert!((s.camera.distance() - d0).abs() < 1e-9 * d0);
        // 2D defaults to no padding: closer than 0.9.
        s.execute("set_options", json!({"options": {"interaction_style": "2d"}})).unwrap();
        s.execute("reset_camera", json!({})).unwrap();
        assert!(s.camera.distance() < d0);
    }

    #[test]
    fn specs_are_unique_and_dispatchable() {
        let mut names: Vec<_> = specs().iter().map(|s| s.name).collect();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n);
        let mut s = session();
        for spec in specs() {
            if let Err(e) = s.execute(spec.name, json!({})) {
                assert_ne!(e.code, "unknown_command", "{} not dispatched", spec.name);
            }
        }
    }

    #[test]
    fn m5_m7_commands_and_options() {
        let mut s = session();
        s.set_config_sources(vec!["/etc/igv/config.json".into(), "/home/u/.config/igv/config.json".into()]);
        let cfg = s.execute("print_config_info", json!({})).unwrap();
        assert_eq!(cfg["config_file"], "/etc/igv/config.json");
        assert_eq!(cfg["config_files"].as_array().unwrap().len(), 2);

        s.execute("open", json!({"path": "a.stl"})).unwrap();
        let mi = s.execute("print_mesh_info", json!({})).unwrap();
        assert_eq!(mi["totals"]["meshes"], 1);
        assert!(mi["text"].as_str().unwrap().contains("Number of meshes: 1"));

        // Axis colors via F3D names and color literals, hierarchy, axes_grid.enable, unlit, textures_transform, depth, blur, blending.
        s.run_script(
            "set ui.x_color f3d_red\nset ui.y_color \"#00ff00\"\nset ui.z_color 0,0,1\n\
             set ui.scene_hierarchy true\nset render.axes_grid.enable true\n\
             set model.unlit true\nset model.textures_transform scale:2;translation:0.5,0.25\n\
             set render.effect.display_depth true\nset render.background.blur.enable true\n\
             set render.background.blur.coc 12.5\nset render.effect.blending.mode stochastic\n\
             rotate_hdri 45\ncycle_blending\nprint_mesh_info\n",
        )
        .unwrap();
        assert!(s.options.x_color.is_some() && s.options.y_color.is_some() && s.options.z_color.is_some());
        assert!(s.options.scene_hierarchy && s.options.axes_grid);
        assert_eq!(s.options.unlit, Some(true));
        assert_eq!(s.options.textures_transform, Some([[2.0, 0.0, 0.5], [0.0, 2.0, 0.25]]));
        assert!(s.options.display_depth && s.options.blur_background);
        assert_eq!(s.options.blur_coc, 12.5);
        assert_eq!(s.options.hdri_rotation, 45.0);
        // stochastic -> cycle_blending -> none
        assert_eq!(s.options.blending, igv_scene::BlendingMode::None);

        let r = s.execute("add_files_or_set_hdri", json!({"paths": ["sky.hdr", "b.stl"]})).unwrap();
        assert_eq!(r["hdri_file"], "sky.hdr");
        assert_eq!(s.options.hdri_file.as_deref(), Some("sky.hdr"));
    }

    #[test]
    fn file_dialog_and_interaction_log_playback() {
        let mut s = session();
        // Without a window callback, open_file_dialog reports unsupported.
        assert_eq!(s.execute("open_file_dialog", json!({})).unwrap_err().code, "unsupported");
        // Cancelled dialog leaves scene untouched.
        s.set_file_dialog(Arc::new(|| Ok(Vec::new())));
        let cancelled = s.execute("open_file_dialog", json!({})).unwrap();
        assert_eq!(cancelled["cancelled"], true);
        // Selecting a file loads it through file groups.
        s.set_file_dialog(Arc::new(|| Ok(vec!["chosen.stl".into()])));
        let opened = s.execute("open_file_dialog", json!({})).unwrap();
        assert_eq!(opened["cancelled"], false);
        assert!(s.files.len() == 1 && s.files[0].ends_with("chosen.stl"));

        // Record & replay an interaction log (both JSONL commands and F3D script lines).
        let dir = std::env::temp_dir().join(format!("igv_cmd_log_{}", std::process::id()));
        let log_path = dir.join("interactions.log");
        let mut rec = InteractionRecorder::create(&log_path).unwrap();
        rec.record("set_options", &json!({"options": {"anti_aliasing": "taa", "edges": true}})).unwrap();
        rec.record("rotate_hdri", &json!({"angle": 30.0})).unwrap();
        drop(rec);
        let mut txt = std::fs::read_to_string(&log_path).unwrap();
        txt.push_str("set render.grid.enable true\n");
        std::fs::write(&log_path, txt).unwrap();

        let mut s2 = session();
        let report = s2.play_interaction_log(&log_path).unwrap();
        assert_eq!(report.executed, 3);
        assert!(!report.exit);
        assert_eq!(s2.options.anti_aliasing, igv_scene::AntiAliasing::Taa);
        assert!(s2.options.edges && s2.options.grid);
        assert_eq!(s2.options.hdri_rotation, 30.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_animation_support_warns_on_single_and_multi_files() {
        let mut s = session();
        let r0 = s.execute("open", json!({"path": "a.fbx"})).unwrap();
        assert!(r0.get("animation_warning").is_none());
        // Appending a MULTI-animation glTF file to a SINGLE-animation FBX warns.
        let r1 = s.execute("open", json!({"path": "b.glb", "append": true})).unwrap();
        assert!(r1["animation_warning"].as_str().is_some_and(|w| w.contains("SINGLE")));
        assert!(s.scene.provenance.iter().any(|p| p.contains("SINGLE")));

        // Mixing two MULTI files does not warn.
        let mut s2 = session();
        s2.execute("open", json!({"path": "a.gltf"})).unwrap();
        let r2 = s2.execute("open", json!({"path": "b.glb", "append": true})).unwrap();
        assert!(r2.get("animation_warning").is_none());
    }
}
