//! `igv`: a fast, lightweight, agent-first 3D file viewer.
//!
//! Option names follow F3D where one exists, so `igv model.glb --output out.png -e --up=+z` works like F3D.
//! Everything goes through the typed command layer (`igv-command`), the same one agents use via `igv --mcp`.

use clap::Parser;
use igv_command::{CommandError, GroupOptions, Session};
use igv_scene::RenderBackend;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

mod config;
mod output;
mod pipe;

#[derive(Parser, Debug)]
#[command(
    name = "igv",
    version,
    about = "IronGeometryVisualizer: fast, agent-first 3D file viewer (F3D-compatible options)"
)]
struct Cli {
    /// Files to open. Formats: anything IronGeometryConverter reads (see --list-formats).
    files: Vec<PathBuf>,

    // ---- application ----
    /// Render offscreen to this PNG and exit (F3D --output). `-` writes the PNG to stdout; `{model}`, `{n}`, `{date}`
    /// ... are filename template variables.
    #[arg(long, short = 'o')]
    output: Option<PathBuf>,
    /// Image size WIDTH,HEIGHT or WIDTHxHEIGHT (F3D --resolution; default 1280,720).
    #[arg(long)]
    resolution: Option<String>,
    /// Initial window position X,Y in physical pixels (F3D --position).
    #[arg(long, allow_hyphen_values = true)]
    position: Option<String>,
    /// Configuration file or directory, or a name searched in the config directories; `f3d` reads F3D's own
    /// (F3D --config).
    #[arg(long)]
    config: Option<String>,
    /// Ignore all configuration files, the built-in per-format defaults included (F3D --no-config).
    #[arg(long = "no-config", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    no_config: Option<bool>,
    /// Force a specific format/reader by name or extension, ignoring the file extension (F3D --force-reader).
    #[arg(long = "force-reader")]
    force_reader: Option<String>,
    /// Filename template for interactive screenshots (F3D --screenshot-filename; default `{app}/{model}_{n}.png`
    /// under the pictures directory).
    #[arg(long = "screenshot-filename")]
    screenshot_filename: Option<String>,
    /// List the key bindings of the window and exit (F3D --list-bindings).
    #[arg(long = "list-bindings")]
    list_bindings: bool,
    /// Log verbosity: debug, info, warning, error or quiet; a bare flag means debug (F3D --verbose). Without it igv
    /// logs warnings and errors only (F3D defaults to info). Shift + V cycles the level in the window.
    #[arg(long, num_args = 0..=1, default_missing_value = "debug", require_equals = true)]
    verbose: Option<String>,
    /// With --output, write a PNG with a transparent background (F3D --no-background). An HDRI skybox overrides it.
    #[arg(long = "no-background", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    no_background: Option<bool>,
    /// Load the files, print the scene information and exit without rendering (F3D --no-render; combine with
    /// --verbose for more detail).
    #[arg(long = "no-render", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    no_render: Option<bool>,
    /// Skip files bigger than this many MiB; a negative value means no limit (F3D --max-size).
    #[arg(long = "max-size", allow_negative_numbers = true)]
    max_size: Option<f64>,
    /// How several files are shown: `single` (one at a time, Left / Right step), `all` (together) or `dir` (one
    /// group per directory) (F3D --multi-file-mode; default single).
    #[arg(long = "multi-file-mode")]
    multi_file_mode: Option<String>,
    /// Group files whose paths match this regex, captured groups replaced by `*` (F3D --multi-file-regex).
    #[arg(long = "multi-file-regex")]
    multi_file_regex: Option<String>,
    /// When a directory is opened, add its sub-directories too (F3D --recursive-dir-add).
    #[arg(long = "recursive-dir-add", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    recursive_dir_add: Option<bool>,
    /// When a file group loads nothing, remove it and load the next one (F3D --remove-empty-file-groups).
    #[arg(long = "remove-empty-file-groups", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    remove_empty_file_groups: Option<bool>,
    /// Render and compare with this PNG, exit non-zero when the difference exceeds --reference-threshold. Use
    /// --output to write the rendering (a missing reference is created there, and the run still fails)
    /// (F3D --reference).
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Largest image error that still passes --reference (F3D --reference-threshold; default 0.04).
    #[arg(long = "reference-threshold")]
    reference_threshold: Option<f64>,
    /// Record interactive commands to this log file for later replay (F3D --interaction-test-record).
    #[arg(long = "interaction-test-record")]
    interaction_test_record: Option<PathBuf>,
    /// Play back an interaction log recorded by --interaction-test-record (or F3D script lines) (F3D --interaction-test-play).
    #[arg(long = "interaction-test-play")]
    interaction_test_play: Option<PathBuf>,
    /// Run an MCP / JSON-RPC server on stdin/stdout for agents.
    #[arg(long)]
    mcp: bool,
    /// Print capabilities (formats, backends, commands) as JSON and exit.
    #[arg(long)]
    describe: bool,
    /// List readable formats and exit (F3D --list-readers).
    #[arg(long = "list-formats", visible_alias = "list-readers")]
    list_formats: bool,
    /// Execute a JSON file of commands ([{"name": .., "params": {..}}, ..]) after loading.
    #[arg(long)]
    script: Option<PathBuf>,
    /// Execute an F3D command script (one command per line, `#` comments) after loading (F3D --command-script).
    #[arg(long = "command-script")]
    command_script: Option<PathBuf>,
    /// Set a libf3d option, `name=value`; repeatable (F3D -D/--define). Also accepts igv option keys.
    #[arg(short = 'D', long = "define")]
    define: Vec<String>,
    /// Reset a libf3d option to its default; repeatable (F3D -R/--reset).
    #[arg(short = 'R', long = "reset")]
    reset: Vec<String>,
    /// Print command results as JSON on stdout.
    #[arg(long)]
    json: bool,
    /// Force a backend: wgpu or rtx.
    #[arg(long)]
    backend: Option<String>,
    /// Extra options as a JSON object, e.g. '{"exposure": 1.0}' (any RenderOptions field).
    #[arg(long = "options-json")]
    options_json: Option<String>,

    // ---- general / window ----
    /// Up direction: +x, -x, +y, -y, +z, -z (F3D --up).
    #[arg(long)]
    up: Option<String>,
    /// Background colour R,G,B in [0,1] (F3D --background-color).
    #[arg(long = "background-color")]
    background_color: Option<String>,
    /// Show the grid (F3D --grid).
    #[arg(long, short = 'g', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    grid: Option<bool>,
    /// Show axes (F3D --axis).
    #[arg(long = "axis", short = 'x', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    axis: Option<bool>,
    /// X axis colour R,G,B or colour name (F3D --x-color).
    #[arg(long = "x-color")]
    x_color: Option<String>,
    /// Y axis colour R,G,B or colour name (F3D --y-color).
    #[arg(long = "y-color")]
    y_color: Option<String>,
    /// Z axis colour R,G,B or colour name (F3D --z-color).
    #[arg(long = "z-color")]
    z_color: Option<String>,
    /// Size of one major grid square in world units; default picked from the scene size (F3D --grid-unit).
    #[arg(long = "grid-unit")]
    grid_unit: Option<f32>,
    /// Minor lines per major grid square, at least 2 (F3D --grid-subdivisions, default 10).
    #[arg(long = "grid-subdivisions")]
    grid_subdivisions: Option<u32>,
    /// Grid line colour R,G,B in [0,1] (F3D --grid-color; default contrasts with the background, F3D's is black).
    #[arg(long = "grid-color")]
    grid_color: Option<String>,
    /// Put the grid on the world origin plane instead of under the model (F3D --grid-absolute).
    #[arg(long = "grid-absolute", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    grid_absolute: Option<bool>,
    /// Strength of the model's reflection in the grid plane, 0 to 1 (F3D --grid-reflection, default 0).
    #[arg(long = "grid-reflection")]
    grid_reflection: Option<f32>,
    /// Gridlines on the back faces of the model's bounding box, with tick values and axis names (F3D --axes-grid).
    #[arg(long = "axes-grid", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    axes_grid: Option<bool>,
    /// Show cell edges (F3D --edges).
    #[arg(long, short = 'e', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    edges: Option<bool>,
    /// Show skeleton armature overlay on skinned glTF models (F3D --armature).
    #[arg(long = "armature", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    armature: Option<bool>,
    /// Light intensity factor for the light kit and ambient light (F3D --light-intensity, default 1).
    #[arg(long = "light-intensity")]
    light_intensity: Option<f32>,
    /// Point size in pixels (F3D --point-size).
    #[arg(long = "point-size")]
    point_size: Option<f32>,
    /// Play a recorded lidar sweep by sweep: draw only the points of the last SECONDS up to the time shown, and at least
    /// the newest sweep (0 = just that one). Clouds with a time per point (LAS and LAZ GPS time) are cut into sweeps.
    /// Without it all points are drawn at once.
    #[arg(long = "point-history", value_name = "SECONDS")]
    point_history: Option<f32>,
    /// Point sprite type: none, sphere, gaussian, circle, stddev, bound or cross (F3D --point-sprites; bare flag =
    /// sphere). F3D's `-o` short form is taken by --output here.
    #[arg(long = "point-sprites", num_args = 0..=1, default_missing_value = "sphere", require_equals = true)]
    point_sprites: Option<String>,
    /// Point sprite size (F3D --point-sprites-size, default 10; x0.001 of the scene diagonal unless absolute).
    #[arg(long = "point-sprites-size")]
    point_sprites_size: Option<f32>,
    /// Point sprite size is in world units (F3D --point-sprites-absolute-size).
    #[arg(long = "point-sprites-absolute-size", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    point_sprites_absolute_size: Option<bool>,
    /// Add arrow glyphs along the vertex normals of every loaded mesh (F3D --normal-glyphs).
    #[arg(long = "normal-glyphs", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    normal_glyphs: Option<bool>,
    /// Normal glyph size, a multiplier on the default of 5% of the mesh bounds diagonal (F3D --normal-glyphs-scale).
    #[arg(long = "normal-glyphs-scale")]
    normal_glyphs_scale: Option<f32>,
    /// Line width in pixels (F3D --line-width).
    #[arg(long = "line-width")]
    line_width: Option<f32>,

    // ---- window overlays ----
    /// Show the FPS counter (F3D -z/--fps; key Z).
    #[arg(long, short = 'z', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    fps: Option<bool>,
    /// Show the file name (F3D -n/--filename; key N).
    #[arg(long, short = 'n', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    filename: Option<bool>,
    /// Show the scene metadata (F3D -m/--metadata; key M).
    #[arg(long, short = 'm', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    metadata: Option<bool>,
    /// Show the HDRI file name (F3D --hdri-filename; Shift + N).
    #[arg(long = "hdri-filename", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    hdri_filename: Option<bool>,
    /// Show the interactive scene hierarchy tree (F3D --scene-hierarchy; Shift + H).
    #[arg(long = "scene-hierarchy", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    scene_hierarchy: Option<bool>,
    /// Show notifications at the bottom left (F3D --notifications; Ctrl + K). Errors always show.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    notifications: Option<bool>,
    /// Show a progress bar while loading (F3D --loading-progress).
    #[arg(long = "loading-progress", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    loading_progress: Option<bool>,
    /// Show an animation progress bar in the window (F3D --animation-progress).
    #[arg(long = "animation-progress", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    animation_progress: Option<bool>,
    /// TrueType or OpenType font for the overlay text, e.g. for non-ASCII file names (F3D --font-file).
    #[arg(long = "font-file")]
    font_file: Option<String>,
    /// Scale of the overlay text (F3D --font-scale, default 1).
    #[arg(long = "font-scale")]
    font_scale: Option<f32>,
    /// Overlay text colour R,G,B in [0,1] (F3D --font-color, default 0.957,0.957,0.957).
    #[arg(long = "font-color")]
    font_color: Option<String>,
    /// Colour behind the overlay text R,G,B in [0,1] (F3D --backdrop-color, default F3D black).
    #[arg(long = "backdrop-color")]
    backdrop_color: Option<String>,
    /// Opacity of the backdrop behind the overlay text (F3D --backdrop-opacity, default 0.9).
    #[arg(long = "backdrop-opacity")]
    backdrop_opacity: Option<f32>,
    /// Scale the initial window size by the display scale factor (F3D --dpi-aware). Overlay text always follows it.
    #[arg(long = "dpi-aware", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    dpi_aware: Option<bool>,

    // ---- material ----
    /// Solid colour R,G,B overriding materials (F3D --color).
    #[arg(long)]
    color: Option<String>,
    /// Metallic override (F3D --metallic).
    #[arg(long)]
    metallic: Option<f32>,
    /// Roughness override (F3D --roughness).
    #[arg(long)]
    roughness: Option<f32>,
    /// Opacity (F3D --opacity).
    #[arg(long)]
    opacity: Option<f32>,
    /// Image replacing every material's base colour texture (F3D --texture-base-color).
    #[arg(long = "texture-base-color")]
    texture_base_color: Option<String>,
    /// ORM image (R occlusion, G roughness, B metallic) replacing every material's (F3D --texture-material).
    #[arg(long = "texture-material")]
    texture_material: Option<String>,
    /// Image replacing every material's emissive texture (F3D --texture-emissive).
    #[arg(long = "texture-emissive")]
    texture_emissive: Option<String>,
    /// Tangent-space normal map replacing every material's (F3D --texture-normal).
    #[arg(long = "texture-normal")]
    texture_normal: Option<String>,
    /// Matcap image: shade every surface from it by view-space normal (F3D --texture-matcap).
    #[arg(long = "texture-matcap")]
    texture_matcap: Option<String>,
    /// Emissive factor R,G,B replacing every material's (F3D --emissive-factor).
    #[arg(long = "emissive-factor")]
    emissive_factor: Option<String>,
    /// Normal map scale replacing every material's (F3D --normal-scale).
    #[arg(long = "normal-scale")]
    normal_scale: Option<f32>,
    /// Index of refraction, 1.0 to 2.5, replacing every material's (F3D --base-ior).
    #[arg(long = "base-ior")]
    base_ior: Option<f32>,
    /// Replace the base colour with a UV checkerboard (F3D --checkerboard).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    checkerboard: Option<bool>,
    /// Override model lighting: bare flag or `true` draws unlit, `false` forces lit (F3D --unlit).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    unlit: Option<bool>,
    /// Global 2D texture transform: 9 numbers or `scale:sx[,sy];translation:tx,ty;angle:deg` (F3D --textures-transform).
    #[arg(long = "textures-transform")]
    textures_transform: Option<String>,
    /// Back faces: visible or hidden, for every material (F3D --backface-type).
    #[arg(long = "backface-type")]
    backface_type: Option<String>,

    // ---- lighting / post ----
    /// HDRI environment (equirectangular .hdr/.exr) (F3D --hdri-file).
    #[arg(long = "hdri-file")]
    hdri_file: Option<String>,
    /// Light the scene using the HDRI environment (F3D --hdri-ambient).
    #[arg(long = "hdri-ambient", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    hdri_ambient: Option<bool>,
    /// Draw the HDRI as background (F3D --hdri-skybox).
    #[arg(long = "hdri-skybox", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    hdri_skybox: Option<bool>,
    /// Horizontal rotation of the HDRI environment in degrees (Shift + right drag in window).
    #[arg(long = "hdri-rotation", allow_negative_numbers = true)]
    hdri_rotation: Option<f32>,
    /// Blur the HDRI skybox background with hexagonal bokeh (F3D -u/--blur-background; key U).
    #[arg(long = "blur-background", short = 'u', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    blur_background: Option<bool>,
    /// Circle-of-confusion radius in pixels for --blur-background (F3D --blur-coc, default 20).
    #[arg(long = "blur-coc")]
    blur_coc: Option<f32>,
    /// Display the opaque depth buffer as grayscale, or colormapped with -s (F3D --display-depth).
    #[arg(long = "display-depth", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    display_depth: Option<bool>,
    /// Ambient occlusion (F3D --ambient-occlusion).
    #[arg(long = "ambient-occlusion", short = 'q', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    ambient_occlusion: Option<bool>,
    /// Shadows from the key light (igv extension; F3D has no equivalent).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    shadows: Option<bool>,
    /// Tone mapping (F3D -t/--tone-mapping). Bare flag = aces; or give true/false, none, aces, khronos.
    #[arg(long = "tone-mapping", short = 't', num_args = 0..=1, default_missing_value = "aces", require_equals = true)]
    tone_mapping: Option<String>,
    /// Anti-aliasing (F3D -a/--anti-aliasing). Bare flag = fxaa; or true/false, none, fxaa, ssaa, taa.
    #[arg(long = "anti-aliasing", short = 'a', num_args = 0..=1, default_missing_value = "fxaa", require_equals = true)]
    anti_aliasing: Option<String>,
    /// Translucency blending mode: none, ddp, sort, sort_cpu or stochastic (F3D -p/--blending; bare flag = ddp).
    #[arg(long = "blending", short = 'p', num_args = 0..=1, default_missing_value = "ddp", require_equals = true)]
    blending: Option<String>,

    // ---- scientific ----
    /// Colour by a data array (F3D -s/--scalar-coloring); the first array unless --coloring-array is given.
    #[arg(long = "scalar-coloring", short = 's', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    scalar_coloring: Option<bool>,
    /// Array to colour by (F3D --coloring-array). Implies --scalar-coloring.
    #[arg(long = "coloring-array")]
    coloring_array: Option<String>,
    /// Component index (F3D -y/--coloring-component): -1 = magnitude (the default), -2 = direct scalars (the values
    /// are L, LA, RGB or RGBA colours), n >= 0 = that component. A bare flag means -2.
    #[arg(long = "coloring-component", short = 'y', allow_negative_numbers = true)]
    coloring_component: Option<i32>,
    /// Look for the colouring array on the cells instead of the points (F3D -c/--coloring-by-cells).
    #[arg(long = "coloring-by-cells", short = 'c', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    coloring_by_cells: Option<bool>,
    /// Scalar range MIN,MAX (F3D --coloring-range). It holds for every time step.
    #[arg(long = "coloring-range")]
    coloring_range: Option<String>,
    /// Colouring range across the snapshots of a series: `per-snapshot` (automatic for each one, the default),
    /// `fixed` (needs --coloring-range) or `union` (the min and max of the colouring array over the snapshots, grown as
    /// they load, as F3D does while playing) (igv; the `coloring_range` command).
    #[arg(long = "coloring-range-mode")]
    coloring_range_mode: Option<String>,
    /// Direct volume rendering of the volume cells (F3D -v/--volume): the colouring array is resampled onto a grid and
    /// ray marched. Forces colouring (the first array unless --coloring-array is given). Surfaces stay drawn: hide the
    /// boundary to look inside. V toggles it in the window.
    #[arg(long = "volume", short = 'v', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    volume: Option<bool>,
    /// Invert the volume opacity function (F3D -i/--volume-inverse). I toggles it in the window.
    #[arg(long = "volume-inverse", short = 'i', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    volume_inverse: Option<bool>,
    /// Volume opacity map: `value,opacity` pairs, values normalised to the colouring range (F3D
    /// --volume-opacity-map; default 0,0,1,1).
    #[arg(long = "volume-opacity-map", allow_hyphen_values = true)]
    volume_opacity_map: Option<String>,
    /// Image whose first row is the volume opacity over the colouring range; replaces --volume-opacity-map (F3D
    /// --volume-opacity-file). A path, file name or stem, searched like colormap files.
    #[arg(long = "volume-opacity-file")]
    volume_opacity_file: Option<String>,
    /// Grid nodes along the longest side of the resampled volume (igv; 8 to 512, default 192).
    #[arg(long = "volume-resolution")]
    volume_resolution: Option<u32>,
    /// Click gaussian splats in the window to burn them down to embers; they come back by themselves (igv). On with
    /// --camera-walk.
    #[arg(long = "burn-on-click", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    burn_on_click: Option<bool>,
    /// Animated flow along line meshes (igv extension): dashes move along streamlines, field lines and pathlines
    /// towards increasing `integration time` (or `particle time`, `arc length`; see --flow-array). The window redraws
    /// continuously while it is on; --output renders the dashes at --flow-time.
    #[arg(long = "flow-animation", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    flow_animation: Option<bool>,
    /// Flow parameter array, or a comma-separated preference list (igv; default
    /// `integration time,particle time,arc length`).
    #[arg(long = "flow-array")]
    flow_array: Option<String>,
    /// Flow dash periods per second (igv; default 0.5).
    #[arg(long = "flow-speed", allow_negative_numbers = true)]
    flow_speed: Option<f32>,
    /// Distance between flow dashes, in flow-parameter units (igv; default 1/30 of the scene diagonal in arc length).
    #[arg(long = "flow-spacing")]
    flow_spacing: Option<f32>,
    /// Lit fraction of each flow dash period, in (0, 1] (igv; default 0.35).
    #[arg(long = "flow-dash")]
    flow_dash: Option<f32>,
    /// Time of the flow dashes, in seconds (igv; default 0). A given time renders the same image, so --output frames
    /// at increasing times make an animation.
    #[arg(long = "flow-time", allow_negative_numbers = true)]
    flow_time: Option<f32>,

    // ---- animation (snapshot groups & document clips) ----
    /// Start playing the snapshots of a series or document animations at once in the window (F3D --animation-autoplay).
    #[arg(long = "animation-autoplay", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    animation_autoplay: Option<bool>,
    /// Comma-separated document animation indices to play: default `0`, `-1` for all, `none` for off (F3D --animation-indices).
    #[arg(long = "animation-indices", allow_hyphen_values = true)]
    animation_indices: Option<String>,
    /// Solver time per second of wall time while playing; negative plays backward (F3D --animation-speed-factor;
    /// default 1).
    #[arg(long = "animation-speed-factor", allow_negative_numbers = true)]
    animation_speed_factor: Option<f64>,
    /// Show the snapshot at this solver time on start (F3D --animation-time).
    #[arg(long = "animation-time", allow_negative_numbers = true)]
    animation_time: Option<f64>,
    /// Walk the camera through the scene as this JSON file says: waypoints, speed, looks, hold, fov, up, steps (igv).
    /// Plays on the timeline; --output=frame_{frame:4}.png writes every frame.
    #[arg(long = "camera-walk")]
    camera_walk: Option<PathBuf>,
    /// Seconds each frame of a walk or animation is exposed, for motion blur; 0 for none (igv; try 0.0125). The window
    /// blurs one picture by how the camera moves; exported frames average --shutter-samples pictures.
    #[arg(long = "shutter")]
    shutter: Option<f64>,
    /// Seconds a sensor takes to read a frame from top to bottom, for rolling shutter (igv; phones: about 0.016).
    #[arg(long = "rolling-shutter")]
    rolling_shutter: Option<f64>,
    /// The look of a phone's lens and sensor, from 0 to 1: distortion, colour fringes, glow, darker corners and grain
    /// (igv).
    #[arg(long = "lens")]
    lens: Option<f32>,
    /// Film as a phone does: --shutter=0.0125 --rolling-shutter=0.016 --lens=1, unless they are given (igv).
    #[arg(long = "phone-camera")]
    phone_camera: bool,
    /// Pictures rendered per exported frame with --shutter or --rolling-shutter (igv; default 16).
    #[arg(long = "shutter-samples")]
    shutter_samples: Option<usize>,
    /// Playback ticks per second, and the frame duration of file groups without solver times (F3D --frame-rate;
    /// default 30). The window plays animations and camera walks at the display's rate unless this is given.
    #[arg(long = "frame-rate")]
    frame_rate: Option<f64>,
    /// Colour map: a name (f3d [default], cividis, cubehelix, gist_earth, hot, inferno, magma, plasma, seismic,
    /// viridis, turbo, coolwarm) or custom stops `val,color,val,color,...` / `val,r,g,b,...` (F3D --colormap).
    #[arg(long)]
    colormap: Option<String>,
    /// Colour map image: a path, file name or stem searched in the current dir, the user config dir
    /// (%APPDATA%\f3d\colormaps or ~/.config/f3d/colormaps) and F3D's install dir (F3D --colormap-file).
    #[arg(long = "colormap-file")]
    colormap_file: Option<String>,
    /// Number of distinct colours of the colour map; values below 1 keep it smooth (F3D --colormap-discretization).
    #[arg(long = "colormap-discretization", allow_negative_numbers = true)]
    colormap_discretization: Option<i32>,
    /// GLSL defining `vec4 pixel(vec2 uv)` (uniforms `source`, `resolution`, `time`), run last in the post
    /// pipeline of the wgpu backend (F3D --final-shader). Use @file to read the code from a file.
    #[arg(long = "final-shader")]
    final_shader: Option<String>,
    /// Show the scalar bar (F3D -b/--coloring-scalar-bar).
    #[arg(long = "coloring-scalar-bar", short = 'b', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    bar: Option<bool>,

    // ---- camera ----
    /// Camera position X,Y,Z (F3D --camera-position).
    #[arg(long = "camera-position")]
    camera_position: Option<String>,
    /// Camera view direction X,Y,Z, looking at the model centre (F3D --camera-direction).
    #[arg(long = "camera-direction", allow_hyphen_values = true)]
    camera_direction: Option<String>,
    /// Camera focal point X,Y,Z (F3D --camera-focal-point).
    #[arg(long = "camera-focal-point")]
    camera_focal_point: Option<String>,
    /// Camera view up X,Y,Z (F3D --camera-view-up).
    #[arg(long = "camera-view-up")]
    camera_view_up: Option<String>,
    /// Vertical view angle in degrees (F3D --camera-view-angle).
    #[arg(long = "camera-view-angle")]
    camera_view_angle: Option<f64>,
    /// Orthographic projection (F3D --camera-orthographic).
    #[arg(long = "camera-orthographic", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    camera_orthographic: Option<bool>,
    /// Azimuth (yaw) applied after other camera options, degrees (F3D --camera-azimuth-angle).
    #[arg(long = "camera-azimuth-angle")]
    camera_azimuth_angle: Option<f64>,
    /// Elevation (pitch) applied after other camera options, degrees (F3D --camera-elevation-angle).
    #[arg(long = "camera-elevation-angle")]
    camera_elevation_angle: Option<f64>,

    /// Fraction of the viewport the fitted model fills, relative to autozoom (F3D --camera-zoom-factor, > 0).
    #[arg(long = "camera-zoom-factor")]
    camera_zoom_factor: Option<f64>,
    /// Scene camera to use (F3D --camera-index). Accepted and stored; the loaded documents carry no cameras yet.
    #[arg(long = "camera-index")]
    camera_index: Option<u32>,
    /// Invert the right-button zoom direction (F3D --invert-zoom).
    #[arg(long = "invert-zoom", num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    invert_zoom: Option<bool>,
    /// Interaction style: default, trackball or 2d (F3D -k, --interaction-style).
    #[arg(long = "interaction-style", short = 'k')]
    interaction_style: Option<String>,

    // ---- ray tracing ----
    /// Use the RTX path tracer (F3D --raytracing).
    #[arg(long, short = 'r', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    raytracing: Option<bool>,
    /// Samples per pixel (F3D --raytracing-samples).
    #[arg(long = "raytracing-samples")]
    raytracing_samples: Option<u32>,
    /// Denoise (F3D --raytracing-denoise).
    #[arg(long = "raytracing-denoise", short = 'd', num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    raytracing_denoise: Option<bool>,

    // ---- testing ----
    /// Deterministic rendering (fixed seeds, no temporal effects).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", require_equals = true, value_parser = parse_f3d_bool)]
    deterministic: Option<bool>,
}

/// Parse an F3D CLI boolean value (`true/false`, `1/0`, `yes/no`, `on/off`, case-insensitive).
fn parse_f3d_bool(s: &str) -> Result<bool, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(format!("'{s}' is not a boolean (expected true/false/1/0/yes/no/on/off)")),
    }
}

fn parse_list(s: &str, n: usize, what: &str) -> Result<Vec<f64>, CommandError> {
    let v: Result<Vec<f64>, _> = s.split([',', 'x', ' ']).filter(|t| !t.is_empty()).map(str::parse::<f64>).collect();
    match v {
        Ok(v) if v.len() == n && v.iter().all(|x| x.is_finite()) => Ok(v),
        _ => Err(CommandError::new("invalid_params", format!("{what} expects {n} comma-separated numbers, got '{s}'"))),
    }
}

/// Parse an sRGB colour (`r,g,b`, `#RRGGBB` or a colour name).
fn parse_srgb(s: &str, what: &str) -> Result<[f64; 3], CommandError> {
    igv_scene::parse_srgb_color(s)
        .ok_or_else(|| CommandError::new("invalid_params", format!("{what} expects r,g,b or a colour name, got '{s}'")))
}

/// F3D colour arguments are sRGB; RenderOptions colours are linear.
fn srgb_to_linear(c: f64) -> f64 {
    igv_scene::srgb_to_linear(c)
}

/// Translate F3D-style flags into one `set_options` patch.
fn options_patch(cli: &Cli) -> Result<Value, CommandError> {
    let mut o = serde_json::Map::new();
    let res = parse_list(cli.resolution.as_deref().unwrap_or("1280,720"), 2, "--resolution")?;
    o.insert("width".into(), json!(res[0] as u32));
    o.insert("height".into(), json!(res[1] as u32));
    if let Some(up) = &cli.up {
        let parsed = igv_scene::UpAxis::parse(up)
            .ok_or_else(|| CommandError::new("invalid_params", format!("--up: unknown axis '{up}'")))?;
        o.insert("up".into(), serde_json::to_value(parsed).expect("serialisable"));
    }
    if let Some(c) = &cli.background_color {
        let v = parse_srgb(c, "--background-color")?;
        o.insert("background".into(), json!([srgb_to_linear(v[0]), srgb_to_linear(v[1]), srgb_to_linear(v[2]), 1.0]));
    }
    if let Some(r) = &cli.force_reader {
        o.insert("force_reader".into(), json!(r));
    }
    for (flag, key) in [
        (cli.grid, "grid"),
        (cli.axis, "axes"),
        (cli.edges, "edges"),
        (cli.armature, "armature"),
        (cli.hdri_ambient, "hdri_ambient"),
        (cli.hdri_skybox, "hdri_skybox"),
        (cli.blur_background, "blur_background"),
        (cli.display_depth, "display_depth"),
        (cli.ambient_occlusion, "ambient_occlusion"),
        (cli.shadows, "shadows"),
        (cli.point_sprites_absolute_size, "point_sprites_absolute_size"),
        (cli.normal_glyphs, "normal_glyphs"),
        (cli.bar, "scalar_bar"),
        (cli.raytracing, "raytracing"),
        (cli.raytracing_denoise, "raytracing_denoise"),
        (cli.deterministic, "deterministic"),
        (cli.grid_absolute, "grid_absolute"),
        (cli.axes_grid, "axes_grid"),
        (cli.fps, "fps"),
        (cli.filename, "filename"),
        (cli.metadata, "metadata"),
        (cli.hdri_filename, "hdri_filename"),
        (cli.scene_hierarchy, "scene_hierarchy"),
        (cli.notifications, "notifications"),
        (cli.loading_progress, "loader_progress"),
        (cli.animation_progress, "animation_progress"),
        (cli.dpi_aware, "dpi_aware"),
        (cli.burn_on_click, "burn_on_click"),
        (cli.flow_animation, "flow_animation"),
        (cli.volume, "volume"),
        (cli.volume_inverse, "volume_inverse"),
        (cli.invert_zoom, "invert_zoom"),
        (cli.checkerboard, "checkerboard"),
        (cli.unlit, "unlit"),
        (cli.coloring_by_cells, "coloring_by_cells"),
    ] {
        if let Some(v) = flag {
            o.insert(key.into(), json!(v));
        }
    }
    if let Some(v) = cli.grid_unit {
        if !(v.is_finite() && v > 0.0) {
            return Err(CommandError::new("invalid_params", "--grid-unit must be a number > 0"));
        }
        o.insert("grid_unit".into(), json!(v));
    }
    if let Some(v) = cli.grid_reflection {
        if !(v.is_finite() && v >= 0.0) {
            return Err(CommandError::new("invalid_params", "--grid-reflection must be a number >= 0"));
        }
        o.insert("grid_reflection".into(), json!(v.min(1.0)));
    }
    if let Some(v) = cli.grid_subdivisions {
        o.insert("grid_subdivisions".into(), json!(v.max(2)));
    }
    if let Some(c) = &cli.grid_color {
        let v = parse_srgb(c, "--grid-color")?;
        o.insert("grid_color".into(), json!([srgb_to_linear(v[0]), srgb_to_linear(v[1]), srgb_to_linear(v[2])]));
    }
    for (flag, key, what) in [
        (&cli.x_color, "x_color", "--x-color"),
        (&cli.y_color, "y_color", "--y-color"),
        (&cli.z_color, "z_color", "--z-color"),
    ] {
        if let Some(c) = flag {
            let v = parse_srgb(c, what)?;
            o.insert(key.into(), json!([srgb_to_linear(v[0]), srgb_to_linear(v[1]), srgb_to_linear(v[2])]));
        }
    }
    // Overlay colours are display (sRGB) values as written.
    for (flag, key, what) in
        [(&cli.font_color, "font_color", "--font-color"), (&cli.backdrop_color, "backdrop_color", "--backdrop-color")]
    {
        if let Some(c) = flag {
            let v = parse_srgb(c, what)?;
            o.insert(key.into(), json!([v[0].clamp(0.0, 1.0), v[1].clamp(0.0, 1.0), v[2].clamp(0.0, 1.0)]));
        }
    }
    if let Some(v) = cli.font_scale {
        if !(v.is_finite() && v > 0.0) {
            return Err(CommandError::new("invalid_params", "--font-scale must be a number > 0"));
        }
        o.insert("font_scale".into(), json!(v));
    }
    if let Some(v) = cli.backdrop_opacity {
        if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
            return Err(CommandError::new("invalid_params", "--backdrop-opacity must be in [0, 1]"));
        }
        o.insert("backdrop_opacity".into(), json!(v));
    }
    if let Some(v) = &cli.font_file {
        o.insert("font_file".into(), json!(v));
    }
    if let Some(v) = cli.light_intensity {
        if !(v.is_finite() && v >= 0.0) {
            return Err(CommandError::new("invalid_params", "--light-intensity must be a number >= 0"));
        }
        o.insert("light_intensity".into(), json!(v));
    }
    if let Some(v) = cli.camera_zoom_factor {
        if !(v.is_finite() && v > 0.0) {
            return Err(CommandError::new("invalid_params", "--camera-zoom-factor must be a number > 0"));
        }
        o.insert("camera_zoom_factor".into(), json!(v));
    }
    if let Some(v) = cli.camera_index {
        o.insert("camera_index".into(), json!(v));
    }
    if let Some(indices) = &cli.animation_indices {
        let trimmed = indices.trim();
        let parsed: Vec<i32> = if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
            Vec::new()
        } else {
            trimmed
                .split([',', ' '])
                .filter(|t| !t.is_empty())
                .map(|t| {
                    t.parse::<i32>().map_err(|_| {
                        CommandError::new(
                            "invalid_params",
                            format!("--animation-indices expects comma-separated integers, got '{indices}'"),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        o.insert("animation_indices".into(), json!(parsed));
    }
    if let Some(v) = &cli.interaction_style {
        let style = igv_scene::InteractionStyle::parse(v).ok_or_else(|| {
            CommandError::new(
                "invalid_params",
                format!("--interaction-style must be default, trackball or 2d, got '{v}'"),
            )
        })?;
        o.insert("interaction_style".into(), json!(style));
    }
    if let Some(v) = cli.point_size {
        o.insert("point_size".into(), json!(v));
    }
    if let Some(v) = cli.point_history {
        if !(v.is_finite() && v >= 0.0) {
            return Err(CommandError::new(
                "invalid_params",
                format!("--point-history must be 0 or more seconds, got {v}"),
            ));
        }
        o.insert("point_history".into(), json!(v));
    }
    if let Some(t) = &cli.point_sprites {
        let name = match parse_f3d_bool(t) {
            Ok(true) => "sphere",
            Ok(false) => "none",
            Err(_) => igv_scene::PointSprites::parse(t)
                .ok_or_else(|| {
                    CommandError::new(
                        "invalid_params",
                        format!(
                            "--point-sprites: unknown type '{t}' (none, sphere, gaussian, circle, stddev, bound, cross)"
                        ),
                    )
                })?
                .name(),
        };
        o.insert("point_sprites".into(), json!(name));
    }
    if let Some(v) = cli.point_sprites_size {
        o.insert("point_sprites_size".into(), json!(v));
    }
    if let Some(v) = cli.normal_glyphs_scale {
        o.insert("normal_glyphs_scale".into(), json!(v));
    }
    if let Some(v) = cli.line_width {
        o.insert("line_width".into(), json!(v));
    }
    if let Some(c) = &cli.color {
        let v = parse_srgb(c, "--color")?;
        o.insert("override_color".into(), json!([srgb_to_linear(v[0]), srgb_to_linear(v[1]), srgb_to_linear(v[2])]));
    }
    if let Some(v) = cli.metallic {
        o.insert("override_metallic".into(), json!(v));
    }
    if let Some(v) = cli.roughness {
        o.insert("override_roughness".into(), json!(v));
    }
    if let Some(v) = cli.opacity {
        o.insert("opacity".into(), json!(v));
    }
    for (flag, key) in [
        (&cli.texture_base_color, "texture_base_color"),
        (&cli.texture_material, "texture_material"),
        (&cli.texture_emissive, "texture_emissive"),
        (&cli.texture_normal, "texture_normal"),
        (&cli.texture_matcap, "texture_matcap"),
    ] {
        if let Some(p) = flag {
            o.insert(key.into(), json!(p));
        }
    }
    if let Some(c) = &cli.emissive_factor {
        let v = parse_list(c, 3, "--emissive-factor")?;
        if v.iter().any(|x| *x < 0.0) {
            return Err(CommandError::new("invalid_params", "--emissive-factor must be three numbers >= 0"));
        }
        o.insert("emissive_factor".into(), json!([v[0], v[1], v[2]]));
    }
    if let Some(v) = cli.normal_scale {
        if !v.is_finite() {
            return Err(CommandError::new("invalid_params", "--normal-scale must be a number"));
        }
        o.insert("normal_scale".into(), json!(v));
    }
    if let Some(v) = cli.base_ior {
        if !(v.is_finite() && (1.0..=2.5).contains(&v)) {
            return Err(CommandError::new("invalid_params", "--base-ior must be a number in [1, 2.5]"));
        }
        o.insert("base_ior".into(), json!(v));
    }
    if let Some(xf) = &cli.textures_transform {
        let m = igv_scene::parse_transform2d(xf).ok_or_else(|| {
            CommandError::new(
                "invalid_params",
                format!("--textures-transform expects 9 numbers or scale/translation/angle, got '{xf}'"),
            )
        })?;
        o.insert("textures_transform".into(), json!(m));
    }
    if let Some(r) = cli.hdri_rotation {
        if !r.is_finite() {
            return Err(CommandError::new("invalid_params", "--hdri-rotation must be a finite number"));
        }
        o.insert("hdri_rotation".into(), json!(r));
    }
    if let Some(c) = cli.blur_coc {
        if !c.is_finite() {
            return Err(CommandError::new("invalid_params", "--blur-coc must be a finite number"));
        }
        o.insert("blur_coc".into(), json!(c));
    }
    if let Some(t) = &cli.backface_type {
        let parsed = igv_scene::BackfaceType::parse(t).ok_or_else(|| {
            CommandError::new("invalid_params", format!("--backface-type: '{t}' is not visible or hidden"))
        })?;
        o.insert("backface_type".into(), json!(parsed.name()));
    }
    if let Some(v) = &cli.hdri_file {
        o.insert("hdri_file".into(), json!(v));
    }
    if let Some(v) = &cli.tone_mapping {
        let mode = match parse_f3d_bool(v) {
            Ok(true) => "khronos".to_string(),
            Ok(false) => "none".to_string(),
            Err(_) => v.trim().to_ascii_lowercase(),
        };
        o.insert("tone_mapping".into(), json!(mode));
    }
    if let Some(v) = &cli.anti_aliasing {
        let mode = match parse_f3d_bool(v) {
            Ok(true) => "fxaa".to_string(),
            Ok(false) => "none".to_string(),
            Err(_) => v.trim().to_ascii_lowercase(),
        };
        o.insert("anti_aliasing".into(), json!(mode));
    }
    if let Some(v) = &cli.blending {
        let name = match parse_f3d_bool(v) {
            Ok(true) => "ddp",
            Ok(false) => "none",
            Err(_) => igv_scene::BlendingMode::parse(v)
                .ok_or_else(|| {
                    CommandError::new(
                        "invalid_params",
                        format!("--blending: unknown mode '{v}' (none, ddp, sort, sort_cpu, stochastic)"),
                    )
                })?
                .name(),
        };
        o.insert("blending".into(), json!(name));
    }
    if let Some(a) = &cli.coloring_array {
        o.insert("scalar_coloring".into(), json!(a));
    } else if let Some(enable) = cli.scalar_coloring {
        o.insert("scalar_coloring".into(), if enable { json!("") } else { Value::Null });
    }
    if let Some(v) = cli.coloring_component {
        // -1 is the magnitude (unset); -2 is direct scalars; anything else below zero is not a mode.
        if v >= 0 || v == -2 {
            o.insert("scalar_component".into(), json!(v));
        }
    }
    if let Some(r) = &cli.coloring_range {
        o.insert("scalar_range".into(), json!(parse_list(r, 2, "--coloring-range")?));
    }
    if let Some(v) = &cli.colormap {
        o.insert("colormap".into(), json!(v));
    }
    if let Some(v) = &cli.colormap_file {
        // Takes precedence over --colormap, as in F3D.
        o.insert("colormap".into(), json!(format!("file:{v}")));
    }
    if let Some(v) = cli.colormap_discretization
        && v > 0
    {
        o.insert("colormap_discretization".into(), json!(v));
    }
    if let Some(v) = &cli.final_shader {
        let code = match v.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path)
                .map_err(|e| CommandError::new("invalid_params", format!("--final-shader {path}: {e}")))?,
            None => v.clone(),
        };
        o.insert("final_shader".into(), json!(code));
    }
    if let Some(v) = cli.raytracing_samples {
        o.insert("raytracing_samples".into(), json!(v.max(1)));
    }
    if let Some(a) = &cli.flow_array {
        o.insert("flow_array".into(), json!(a));
    }
    if let Some(m) = &cli.volume_opacity_map {
        let v: Result<Vec<f64>, _> = m.split([',', ' ']).filter(|t| !t.is_empty()).map(str::parse::<f64>).collect();
        match v {
            Ok(v) if v.iter().all(|x| x.is_finite()) => {
                o.insert("volume_opacity_map".into(), json!(v));
            }
            _ => {
                return Err(CommandError::new(
                    "invalid_params",
                    format!("--volume-opacity-map expects comma-separated numbers, got '{m}'"),
                ));
            }
        }
    }
    if let Some(f) = &cli.volume_opacity_file {
        o.insert("volume_opacity_file".into(), json!(f));
    }
    if let Some(r) = cli.volume_resolution {
        let lo = igv_scene::volume_render::MIN_RESOLUTION;
        let hi = igv_scene::volume_render::MAX_RESOLUTION;
        if !(lo..=hi).contains(&r) {
            return Err(CommandError::new("invalid_params", format!("--volume-resolution must be in [{lo}, {hi}]")));
        }
        o.insert("volume_resolution".into(), json!(r));
    }
    for (value, key, flag, positive) in [
        (cli.flow_speed, "flow_speed", "--flow-speed", false),
        (cli.flow_spacing, "flow_spacing", "--flow-spacing", true),
        (cli.flow_dash, "flow_dash", "--flow-dash", true),
        (cli.flow_time, "flow_time", "--flow-time", false),
    ] {
        if let Some(v) = value {
            if !v.is_finite() || (positive && v <= 0.0) || (key == "flow_dash" && v > 1.0) {
                let want = if key == "flow_dash" {
                    "in (0, 1]"
                } else if positive {
                    "> 0"
                } else {
                    "finite"
                };
                return Err(CommandError::new("invalid_params", format!("{flag} must be a number {want}")));
            }
            o.insert(key.into(), json!(v));
        }
    }
    let phone = |v: f32| cli.phone_camera.then_some(v);
    for (value, key, flag, most) in [
        (cli.lens.or(phone(1.0)), "lens", "--lens", 1.0),
        (cli.shutter.map(|v| v as f32).or(phone(0.0125)), "shutter", "--shutter", f32::MAX),
        (cli.rolling_shutter.map(|v| v as f32).or(phone(0.016)), "rolling_shutter", "--rolling-shutter", f32::MAX),
    ] {
        if let Some(v) = value {
            if !(0.0..=most).contains(&v) {
                let want = if most == 1.0 { "from 0 to 1" } else { "of 0 or more" };
                return Err(CommandError::new("invalid_params", format!("{flag} must be a number {want}")));
            }
            o.insert(key.into(), json!(v));
        }
    }
    if let Some(extra) = &cli.options_json {
        let v: Value = serde_json::from_str(extra)
            .map_err(|e| CommandError::new("invalid_params", format!("--options-json: {e}")))?;
        let m = v.as_object().ok_or_else(|| CommandError::new("invalid_params", "--options-json must be an object"))?;
        o.extend(m.clone());
    }
    Ok(Value::Object(o))
}

/// The playback and colouring-range commands for the animation flags, run before the files load.
fn time_commands(cli: &Cli) -> Result<Vec<(&'static str, Value)>, CommandError> {
    let mut out = Vec::new();
    let mut anim = serde_json::Map::new();
    if let Some(play) = cli.animation_autoplay {
        anim.insert("playing".into(), json!(play));
    }
    if let Some(s) = cli.animation_speed_factor {
        anim.insert("speed".into(), json!(s));
    }
    if let Some(r) = cli.frame_rate {
        if !(r.is_finite() && r > 0.0) {
            return Err(CommandError::new("invalid_params", "--frame-rate must be a positive number"));
        }
        anim.insert("frame_rate".into(), json!(r));
    }
    if !anim.is_empty() {
        out.push(("set_animation", Value::Object(anim)));
    }
    if let Some(mode) = &cli.coloring_range_mode {
        let mode = match mode.as_str() {
            "per-snapshot" | "per_snapshot" => "per_snapshot",
            "fixed" | "union" => mode.as_str(),
            other => {
                return Err(CommandError::new(
                    "invalid_params",
                    format!("--coloring-range-mode takes per-snapshot, fixed or union, got '{other}'"),
                ));
            }
        };
        out.push(("coloring_range", json!({"mode": mode})));
    }
    Ok(out)
}

fn camera_patch(cli: &Cli) -> Result<Option<Value>, CommandError> {
    let mut c = serde_json::Map::new();
    if let Some(s) = &cli.camera_position {
        c.insert("eye".into(), json!(parse_list(s, 3, "--camera-position")?));
    }
    if let Some(s) = &cli.camera_focal_point {
        c.insert("target".into(), json!(parse_list(s, 3, "--camera-focal-point")?));
    }
    if let Some(s) = &cli.camera_view_up {
        c.insert("up".into(), json!(parse_list(s, 3, "--camera-view-up")?));
    }
    if let Some(a) = cli.camera_view_angle {
        c.insert("fov_y_deg".into(), json!(a));
    }
    if let Some(ortho) = cli.camera_orthographic {
        c.insert("orthographic".into(), json!(ortho));
    }
    Ok((!c.is_empty()).then_some(Value::Object(c)))
}

fn build_session(cli: &Cli) -> Session {
    let mut session = Session::new(Arc::new(igv_load::ConverterLoader::new()));
    let picture = cli.output.as_ref().is_some_and(|o| !output::is_splat_output(o));
    let headless = !cli.no_render.unwrap_or(false)
        && (picture || cli.reference.is_some() || cli.mcp || cfg!(not(feature = "window")));
    if headless {
        // GPU start-up runs on a thread while files load; the backend is joined on first use.
        let wgpu_thread = std::thread::spawn(igv_render_wgpu::WgpuRenderer::new_headless);
        session.add_backend_factory(
            "wgpu",
            Box::new(move || match wgpu_thread.join() {
                Ok(r) => r.map(|b| Box::new(b) as Box<dyn RenderBackend>),
                Err(_) => Err(igv_scene::RenderError::Gpu("wgpu initialisation panicked".into())),
            }),
        );
    }
    // In window mode igv-app registers a "wgpu" backend that shares the window's device.
    #[cfg(feature = "rtx")]
    session.add_backend_factory(
        "rtx",
        Box::new(|| igv_render_rtx::RtxRenderer::new().map(|b| Box::new(b) as Box<dyn RenderBackend>)),
    );
    #[cfg(not(feature = "rtx"))]
    session.mark_unavailable("rtx", "this binary was built without the rtx feature");
    session
}

/// Stage timings on stderr when IGV_TIMING is set.
fn mark(stage: &str) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let t0 = START.get_or_init(std::time::Instant::now);
    if std::env::var_os("IGV_TIMING").is_some() {
        eprintln!("igv timing: {stage} at {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
}

fn emit(cli: &Cli, name: &str, v: &Value) {
    if cli.json {
        println!("{}", json!({"command": name, "result": v}));
    }
}

/// True when `path` may be loaded under `--max-size` (MiB; negative or absent means no limit). A file whose size
/// cannot be read is let through, so the loader reports the real error.
fn within_max_size(path: &std::path::Path, max_mib: Option<f64>) -> bool {
    let Some(max) = max_mib.filter(|m| *m >= 0.0) else { return true };
    std::fs::metadata(path).map_or(true, |m| (m.len() as f64) <= max * 1_048_576.0)
}

/// F3D's `--list-bindings` text for the window's key map.
fn bindings_text() -> Result<String, CommandError> {
    #[cfg(feature = "window")]
    {
        Ok(igv_app::bindings_text())
    }
    #[cfg(not(feature = "window"))]
    {
        Err(CommandError::new("no_window", "built without the window feature, so there are no key bindings"))
    }
}

/// `--normal-glyphs`: add arrow glyphs along the vertex normals of every mesh that is loaded now. This is a scene
/// change made once after loading (the `glyphs` command with `normals`), not a render-time effect, so toggling the
/// option later in a window does not add or remove them.
fn add_normal_glyphs(session: &mut igv_command::Session) -> Result<(), CommandError> {
    if !session.options.normal_glyphs {
        return Ok(());
    }
    let scale = f64::from(session.options.normal_glyphs_scale);
    if !(scale.is_finite() && scale > 0.0) {
        return Err(CommandError::new("invalid_params", "--normal-glyphs-scale must be a positive number"));
    }
    for mesh in 0..session.scene.meshes.len() {
        if session.scene.meshes[mesh].indices.is_empty() {
            continue;
        }
        session.execute("glyphs", json!({"mesh": mesh, "normals": true, "relative_scale": scale}))?;
    }
    Ok(())
}

fn finish_loaded_scene(cli: &Cli, session: &mut Session) -> Result<(), CommandError> {
    mark("files loaded");
    add_normal_glyphs(session)?;
    if cli.no_render.unwrap_or(false) {
        return Ok(());
    }
    // A source that declares its up axis (e.g. Z-up CAD) sets the default unless --up was given.
    if cli.up.is_none()
        && let Some(up) = session.scene.metadata.get("up").and_then(|u| igv_scene::UpAxis::parse(u))
    {
        session.execute("set_options", json!({"options": {"up": up}}))?;
    }
    // Gaussian-splat scenes: F3D's splat preset (black background, -Y up for 3DGS captures), unless overridden.
    if !session.scene.splats.is_empty() {
        let mut preset = serde_json::Map::new();
        if cli.up.is_none() {
            preset.insert("up".into(), json!("-y"));
        }
        if cli.background_color.is_none() {
            preset.insert("background".into(), json!([0.0, 0.0, 0.0, 1.0]));
        }
        if !preset.is_empty() {
            session.execute("set_options", json!({"options": preset}))?;
        }
    }
    if let Some(d) = &cli.camera_direction {
        let v = parse_list(d, 3, "--camera-direction")?;
        let cam = igv_scene::Camera::looking_aspect_frac(
            &session.view_bounds(),
            glam::DVec3::new(v[0], v[1], v[2]),
            glam::DVec3::from(session.options.up.vector()),
            f64::from(session.options.width.max(1)) / f64::from(session.options.height.max(1)),
            session.options.fit_fraction(),
        );
        session.execute("set_camera", json!({"eye": cam.eye, "target": cam.target, "up": cam.up}))?;
    }
    if let Some(c) = camera_patch(cli)? {
        session.execute("set_camera", c)?;
    }
    if let Some(walk) = &cli.camera_walk {
        let r = session.execute("camera_walk", json!({"path": walk.to_string_lossy()}))?;
        emit(cli, "camera_walk", &r);
        if let Some(time) = cli.animation_time {
            session.execute("seek_time", json!({"time": time}))?;
        }
    }
    if cli.camera_azimuth_angle.is_some() || cli.camera_elevation_angle.is_some() {
        session.execute(
            "orbit",
            json!({"yaw": cli.camera_azimuth_angle.unwrap_or(0.0), "pitch": cli.camera_elevation_angle.unwrap_or(0.0)}),
        )?;
    }
    if let Some(script) = &cli.script {
        let text = std::fs::read_to_string(script)
            .map_err(|e| CommandError::new("io_error", format!("{}: {e}", script.display())))?;
        let cmds: Value = serde_json::from_str(&text)
            .map_err(|e| CommandError::new("invalid_params", format!("{}: {e}", script.display())))?;
        let r = session.execute("replay", json!({"commands": cmds}))?;
        emit(cli, "replay", &r);
    }

    Ok(())
}

fn run(cli: &Cli, cfg: &config::Applied) -> Result<(), CommandError> {
    mark("start");
    if cli.list_bindings {
        print!("{}", bindings_text()?);
        return Ok(());
    }
    let mut session = build_session(cli);
    session.set_config_sources(cfg.sources.clone());

    if cli.describe || cli.list_formats {
        let d = session.execute("describe", json!({}))?;
        let out = if cli.list_formats { d["formats"].clone() } else { d };
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        return Ok(());
    }

    // Configuration files first, so every command-line option overrides them.
    config::run_sets(&mut session, &cfg.pre);
    let patch = options_patch(cli)?;
    let r = session.execute("set_options", json!({"options": patch}))?;
    log::debug!("options: {r}");
    // -R then -D, through the same option path as the `reset` / `set` commands.
    for name in &cli.reset {
        session.execute("reset", json!({"option": name}))?;
    }
    for def in &cli.define {
        let (name, value) = def.split_once('=').ok_or_else(|| {
            CommandError::new("invalid_params", format!("-D/--define expects name=value, got '{def}'"))
        })?;
        session.execute("set", json!({"option": name.trim(), "value": value}))?;
    }
    // Imperative (`!`) config options win over the command line.
    config::run_sets(&mut session, &cfg.post);
    for (name, params) in time_commands(cli)? {
        session.execute(name, params)?;
    }

    // Choose the grouping before dispatching to the desktop or loading synchronously for a terminal caller.
    let (group_opts, warnings) = GroupOptions::from_strings(
        cli.multi_file_mode.as_deref(),
        cli.multi_file_regex.as_deref(),
        cli.recursive_dir_add.unwrap_or(false),
        cli.remove_empty_file_groups.unwrap_or(false),
    );
    for w in warnings {
        log::warn!("{w}");
    }
    session.group_opts = group_opts;
    #[cfg(feature = "window")]
    if !cli.no_render.unwrap_or(false) && !cli.mcp && cli.output.is_none() && cli.reference.is_none() {
        return run_window(cli, cfg, session);
    }
    for f in &cli.files {
        session.add_path_filtered(f, |path| {
            let include = within_max_size(path, cli.max_size);
            if !include {
                log::warn!("{} skipped, file is bigger than max size", path.display());
            }
            include
        })?;
    }
    if !session.groups.is_empty() {
        let r = session.execute("load_file_group", json!({"index": 0}))?;
        emit(cli, "open", &r);
        if let Some(time) = cli.animation_time {
            let r = session.execute("seek_time", json!({"time": time}))?;
            emit(cli, "seek_time", &r);
        } else if session.uses_scene_animation() {
            session.apply_scene_animation(0.0);
        }
    }
    finish_loaded_scene(cli, &mut session)?;
    if cli.no_render.unwrap_or(false) {
        // F3D loads the first file group and quits; so does igv, then prints the scene information.
        let stats = session.execute("stats", json!({}))?;
        emit(cli, "stats", &stats);
        if !cli.json {
            println!("{}", serde_json::to_string_pretty(&stats).unwrap_or_default());
        }
        return Ok(());
    }
    if let Some(script) = &cli.command_script {
        let text = std::fs::read_to_string(script)
            .map_err(|e| CommandError::new("io_error", format!("{}: {e}", script.display())))?;
        let r = session
            .run_script(&text)
            .map_err(|e| CommandError::new(e.code, format!("{}: {}", script.display(), e.message)))?;
        emit(cli, "command_script", &r);
        if !cli.json {
            // stdout carries the MCP protocol in --mcp mode, so printed values go to stderr there.
            for line in r["output"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                if cli.mcp {
                    eprintln!("{line}");
                } else {
                    println!("{line}");
                }
            }
        }
        if r["exit"] == true {
            return Ok(());
        }
    }
    if let Some(log_path) = &cli.interaction_test_play {
        let report = session.play_interaction_log(log_path)?;
        emit(cli, "interaction_test_play", &json!(report));
        if !cli.json {
            for line in &report.output {
                if cli.mcp {
                    eprintln!("{line}");
                } else {
                    println!("{line}");
                }
            }
        }
        if report.exit {
            return Ok(());
        }
    }

    if cli.mcp {
        return igv_agent::serve_stdio(&mut session).map_err(|e| CommandError::new("io_error", e.to_string()));
    }

    if cli.reference.is_some() || cli.output.is_some() {
        let r = if cli.reference.is_some() {
            output::check_reference(&mut session, cli)
        } else {
            output::write_output(&mut session, cli)
        };
        if cfg!(windows) {
            // `main` ends the process at once, so nothing needs freeing piece by piece.
            session.save_caches();
            std::mem::forget(session);
            LEAVE_NOW.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        return r;
    }

    Err(CommandError::new("no_window", "built without the window feature; use --output or --mcp"))
}

#[cfg(feature = "window")]
fn run_window(cli: &Cli, cfg: &config::Applied, session: Session) -> Result<(), CommandError> {
    let deferred = if let Some(script) = &cli.command_script {
        let text = std::fs::read_to_string(script)
            .map_err(|e| CommandError::new("io_error", format!("{}: {e}", script.display())))?;
        Some(igv_app::DeferredScript { name: script.display().to_string(), text })
    } else {
        None
    };
    let window_position = match &cli.position {
        Some(pos) => {
            let v = parse_list(pos, 2, "--position")?;
            Some([v[0].round() as i32, v[1].round() as i32])
        }
        None => None,
    };
    igv_app::configure(igv_app::AppConfig {
        max_size_mib: cli.max_size,
        screenshot_template: cli.screenshot_filename.clone(),
        bindings: cfg.bindings.clone(),
        animation_time: cli.animation_time,
        window_position,
        interaction_test_record: cli.interaction_test_record.clone(),
        interaction_test_play: cli.interaction_test_play.clone(),
    });
    igv_app::run_with_files(session, cli.files.clone(), deferred, |session, open| {
        if let Some(result) = open {
            emit(cli, "open", result);
        }
        finish_loaded_scene(cli, session)
    })
    .map_err(|e| CommandError::new("window_error", e))
}

/// Install the logger. `--verbose` sets the level; otherwise `RUST_LOG`, else warnings and errors. Without `RUST_LOG`
/// the logger lets everything through and the global `log` level does the filtering, so Shift + V can raise it later.
fn init_logging(verbose: Option<&str>) {
    let mut b = env_logger::Builder::new();
    b.target(env_logger::Target::Stderr);
    let level = match verbose {
        Some(v) => match igv_command::verbose::parse(v) {
            Some(l) => Some(l),
            None => {
                eprintln!("igv: warning: unrecognized verbose level '{v}', using warning");
                Some(log::LevelFilter::Warn)
            }
        },
        None if std::env::var_os("RUST_LOG").is_some() => None,
        None => Some(log::LevelFilter::Warn),
    };
    match level {
        Some(l) => {
            b.filter_level(log::LevelFilter::Trace);
            let _ = b.try_init();
            log::set_max_level(l);
        }
        None => {
            b.parse_default_env();
            let _ = b.try_init();
        }
    }
}

/// Normalise F3D-style CLI arguments before clap parses them:
/// - Bare `-y` / `--coloring-component` (not followed by an integer) becomes `--coloring-component=-2`.
/// - `-a <mode>` / `--anti-aliasing <mode>` and `-t <mode>` / `--tone-mapping <mode>` join space-separated known mode
///   or boolean tokens with `=`, while leaving a following filename (e.g. `igv -a model.glb`) as a positional input.
/// - Clustered short boolean/implicit flags such as `-gx`, `-vi`, or `-scy` are expanded so `require_equals` boolean
///   flags keep supporting short-flag clustering.
fn bare_component_args(args: impl IntoIterator<Item = std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    const BARE_SHORT: &[char] =
        &['g', 'x', 'e', 'z', 'n', 'm', 'u', 'q', 's', 'c', 'v', 'i', 'b', 'r', 'd', 'p', 't', 'a', 'y'];
    let is_aa_token = |s: &str| {
        matches!(s.to_ascii_lowercase().as_str(), "none" | "fxaa" | "ssaa" | "taa") || parse_f3d_bool(s).is_ok()
    };
    let is_tm_token =
        |s: &str| matches!(s.to_ascii_lowercase().as_str(), "none" | "aces" | "khronos") || parse_f3d_bool(s).is_ok();

    let args: Vec<std::ffi::OsString> = args.into_iter().collect();
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    let mut after_sep = false;
    while i < args.len() {
        let a = &args[i];
        if after_sep {
            out.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_sep = true;
            out.push(a.clone());
            i += 1;
            continue;
        }
        if a == "-y" || a == "--coloring-component" {
            let has_value = args.get(i + 1).and_then(|n| n.to_str()).is_some_and(|n| n.parse::<i32>().is_ok());
            if !has_value {
                out.push(format!("--coloring-component={}", -2).into());
                i += 1;
                continue;
            }
        } else if a == "-a" || a == "--anti-aliasing" {
            if let Some(next) = args.get(i + 1).and_then(|n| n.to_str()).filter(|n| is_aa_token(n)) {
                out.push(format!("--anti-aliasing={next}").into());
                i += 2;
                continue;
            }
        } else if a == "-t" || a == "--tone-mapping" {
            if let Some(next) = args.get(i + 1).and_then(|n| n.to_str()).filter(|n| is_tm_token(n)) {
                out.push(format!("--tone-mapping={next}").into());
                i += 2;
                continue;
            }
        } else if let Some(s) = a.to_str()
            && s.starts_with('-')
            && !s.starts_with("--")
            && s.len() >= 3
            && !s.contains('=')
            && s[1..].chars().all(|c| BARE_SHORT.contains(&c))
        {
            let chars: Vec<char> = s[1..].chars().collect();
            for (k, ch) in chars.iter().enumerate() {
                let is_last = k + 1 == chars.len();
                if *ch == 'y' {
                    let has_value =
                        is_last && args.get(i + 1).and_then(|n| n.to_str()).is_some_and(|n| n.parse::<i32>().is_ok());
                    if has_value {
                        out.push("-y".into());
                    } else {
                        out.push(format!("--coloring-component={}", -2).into());
                    }
                } else {
                    out.push(format!("-{ch}").into());
                }
            }
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

/// Set once a picture is finished: only the process itself is left to end.
static LEAVE_NOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// End the process without unloading the graphics driver, which takes longer than drawing a small model. Windows
/// frees the memory, the device and the threads itself. Files are written and closed by then.
#[cfg(windows)]
fn leave_now(code: u32) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn TerminateProcess(process: isize, code: u32) -> i32;
    }
    use std::io::Write;
    let _ = std::io::stdout().flush();
    // SAFETY: plain FFI on this process's own pseudo-handle.
    unsafe { TerminateProcess(GetCurrentProcess(), code) };
}

fn main() -> ExitCode {
    let code = real_main();
    #[cfg(windows)]
    if LEAVE_NOW.load(std::sync::atomic::Ordering::Relaxed) {
        leave_now(u32::from(code != ExitCode::SUCCESS));
    }
    code
}

fn real_main() -> ExitCode {
    let mut cli = Cli::parse_from(bare_component_args(std::env::args_os()));
    // Stdin model (`-`) and configuration files; the guard removes the spooled stdin file at exit.
    let (cfg, _stdin_guard) = match pipe::prepare(&mut cli) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("igv: error: {e}");
            return ExitCode::FAILURE;
        }
    };
    init_logging(cli.verbose.as_deref());
    match run(&cli, &cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if cli.json {
                println!("{}", json!({"error": e}));
            } else {
                eprintln!("igv: error: {e}");
            }
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cli(args: &[&str]) -> Cli {
        let mut v = vec!["igv"];
        v.extend_from_slice(args);
        Cli::try_parse_from(v).unwrap()
    }

    #[test]
    fn app_options_parse() {
        let c = cli(&["--list-bindings"]);
        assert!(c.list_bindings);
        assert_eq!(cli(&["--verbose"]).verbose.as_deref(), Some("debug"), "a bare flag means debug");
        assert_eq!(cli(&["--verbose=quiet", "a.stl"]).verbose.as_deref(), Some("quiet"));
        assert_eq!(cli(&[]).verbose, None);
        let c = cli(&["--no-background", "--no-render", "--max-size=2.5", "a.stl"]);
        assert_eq!(c.no_background, Some(true));
        assert_eq!(c.no_render, Some(true));
        assert_eq!(c.max_size, Some(2.5));
        assert_eq!(cli(&["--max-size", "-1"]).max_size, Some(-1.0));
        assert!(Cli::try_parse_from(["igv", "--max-size=big"]).is_err());
    }

    #[test]
    fn normal_glyph_options_reach_the_session() {
        let p = options_patch(&cli(&["--normal-glyphs", "--normal-glyphs-scale=2.5"])).unwrap();
        assert_eq!(p["normal_glyphs"], json!(true));
        assert_eq!(p["normal_glyphs_scale"], json!(2.5));
        assert!(options_patch(&cli(&[])).unwrap().get("normal_glyphs").is_none());
        let mut s = Session::new(Arc::new(igv_load::ConverterLoader::new()));
        s.scene.add_mesh(
            igv_scene::MeshData {
                name: "tri".into(),
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                indices: vec![0, 1, 2],
                ..Default::default()
            },
            None,
        );
        add_normal_glyphs(&mut s).unwrap();
        assert_eq!(s.scene.meshes.len(), 1, "off by default");
        s.execute("set", json!({"option": "model.normal_glyphs.enable", "value": "true"})).unwrap();
        s.execute("set", json!({"option": "normal_glyphs_scale", "value": "2"})).unwrap();
        add_normal_glyphs(&mut s).unwrap();
        assert_eq!(s.scene.meshes.len(), 2);
        assert_eq!(s.scene.meshes[1].name, "tri normals");
    }

    #[test]
    fn material_override_options_reach_the_options_patch() {
        let c = cli(&[
            "--texture-base-color=b.png",
            "--texture-material=orm.png",
            "--texture-emissive=e.png",
            "--texture-normal=n.png",
            "--texture-matcap=m.png",
            "--emissive-factor=1,0.5,0",
            "--normal-scale=0.5",
            "--base-ior=1.8",
            "--checkerboard",
            "--backface-type=Hidden",
        ]);
        let p = options_patch(&c).unwrap();
        assert_eq!(p["texture_base_color"], json!("b.png"));
        assert_eq!(p["texture_material"], json!("orm.png"));
        assert_eq!(p["texture_emissive"], json!("e.png"));
        assert_eq!(p["texture_normal"], json!("n.png"));
        assert_eq!(p["texture_matcap"], json!("m.png"));
        assert_eq!(p["emissive_factor"], json!([1.0, 0.5, 0.0]), "a factor, not an sRGB colour");
        assert_eq!(p["normal_scale"], json!(0.5));
        assert!((p["base_ior"].as_f64().unwrap() - 1.8).abs() < 1e-6);
        assert_eq!(p["checkerboard"], json!(true));
        assert_eq!(p["backface_type"], json!("hidden"));
        // The patch is accepted by RenderOptions.
        let mut o = igv_scene::RenderOptions::default();
        o.apply_json(&p).unwrap();
        assert_eq!(o.texture_matcap.as_deref(), Some("m.png"));
        assert_eq!(o.emissive_factor, Some([1.0, 0.5, 0.0]));
        assert_eq!(o.backface_type, Some(igv_scene::BackfaceType::Hidden));
        assert!(o.checkerboard);
        // Absent flags leave the defaults.
        let d = options_patch(&cli(&[])).unwrap();
        for k in ["texture_base_color", "emissive_factor", "normal_scale", "base_ior", "checkerboard", "backface_type"]
        {
            assert!(d.get(k).is_none(), "{k}");
        }
        assert!(options_patch(&cli(&["--backface-type=sideways"])).is_err());
        assert!(options_patch(&cli(&["--base-ior=3"])).is_err());
        assert!(options_patch(&cli(&["--base-ior=0.5"])).is_err());
        assert!(options_patch(&cli(&["--emissive-factor=1,2"])).is_err());
    }

    #[test]
    fn grid_and_overlay_options_reach_the_options_patch() {
        let c = cli(&[
            "--grid",
            "--grid-unit=2.5",
            "--grid-subdivisions=4",
            "--grid-color=1,0,0",
            "--grid-absolute",
            "--grid-reflection=0.4",
            "--axes-grid",
            "-z",
            "-n",
            "-m",
            "--hdri-filename",
            "--notifications",
            "--loading-progress",
            "--dpi-aware",
            "--font-file=f.ttf",
            "--font-scale=1.5",
            "--font-color=1,0.5,0",
            "--backdrop-color=0,0,1",
            "--backdrop-opacity=0.25",
        ]);
        let p = options_patch(&c).unwrap();
        assert_eq!(p["grid_unit"], json!(2.5));
        assert_eq!(p["grid_subdivisions"], json!(4));
        assert_eq!(p["grid_color"], json!([1.0, 0.0, 0.0]));
        assert_eq!(p["axes_grid"], json!(true));
        assert!((p["grid_reflection"].as_f64().unwrap() - 0.4).abs() < 1e-6);
        assert!(options_patch(&cli(&["--grid-reflection=-1"])).is_err());
        assert_eq!(options_patch(&cli(&["--grid-reflection=3"])).unwrap()["grid_reflection"], json!(1.0));
        for k in [
            "grid_absolute",
            "fps",
            "filename",
            "metadata",
            "hdri_filename",
            "notifications",
            "loader_progress",
            "dpi_aware",
        ] {
            assert_eq!(p[k], json!(true), "{k}");
        }
        assert_eq!(p["font_file"], json!("f.ttf"));
        assert_eq!(p["font_scale"], json!(1.5));
        assert_eq!(p["font_color"], json!([1.0, 0.5, 0.0]), "overlay colours stay sRGB");
        assert_eq!(p["backdrop_opacity"], json!(0.25));
        // The patch is accepted by RenderOptions.
        let mut o = igv_scene::RenderOptions::default();
        o.apply_json(&p).unwrap();
        assert_eq!(o.grid_unit, Some(2.5));
        assert!(o.fps && o.filename && o.notifications);
        // Defaults do not appear unless asked for.
        let p = options_patch(&cli(&[])).unwrap();
        assert!(p.get("grid_unit").is_none() && p.get("fps").is_none());
        for bad in ["--grid-unit=0", "--font-scale=-1", "--backdrop-opacity=2", "--grid-color=1,2"] {
            assert!(options_patch(&cli(&[bad])).is_err(), "{bad}");
        }
    }

    #[test]
    fn flow_flags_become_options() {
        let p = options_patch(&cli(&[
            "--flow-animation",
            "--flow-time=-1.5",
            "--flow-speed",
            "2",
            "--flow-spacing=0.25",
            "--flow-dash=0.5",
            "--flow-array=arc length",
        ]))
        .unwrap();
        let mut o = igv_scene::RenderOptions::default();
        o.apply_json(&p).unwrap();
        assert!(o.flow_animation);
        assert_eq!((o.flow_time, o.flow_speed, o.flow_spacing, o.flow_dash), (-1.5, 2.0, Some(0.25), 0.5));
        assert_eq!(o.flow_arrays(), vec!["arc length"]);
        assert!(options_patch(&cli(&[])).unwrap().get("flow_animation").is_none());
        for bad in ["--flow-spacing=0", "--flow-dash=1.5", "--flow-dash=0"] {
            assert!(options_patch(&cli(&[bad])).is_err(), "{bad}");
        }
    }

    #[test]
    fn max_size_skips_big_files() {
        let dir = std::env::temp_dir().join(format!("igv-maxsize-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("two_mib.bin");
        std::fs::write(&f, vec![0u8; 2 * 1_048_576]).unwrap();
        assert!(within_max_size(&f, None));
        assert!(within_max_size(&f, Some(-1.0)), "negative means unlimited");
        assert!(within_max_size(&f, Some(2.0)), "equal to the limit is allowed");
        assert!(!within_max_size(&f, Some(1.5)));
        assert!(!within_max_size(&f, Some(0.0)));
        assert!(within_max_size(std::path::Path::new("does-not-exist"), Some(1.0)), "the loader reports it");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn help_lists_every_application_option() {
        use clap::CommandFactory;
        let help = Cli::command().render_long_help().to_string();
        for opt in [
            "--output",
            "--no-background",
            "--help",
            "--version",
            "--list-formats",
            "--list-bindings",
            "--config",
            "--no-config",
            "--no-render",
            "--max-size",
            "--screenshot-filename",
            "--verbose",
            "--loading-progress",
            "--command-script",
            "--define",
            "--reset",
            "--fps",
            "--filename",
            "--metadata",
            "--hdri-filename",
            "--notifications",
            "--font-file",
            "--font-scale",
            "--font-color",
            "--backdrop-color",
            "--backdrop-opacity",
            "--dpi-aware",
            "--grid-unit",
            "--grid-subdivisions",
            "--grid-color",
            "--grid-absolute",
            "--animation-autoplay",
            "--animation-speed-factor",
            "--animation-time",
            "--frame-rate",
            "--coloring-range-mode",
        ] {
            assert!(help.contains(opt), "--help does not mention {opt}");
        }
    }

    #[test]
    fn animation_flags_become_playback_commands() {
        let c = cli(&[
            "--animation-autoplay",
            "--animation-indices=0,2",
            "--animation-speed-factor=-2",
            "--frame-rate",
            "12",
            "--animation-time=1.5",
            "--coloring-range-mode=per-snapshot",
        ]);
        assert_eq!(c.animation_time, Some(1.5));
        assert_eq!(options_patch(&c).unwrap()["animation_indices"], json!([0, 2]));
        assert_eq!(options_patch(&cli(&["--animation-indices=-1"])).unwrap()["animation_indices"], json!([-1]));
        assert_eq!(options_patch(&cli(&["--animation-indices=none"])).unwrap()["animation_indices"], json!([]));
        assert!(options_patch(&cli(&["--animation-indices=bad"])).is_err());
        let cmds = time_commands(&c).unwrap();
        assert_eq!(cmds[0], ("set_animation", json!({"playing": true, "speed": -2.0, "frame_rate": 12.0})));
        assert_eq!(cmds[1], ("coloring_range", json!({"mode": "per_snapshot"})));
        assert!(time_commands(&cli(&[])).unwrap().is_empty());
        assert_eq!(time_commands(&cli(&["--frame-rate=0"])).unwrap_err().code, "invalid_params");
        assert_eq!(time_commands(&cli(&["--coloring-range-mode=all"])).unwrap_err().code, "invalid_params");

        // The commands reach a session: union mode, then a fixed range from --coloring-range.
        let mut s = Session::new(Arc::new(igv_load::ConverterLoader::new()));
        for (name, params) in time_commands(&c).unwrap() {
            s.execute(name, params).unwrap();
        }
        assert!(s.playback.playing && !s.playback.backward && s.playback.speed == -2.0);
        assert_eq!(s.playback.frame_rate, 12.0);
        let union = cli(&["--coloring-range-mode", "union"]);
        for (name, params) in time_commands(&union).unwrap() {
            s.execute(name, params).unwrap();
        }
        assert_eq!(s.execute("coloring_range", json!({})).unwrap()["mode"], "union");
        let fixed = cli(&["--coloring-range=0,5", "--coloring-range-mode=fixed"]);
        s.execute("set_options", json!({"options": options_patch(&fixed).unwrap()})).unwrap();
        for (name, params) in time_commands(&fixed).unwrap() {
            s.execute(name, params).unwrap();
        }
        assert_eq!(s.execute("coloring_range", json!({})).unwrap()["range"], json!([0.0, 5.0]));
    }

    fn norm(a: &[&str]) -> Vec<String> {
        bare_component_args(a.iter().map(std::ffi::OsString::from))
            .into_iter()
            .map(|s| s.to_string_lossy().into())
            .collect()
    }

    #[test]
    fn bare_component_flag_means_direct_scalars() {
        assert_eq!(norm(&["igv", "-y", "model.vtp"]), ["igv", "--coloring-component=-2", "model.vtp"]);
        assert_eq!(norm(&["igv", "-s", "--coloring-component"]), ["igv", "-s", "--coloring-component=-2"]);
        // A value (also a negative one) is left alone, and so is the `=` form.
        assert_eq!(norm(&["igv", "-y", "1", "m.vtp"]), ["igv", "-y", "1", "m.vtp"]);
        assert_eq!(norm(&["igv", "-y", "-1", "m.vtp"]), ["igv", "-y", "-1", "m.vtp"]);
        assert_eq!(norm(&["igv", "--coloring-component=2"]), ["igv", "--coloring-component=2"]);
    }

    #[test]
    fn coloring_flags_parse() {
        let cli = Cli::try_parse_from(bare_component_args(
            ["igv", "-s", "-c", "-y", "m.vtp"].iter().map(std::ffi::OsString::from),
        ))
        .unwrap();
        assert_eq!(cli.scalar_coloring, Some(true));
        assert_eq!(cli.coloring_by_cells, Some(true));
        assert_eq!(cli.coloring_component, Some(-2));
        let cli = Cli::try_parse_from(["igv", "--coloring-by-cells", "--coloring-component=1", "m.vtp"]).unwrap();
        assert_eq!(cli.coloring_by_cells, Some(true));
        assert_eq!(cli.coloring_component, Some(1));
    }

    #[test]
    fn volume_flags_parse() {
        let p =
            options_patch(&cli(&["-v", "-i", "--volume-opacity-map=-1,0,0.5,1", "--volume-resolution=64"])).unwrap();
        assert_eq!(p["volume"], true);
        assert_eq!(p["volume_inverse"], true);
        assert_eq!(p["volume_opacity_map"], serde_json::json!([-1.0, 0.0, 0.5, 1.0]));
        assert_eq!(p["volume_resolution"], 64);
        let p = options_patch(&cli(&["--volume-opacity-file", "ramp.png"])).unwrap();
        assert_eq!(p["volume_opacity_file"], "ramp.png");
        assert!(p.get("volume").is_none());
        assert!(options_patch(&cli(&["--volume-opacity-map=0,a"])).is_err());
        assert!(options_patch(&cli(&["--volume-resolution=4"])).is_err());
    }

    #[test]
    fn m5_m7_flags_parse() {
        let c = cli(&[
            "--x-color=f3d_red",
            "--y-color=#00ff00",
            "--z-color=0,0,1",
            "--scene-hierarchy",
            "--position=100,200",
            "--unlit",
            "--textures-transform=scale:2;translation:0.5,0",
            "--display-depth",
            "-u",
            "--blur-coc=15",
            "--hdri-rotation=90",
            "-p=stochastic",
        ]);
        assert_eq!(c.position.as_deref(), Some("100,200"));
        let p = options_patch(&c).unwrap();
        assert!(p["x_color"].is_array() && p["y_color"].is_array() && p["z_color"].is_array());
        assert_eq!(p["scene_hierarchy"], true);
        assert_eq!(p["unlit"], true);
        assert_eq!(p["textures_transform"], json!([[2.0, 0.0, 0.5], [0.0, 2.0, 0.0]]));
        assert_eq!(p["display_depth"], true);
        assert_eq!(p["blur_background"], true);
        assert_eq!(p["blur_coc"], 15.0);
        assert_eq!(p["hdri_rotation"], 90.0);
        assert_eq!(p["blending"], "stochastic");
        // Bare -p means ddp; --unlit=false forces lit.
        let p2 = options_patch(&cli(&["-p", "--unlit=false"])).unwrap();
        assert_eq!(p2["blending"], "ddp");
        assert_eq!(p2["unlit"], false);
        assert!(options_patch(&cli(&["--blending=nope"])).is_err());
        assert!(options_patch(&cli(&["--textures-transform=bad"])).is_err());
        // TAA, animation progress, and interaction test flags.
        let c3 = cli(&[
            "-a=taa",
            "--animation-progress",
            "--interaction-test-record=rec.log",
            "--interaction-test-play=play.log",
        ]);
        let p3 = options_patch(&c3).unwrap();
        assert_eq!(p3["anti_aliasing"], "taa");
        assert_eq!(p3["animation_progress"], true);
        assert_eq!(c3.interaction_test_record.as_deref(), Some(std::path::Path::new("rec.log")));
        assert_eq!(c3.interaction_test_play.as_deref(), Some(std::path::Path::new("play.log")));
    }

    #[test]
    fn f3d_boolean_flag_syntax_and_config_override() {
        let parse_norm = |args: &[&str]| {
            let mut v = vec!["igv"];
            v.extend_from_slice(args);
            Cli::try_parse_from(bare_component_args(v.into_iter().map(std::ffi::OsString::from))).unwrap()
        };

        // Explicit boolean values (=true/false/1/0/yes/no/on/off, case-insensitive) and F3D vs_f3d invocation.
        let c = parse_norm(&[
            "--grid=FALSE",
            "--axis=0",
            "--edges=no",
            "--armature=true",
            "--shadows=off",
            "--hdri-ambient=true",
            "--hdri-skybox=1",
            "--ambient-occlusion=yes",
            "--deterministic=on",
            "--tone-mapping=true",
            "--anti-aliasing=false",
            "--blending=false",
            "--point-sprites=false",
            "--scalar-coloring=false",
            "--camera-orthographic=false",
            "--animation-autoplay=false",
            "model.glb",
        ]);
        assert_eq!(c.files, vec![PathBuf::from("model.glb")]);
        let p = options_patch(&c).unwrap();
        assert_eq!(p["grid"], false);
        assert_eq!(p["axes"], false);
        assert_eq!(p["edges"], false);
        assert_eq!(p["armature"], true);
        assert_eq!(p["shadows"], false);
        assert_eq!(p["hdri_ambient"], true);
        assert_eq!(p["hdri_skybox"], true);
        assert_eq!(p["ambient_occlusion"], true);
        assert_eq!(p["deterministic"], true);
        assert_eq!(p["tone_mapping"], "khronos");
        assert_eq!(p["anti_aliasing"], "none");
        assert_eq!(p["blending"], "none");
        assert_eq!(p["point_sprites"], "none");
        assert_eq!(p["scalar_coloring"], Value::Null);
        assert_eq!(camera_patch(&c).unwrap().unwrap()["orthographic"], false);
        assert_eq!(time_commands(&c).unwrap()[0], ("set_animation", json!({"playing": false})));

        // Mode flags also accept `=true` and space-separated known modes without eating following filenames.
        let m_true = parse_norm(&[
            "--tone-mapping=false",
            "--anti-aliasing=true",
            "--blending=true",
            "--point-sprites=true",
            "a.glb",
        ]);
        let pm = options_patch(&m_true).unwrap();
        assert_eq!(pm["tone_mapping"], "none");
        assert_eq!(pm["anti_aliasing"], "fxaa");
        assert_eq!(pm["blending"], "ddp");
        assert_eq!(pm["point_sprites"], "sphere");
        assert_eq!(m_true.files, vec![PathBuf::from("a.glb")]);

        let bare_aa_tm = parse_norm(&["-a", "a.glb"]);
        assert_eq!(options_patch(&bare_aa_tm).unwrap()["anti_aliasing"], "fxaa");
        assert_eq!(bare_aa_tm.files, vec![PathBuf::from("a.glb")]);
        let spaced_aa = parse_norm(&["-a", "taa", "a.glb"]);
        assert_eq!(options_patch(&spaced_aa).unwrap()["anti_aliasing"], "taa");
        assert_eq!(spaced_aa.files, vec![PathBuf::from("a.glb")]);

        // Short-flag clustering keeps working (`-gx`, `-scy`, `-rd`).
        let clustered = parse_norm(&["-gx", "-scy", "-rd", "m.vtp"]);
        assert_eq!(clustered.grid, Some(true));
        assert_eq!(clustered.axis, Some(true));
        assert_eq!(clustered.scalar_coloring, Some(true));
        assert_eq!(clustered.coloring_by_cells, Some(true));
        assert_eq!(clustered.coloring_component, Some(-2));
        assert_eq!(clustered.raytracing, Some(true));
        assert_eq!(clustered.raytracing_denoise, Some(true));
        assert_eq!(clustered.files, vec![PathBuf::from("m.vtp")]);

        // F3D `--opt value` pitfall: `--grid false model.glb` treats `false` as a file, not a value for `--grid`.
        let pitfall = parse_norm(&["--grid", "false", "model.glb"]);
        assert_eq!(pitfall.grid, Some(true));
        assert_eq!(pitfall.files, vec![PathBuf::from("false"), PathBuf::from("model.glb")]);

        // Invalid boolean value fails parsing cleanly.
        assert!(Cli::try_parse_from(["igv", "--grid=maybe"]).is_err());

        // Full precedence: config < CLI `--flag=false` < `!` imperative config.
        let blocks = config::parse_blocks(
            r#"[{"options": {"grid": true, "axis": true, "no-background": true, "coloring-mode": "scivis", "!edges": true}}]"#,
            "test",
        )
        .unwrap();
        let resolved = config::resolve(&blocks, &["part.vtu".to_string()]);
        let mut c = parse_norm(&[
            "--grid=false",
            "--axis=0",
            "--no-background=false",
            "--scalar-coloring=false",
            "--edges=false",
            "part.vtu",
        ]);
        let applied = config::apply_to_cli(&mut c, &resolved);
        assert_eq!(c.no_background, Some(false), "CLI --no-background=false beats config");

        let mut session = Session::new(Arc::new(igv_load::ConverterLoader::new()));
        config::run_sets(&mut session, &applied.pre);
        assert!(session.options.grid && session.options.axes && session.options.scalar_coloring.is_some());
        let patch = options_patch(&c).unwrap();
        session.execute("set_options", json!({"options": patch})).unwrap();
        config::run_sets(&mut session, &applied.post);
        assert!(!session.options.grid, "CLI --grid=false overrides config grid: true");
        assert!(!session.options.axes, "CLI --axis=0 overrides config axis: true");
        assert!(session.options.scalar_coloring.is_none(), "CLI --scalar-coloring=false overrides scivis");
        assert!(session.options.edges, "imperative !edges: true still overrides CLI --edges=false");
    }
}
