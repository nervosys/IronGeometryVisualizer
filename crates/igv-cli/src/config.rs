//! Configuration files (F3D `06-CONFIGURATION_FILE.md`).
//!
//! A config is a JSON array of blocks `{"match", "match-type", "options", "bindings"}`. `match-type` is `regex`
//! (default; the whole path must match, case-insensitively), `glob` (`*`, `?`, `[..]`, `{a,b}`, `**`) or `exact`.
//! Blocks that match a loaded file are merged in order, so later blocks and later files override earlier ones.
//!
//! Precedence: built-in defaults < config < command line (< `!`-prefixed imperative config options).
//!
//! Locations (`config.json` and the directory `config.d`, read in this order, later overriding earlier):
//! 1. igv's embedded defaults (`configs/config.d/10_igv_formats.json`, mirrors F3D's per-format rules);
//! 2. next to the binary: `<exe dir>/configs`, `<exe dir>/share/igv/configs`;
//! 3. system: `/etc/igv`, `/usr/share/igv/configs` (Unix);
//! 4. the user: `%APPDATA%\igv`, `$XDG_CONFIG_HOME/igv` (or `~/.config/igv`), `~/Library/Application Support/igv`.
//!
//! F3D's own config directories are NOT read by default: its `05_all.json` switches on the grid, axes, filename
//! and other overlays and sets plugin options, which would change igv's defaults. `--config=f3d` reads them
//! (install dir `share/f3d/configs` and the per-user directory) for people who want F3D's setup unchanged.
//! `--config=<path>` reads one file or directory; `--config=<stem>` looks `<stem>.json` / `<stem>.d` up in the
//! locations above; `--no-config` turns everything off, the embedded defaults included.

use crate::Cli;
use igv_command::{CommandError, Session};
use regex::RegexBuilder;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// igv's per-format defaults, mirroring F3D's `10_*.json` rules that igv can honour.
const EMBEDDED_DEFAULTS: &str = include_str!("../configs/config.d/10_igv_formats.json");
/// igv's built-in thumbnail profile (`--config=thumbnail`, mirroring F3D's `thumbnail.d`).
const EMBEDDED_THUMBNAIL: &str = include_str!("../configs/thumbnail.d/10_igv_thumbnail.json");

/// Options that cannot be set from a config file (F3D).
const NOT_IN_CONFIG: &[&str] = &[
    "help",
    "version",
    "list-readers",
    "list-rendering-backends",
    "scan-plugins",
    "config",
    "no-config",
    "define",
    "reset",
    "input",
    "list-bindings",
    "list-formats",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchType {
    Regex,
    Glob,
    Exact,
}

/// One config block.
#[derive(Debug, Clone)]
pub struct Block {
    pub source: String,
    pub match_type: MatchType,
    /// `None`: applies to every file.
    pub pattern: Option<String>,
    pub options: Vec<(String, Value)>,
    pub bindings: Vec<(String, Vec<String>)>,
}

/// Parse the JSON text of one config file.
pub fn parse_blocks(text: &str, source: &str) -> Result<Vec<Block>, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("{source}: {e}"))?;
    let arr = match v {
        Value::Array(a) => a,
        Value::Object(_) => vec![v],
        _ => return Err(format!("{source}: a config must be a JSON array of blocks")),
    };
    let mut out = Vec::new();
    for (i, b) in arr.iter().enumerate() {
        let Some(o) = b.as_object() else {
            return Err(format!("{source}: block {i} is not an object"));
        };
        let match_type = match o.get("match-type").and_then(Value::as_str).unwrap_or("regex") {
            "regex" => MatchType::Regex,
            "glob" => MatchType::Glob,
            "exact" => MatchType::Exact,
            other => return Err(format!("{source}: block {i}: unknown match-type '{other}'")),
        };
        let pattern = o.get("match").and_then(Value::as_str).map(str::to_string);
        let options = o
            .get("options")
            .and_then(Value::as_object)
            .map_or_else(Vec::new, |m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        let mut bindings = Vec::new();
        if let Some(m) = o.get("bindings").and_then(Value::as_object) {
            for (bind, cmds) in m {
                let list: Vec<String> = match cmds {
                    Value::String(s) => vec![s.clone()],
                    Value::Array(a) => a.iter().filter_map(|c| c.as_str().map(str::to_string)).collect(),
                    _ => {
                        return Err(format!("{source}: block {i}: binding '{bind}' must be a string or an array"));
                    }
                };
                bindings.push((bind.clone(), list));
            }
        }
        out.push(Block { source: source.to_string(), match_type, pattern, options, bindings });
    }
    Ok(out)
}

/// Translate a glob to a regular expression, as F3D's `globToRegex` with `/` as the separator. Without `**`,
/// `*` and `?` match any character; with it they stop at separators and `**` between separators matches any
/// number of directories.
pub fn glob_to_regex(glob: &str) -> Result<String, String> {
    let g: Vec<char> = glob.chars().collect();
    let globstars = {
        let (mut escaped, mut stars, mut found) = (false, 0, false);
        for &c in &g {
            if c == '\\' {
                escaped = !escaped;
                stars = 0;
                continue;
            }
            stars = if !escaped && c == '*' { stars + 1 } else { 0 };
            if stars >= 2 {
                found = true;
                break;
            }
            escaped = false;
        }
        found
    };
    let mut r = String::new();
    let (mut escaped, mut in_class) = (false, false);
    let mut alternations = 0usize;
    let mut i = 0;
    while i < g.len() {
        let c = g[i];
        match c {
            '*' => {
                if escaped || in_class {
                    r.push('*');
                } else {
                    let prev_ok = i == 0 || g[i - 1] == '/';
                    let mut stars = 1;
                    while i + 1 < g.len() && g[i + 1] == '*' {
                        stars += 1;
                        i += 1;
                    }
                    let next_ok = i + 1 >= g.len() || g[i + 1] == '/';
                    if globstars {
                        if stars > 1 && prev_ok && next_ok {
                            r.push_str("(?:[^/]*(?:/|$))*");
                            i += 1; // the separator that follows
                        } else {
                            r.push_str("[^/]*");
                        }
                    } else {
                        r.push_str(".*");
                    }
                }
                escaped = false;
            }
            '?' => {
                if escaped || in_class {
                    r.push('?');
                } else if globstars {
                    r.push_str("[^/]");
                } else {
                    r.push('.');
                }
                escaped = false;
            }
            '[' => {
                r.push('[');
                if !escaped && !in_class {
                    in_class = true;
                    if i + 1 < g.len() && (g[i + 1] == '!' || g[i + 1] == '^') {
                        r.push('^');
                        i += 1;
                    }
                }
                escaped = false;
            }
            ']' => {
                r.push(']');
                if !escaped {
                    in_class = false;
                }
                escaped = false;
            }
            '{' => {
                if !escaped && !in_class {
                    alternations += 1;
                    r.push_str("(?:");
                } else {
                    r.push_str("\\{");
                }
                escaped = false;
            }
            '}' => {
                if !escaped && !in_class && alternations > 0 {
                    alternations -= 1;
                    r.push(')');
                } else {
                    r.push_str("\\}");
                }
                escaped = false;
            }
            ',' => {
                if !escaped && !in_class && alternations > 0 {
                    r.push('|');
                } else {
                    r.push(',');
                }
                escaped = false;
            }
            '\\' => {
                r.push('\\');
                escaped = !escaped;
            }
            '.' | '(' | ')' | '+' | '|' | '^' | '$' => {
                if !in_class && !escaped {
                    r.push('\\');
                }
                r.push(c);
                escaped = false;
            }
            _ => {
                r.push(c);
                escaped = false;
            }
        }
        i += 1;
    }
    if escaped {
        return Err("escape at end of glob expression".into());
    }
    if in_class || alternations > 0 {
        return Err(format!("unmatched '{}' in glob expression", if in_class { ']' } else { '}' }));
    }
    Ok(r)
}

impl Block {
    /// Does this block apply to `path` (a full path; empty when no file is loaded)?
    pub fn matches(&self, path: &str) -> bool {
        let Some(pat) = &self.pattern else { return true };
        let slashed = path.replace('\\', "/");
        match self.match_type {
            MatchType::Exact => pat == path || *pat == slashed,
            MatchType::Glob => match glob_to_regex(pat) {
                Ok(re) => full_match(&re, &slashed),
                Err(e) => {
                    log::error!("config {}: glob pattern `{pat}`: {e}", self.source);
                    false
                }
            },
            MatchType::Regex => full_match(pat, path) || full_match(pat, &slashed),
        }
    }
}

fn full_match(re: &str, text: &str) -> bool {
    match RegexBuilder::new(&format!("^(?:{re})$")).case_insensitive(true).build() {
        Ok(r) => r.is_match(text),
        Err(e) => {
            log::error!("config: invalid pattern `{re}`: {e}");
            false
        }
    }
}

/// Options and bindings after merging every matching block for the given files.
#[derive(Debug, Default, PartialEq)]
pub struct Resolved {
    /// `(name, value, imperative)`; the last block to set a name wins.
    pub options: Vec<(String, Value, bool)>,
    /// `(normalised bind, commands)`; the last block to set a bind wins.
    pub bindings: Vec<(String, Vec<String>)>,
}

/// Merge the blocks that match any of `paths` (`[""]` when there is no file), in order.
pub fn resolve(blocks: &[Block], paths: &[String]) -> Resolved {
    let mut out = Resolved::default();
    let none = [String::new()];
    let paths = if paths.is_empty() { &none[..] } else { paths };
    for path in paths {
        for b in blocks.iter().filter(|b| b.matches(path)) {
            for (k, v) in &b.options {
                let (name, imperative) = match k.strip_prefix('!') {
                    Some(n) => (n.to_string(), true),
                    None => (k.clone(), false),
                };
                if NOT_IN_CONFIG.contains(&name.as_str()) {
                    log::warn!("config {}: option '{name}' cannot be set in a configuration file", b.source);
                    continue;
                }
                match out.options.iter_mut().find(|(n, _, _)| *n == name) {
                    Some(e) => *e = (name, v.clone(), imperative),
                    None => out.options.push((name, v.clone(), imperative)),
                }
            }
            for (bind, cmds) in &b.bindings {
                let norm = normalize_bind(bind);
                match out.bindings.iter_mut().find(|(n, _)| *n == norm) {
                    Some(e) => e.1 = cmds.clone(),
                    None => out.bindings.push((norm, cmds.clone())),
                }
            }
        }
    }
    out
}

/// `ctrl+shift+o` and `Shift+Ctrl+O` both become `Ctrl+Shift+O`; `None+I` and `I` become `I`.
pub fn normalize_bind(bind: &str) -> String {
    let parts: Vec<&str> = bind.split('+').map(str::trim).collect();
    let (mut ctrl, mut shift, mut any) = (false, false, false);
    let mut key_parts = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        match p.to_ascii_lowercase().as_str() {
            "ctrl" if !last => ctrl = true,
            "shift" if !last => shift = true,
            "any" if !last => any = true,
            "none" if !last => {}
            _ => key_parts.push(*p),
        }
    }
    let mut key = key_parts.join("+");
    if key.chars().count() == 1 {
        key = key.to_ascii_uppercase();
    }
    let mut s = String::new();
    if any {
        s += "Any+";
    }
    if ctrl {
        s += "Ctrl+";
    }
    if shift {
        s += "Shift+";
    }
    s + &key
}

// ---------------------------------------------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------------------------------------------

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Directories searched for `<stem>.json` / `<stem>.d`, lowest priority first.
pub fn igv_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(exe) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        v.push(exe.join("configs"));
        v.push(exe.join("share").join("igv").join("configs"));
    }
    if cfg!(windows) {
        v.extend(env_path("APPDATA").map(|d| d.join("igv")));
    } else if cfg!(target_os = "macos") {
        v.push(PathBuf::from("/usr/local/etc/igv"));
        v.extend(env_path("HOME").map(|d| d.join("Library").join("Application Support").join("igv")));
    } else {
        v.push(PathBuf::from("/etc/igv"));
        v.push(PathBuf::from("/usr/share/igv/configs"));
        v.extend(
            env_path("XDG_CONFIG_HOME").or_else(|| env_path("HOME").map(|h| h.join(".config"))).map(|d| d.join("igv")),
        );
    }
    v
}

/// F3D's config directories (opt-in with `--config=f3d`), lowest priority first.
pub fn f3d_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if cfg!(windows) {
        for k in ["ProgramFiles", "ProgramW6432"] {
            if let Some(d) = env_path(k) {
                let p = d.join("F3D").join("share").join("f3d").join("configs");
                if !v.contains(&p) {
                    v.push(p);
                }
            }
        }
        v.extend(env_path("APPDATA").map(|d| d.join("f3d")));
    } else if cfg!(target_os = "macos") {
        v.push(PathBuf::from("/usr/local/etc/f3d"));
        v.extend(env_path("HOME").map(|d| d.join("Library").join("Application Support").join("f3d")));
    } else {
        v.push(PathBuf::from("/etc/f3d"));
        v.push(PathBuf::from("/usr/share/f3d/configs"));
        v.extend(
            env_path("XDG_CONFIG_HOME").or_else(|| env_path("HOME").map(|h| h.join(".config"))).map(|d| d.join("f3d")),
        );
    }
    v
}

/// The JSON files that make up `<stem>` in `dirs`: for each dir `<stem>.json`, then `<stem>.d/*.json` sorted by name.
pub fn files_for_stem(dirs: &[PathBuf], stem: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in dirs {
        let single = d.join(format!("{stem}.json"));
        if single.is_file() {
            out.push(single);
        }
        out.extend(json_files_in(&d.join(format!("{stem}.d"))));
    }
    out
}

/// `*.json` files directly inside `dir`, alphabetical.
pub fn json_files_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")))
        .collect();
    v.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()));
    v
}

/// Where the blocks come from.
#[derive(Debug, PartialEq)]
pub enum Source {
    None,
    /// Embedded defaults plus every file found for stem `config`.
    Default,
    /// `--config=f3d`.
    F3d,
    /// `--config=<existing file or directory>`.
    Path(PathBuf),
    /// `--config=<stem>`.
    Stem(String),
}

pub fn choose_source(config: Option<&str>, no_config: bool) -> Source {
    if no_config {
        return Source::None;
    }
    match config {
        None => Source::Default,
        Some("f3d") => Source::F3d,
        Some(c) => {
            let p = Path::new(c);
            let looks_like_path = c.contains(['/', '\\']) || p.exists() || c.ends_with(".json") || c.ends_with(".d");
            if looks_like_path { Source::Path(p.to_path_buf()) } else { Source::Stem(c.to_string()) }
        }
    }
}

/// Load the blocks for `source` (searching `igv` and `f3d` directories as given). Unreadable or invalid files
/// are reported on stderr and skipped, except an explicit `--config` path, which must exist.
pub fn load_blocks(source: &Source, igv: &[PathBuf], f3d: &[PathBuf]) -> Result<Vec<Block>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut blocks = Vec::new();
    match source {
        Source::None => return Ok(blocks),
        Source::Default => {
            blocks.extend(parse_blocks(EMBEDDED_DEFAULTS, "<embedded 10_igv_formats.json>")?);
            files = files_for_stem(igv, "config");
        }
        Source::F3d => files = files_for_stem(f3d, "config"),
        Source::Stem(s) => {
            if s.eq_ignore_ascii_case("thumbnail") {
                blocks.extend(parse_blocks(EMBEDDED_THUMBNAIL, "<embedded 10_igv_thumbnail.json>")?);
                files = files_for_stem(igv, s);
            } else {
                files = files_for_stem(igv, s);
                if files.is_empty() {
                    return Err(format!("--config: no '{s}.json' or '{s}.d' found in the configuration directories"));
                }
            }
        }
        Source::Path(p) => {
            if p.is_dir() {
                files = json_files_in(p);
            } else if p.is_file() {
                files.push(p.clone());
            } else {
                return Err(format!("--config: '{}' does not exist", p.display()));
            }
        }
    }
    let explicit = matches!(source, Source::Path(_) | Source::Stem(_));
    for f in files {
        let text = match std::fs::read_to_string(&f) {
            Ok(t) => t,
            Err(e) if explicit => return Err(format!("{}: {e}", f.display())),
            Err(e) => {
                eprintln!("igv: warning: cannot read config {}: {e}", f.display());
                continue;
            }
        };
        match parse_blocks(&text, &f.display().to_string()) {
            Ok(b) => {
                log::debug!("config file loaded: {}", f.display());
                blocks.extend(b);
            }
            Err(e) if explicit => return Err(e),
            Err(e) => eprintln!("igv: warning: ignoring config file: {e}"),
        }
    }
    Ok(blocks)
}

// ---------------------------------------------------------------------------------------------------------------
// Applying options
// ---------------------------------------------------------------------------------------------------------------

/// F3D CLI long option name to the libf3d option name `Session` `set` understands (or an igv key directly).
const NAMES: &[(&str, &str)] = &[
    ("loading-progress", "ui.loader_progress"),
    ("animation-progress", "ui.animation_progress"),
    ("axis", "ui.axis"),
    ("x-color", "ui.x_color"),
    ("y-color", "ui.y_color"),
    ("z-color", "ui.z_color"),
    ("fps", "ui.fps"),
    ("filename", "ui.filename"),
    ("metadata", "ui.metadata"),
    ("hdri-filename", "ui.hdri_filename"),
    ("scene-hierarchy", "ui.scene_hierarchy"),
    ("notifications", "ui.notifications.enable"),
    ("font-file", "ui.font_file"),
    ("font-scale", "ui.font_scale"),
    ("font-color", "ui.font_color"),
    ("backdrop-color", "ui.backdrop.color"),
    ("backdrop-opacity", "ui.backdrop.opacity"),
    ("dpi-aware", "ui.dpi_aware"),
    ("grid", "render.grid.enable"),
    ("grid-absolute", "render.grid.absolute"),
    ("grid-unit", "render.grid.unit"),
    ("grid-subdivisions", "render.grid.subdivisions"),
    ("grid-color", "render.grid.color"),
    ("grid-reflection", "render.grid.reflection"),
    ("axes-grid", "render.axes_grid"),
    ("edges", "render.show_edges"),
    ("normal-glyphs", "normal_glyphs"),
    ("normal-glyphs-scale", "normal_glyphs_scale"),
    ("point-sprites-size", "point_sprites_size"),
    ("point-sprites-absolute-size", "point_sprites_absolute_size"),
    ("point-size", "render.point_size"),
    ("light-intensity", "render.light.intensity"),
    ("camera-zoom-factor", "camera_zoom_factor"),
    ("camera-index", "scene.camera.index"),
    ("invert-zoom", "interactor.invert_zoom"),
    ("interaction-style", "interaction_style"),
    ("line-width", "render.line_width"),
    ("color", "model.color.rgb"),
    ("opacity", "model.color.opacity"),
    ("roughness", "model.material.roughness"),
    ("metallic", "model.material.metallic"),
    ("texture-base-color", "model.material.texture.base_color"),
    ("texture-material", "model.material.texture.material"),
    ("texture-emissive", "model.emissive.texture"),
    ("emissive-factor", "model.emissive.factor"),
    ("texture-normal", "model.normal.texture"),
    ("normal-scale", "model.normal.scale"),
    ("texture-matcap", "model.matcap.texture"),
    ("base-ior", "model.material.base_ior"),
    ("checkerboard", "model.checkerboard"),
    ("unlit", "model.unlit"),
    ("textures-transform", "model.textures_transform"),
    ("backface-type", "render.backface_type"),
    ("hdri-file", "render.hdri.file"),
    ("hdri-ambient", "render.hdri.ambient"),
    ("hdri-skybox", "render.background.skybox"),
    ("hdri-rotation", "hdri_rotation"),
    ("blur-background", "render.background.blur.enable"),
    ("blur-coc", "render.background.blur.coc"),
    ("display-depth", "render.effect.display_depth"),
    ("scalar-coloring", "model.scivis.enable"),
    ("coloring-component", "model.scivis.component"),
    ("coloring-by-cells", "model.scivis.cells"),
    ("coloring-range", "model.scivis.range"),
    ("coloring-scalar-bar", "ui.scalar_bar"),
    ("colormap", "model.scivis.colormap"),
    ("colormap-discretization", "model.scivis.discretization"),
    ("volume", "model.volume.enable"),
    ("volume-inverse", "model.volume.inverse"),
    ("volume-opacity-map", "model.scivis.opacity_map"),
    ("volume-opacity-file", "volume_opacity_file"),
    ("volume-resolution", "volume_resolution"),
    ("final-shader", "render.effect.final_shader"),
    ("raytracing", "render.raytracing.enable"),
    ("raytracing-samples", "render.raytracing.samples"),
    ("raytracing-denoise", "render.raytracing.denoise"),
    ("ambient-occlusion", "render.effect.ambient_occlusion"),
    ("shadows", "shadows"),
    ("flow-animation", "flow_animation"),
    ("flow-array", "flow_array"),
    ("flow-speed", "flow_speed"),
    ("flow-spacing", "flow_spacing"),
    ("flow-dash", "flow_dash"),
    ("flow-time", "flow_time"),
];

/// Text form of a config value: booleans and numbers as written, arrays joined with commas.
pub fn value_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().map(value_to_string).collect::<Vec<_>>().join(","),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn truthy(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// A `set` call: (option, text value).
pub type SetCall = (String, String);

/// What is left to do after config fields were folded into the [`Cli`].
#[derive(Debug, Default, PartialEq)]
pub struct Applied {
    /// `set` calls to run before the command-line options (so the command line wins).
    pub pre: Vec<SetCall>,
    /// Imperative (`!`) calls, run after everything else.
    pub post: Vec<SetCall>,
    /// `(bind, commands)` for the interactive window.
    pub bindings: Vec<(String, Vec<String>)>,
    /// Loaded configuration sources in order (reported by `print_config_info`).
    pub sources: Vec<String>,
}

fn put(slot: &mut Option<String>, v: String, force: bool) {
    if force || slot.is_none() {
        *slot = Some(v);
    }
}

/// Fold the resolved options into the command line (for fields that have no `set` equivalent or whose presence
/// matters, such as the camera and `--up`) and collect the `set` calls for the rest.
pub fn apply_to_cli(cli: &mut Cli, r: &Resolved) -> Applied {
    let mut a = Applied { bindings: r.bindings.clone(), ..Default::default() };
    let mut mode: Option<(String, bool)> = None;
    let mut array: Option<String> = None;
    for (name, value, force) in &r.options {
        let force = *force;
        let s = value_to_string(value);
        let push = |a: &mut Applied, opt: &str, val: String| {
            let call = (opt.to_string(), val);
            if force { a.post.push(call) } else { a.pre.push(call) }
        };
        match name.as_str() {
            "resolution" => put(&mut cli.resolution, s, force),
            "position" => put(&mut cli.position, s, force),
            "up" => put(&mut cli.up, s, force),
            "background-color" => put(&mut cli.background_color, s, force),
            "camera-position" => put(&mut cli.camera_position, s, force),
            "camera-direction" => put(&mut cli.camera_direction, s, force),
            "camera-focal-point" => put(&mut cli.camera_focal_point, s, force),
            "camera-view-up" => put(&mut cli.camera_view_up, s, force),
            "camera-view-angle" => {
                if let (Ok(v), true) = (s.parse::<f64>(), force || cli.camera_view_angle.is_none()) {
                    cli.camera_view_angle = Some(v);
                }
            }
            "camera-azimuth-angle" => {
                if let (Ok(v), true) = (s.parse::<f64>(), force || cli.camera_azimuth_angle.is_none()) {
                    cli.camera_azimuth_angle = Some(v);
                }
            }
            "camera-elevation-angle" => {
                if let (Ok(v), true) = (s.parse::<f64>(), force || cli.camera_elevation_angle.is_none()) {
                    cli.camera_elevation_angle = Some(v);
                }
            }
            "camera-orthographic" => match truthy(&s) {
                Some(true) => cli.camera_orthographic = true,
                Some(false) if force => cli.camera_orthographic = false,
                _ => {}
            },
            "output" => {
                if force || cli.output.is_none() {
                    cli.output = Some(PathBuf::from(s));
                }
            }
            "screenshot-filename" => put(&mut cli.screenshot_filename, s, force),
            "verbose" => put(&mut cli.verbose, s, force),
            "no-background" => match truthy(&s) {
                Some(true) => cli.no_background = true,
                Some(false) if force => cli.no_background = false,
                _ => {}
            },
            "no-render" => match truthy(&s) {
                Some(true) => cli.no_render = true,
                Some(false) if force => cli.no_render = false,
                _ => {}
            },
            "max-size" => {
                if let (Ok(v), true) = (s.parse::<f64>(), force || cli.max_size.is_none()) {
                    cli.max_size = Some(v);
                }
            }
            "multi-file-mode" => put(&mut cli.multi_file_mode, s, force),
            "multi-file-regex" => put(&mut cli.multi_file_regex, s, force),
            "recursive-dir-add" => match truthy(&s) {
                Some(true) => cli.recursive_dir_add = true,
                Some(false) if force => cli.recursive_dir_add = false,
                _ => {}
            },
            "remove-empty-file-groups" => match truthy(&s) {
                Some(true) => cli.remove_empty_file_groups = true,
                Some(false) if force => cli.remove_empty_file_groups = false,
                _ => {}
            },
            "reference" => {
                if force || cli.reference.is_none() {
                    cli.reference = Some(PathBuf::from(s));
                }
            }
            "reference-threshold" => {
                if let (Ok(v), true) = (s.parse::<f64>(), force || cli.reference_threshold.is_none()) {
                    cli.reference_threshold = Some(v);
                }
            }
            "force-reader" => put(&mut cli.force_reader, s, force),
            // As on the command line, a colormap file takes precedence over `colormap`.
            "colormap-file" => push(&mut a, "colormap", format!("file:{s}")),
            "coloring-mode" => mode = Some((s.to_ascii_lowercase(), force)),
            "coloring-array" => array = Some(s),
            "anti-aliasing" => {
                let v = match truthy(&s) {
                    Some(true) => "fxaa".to_string(),
                    Some(false) => "none".to_string(),
                    None => s.to_ascii_lowercase(),
                };
                push(&mut a, "anti_aliasing", v);
            }
            "blending" => {
                let v = match truthy(&s) {
                    Some(true) => "ddp".to_string(),
                    Some(false) => "none".to_string(),
                    None => s.to_ascii_lowercase(),
                };
                push(&mut a, "blending", v);
            }
            "tone-mapping" => {
                let v = match truthy(&s) {
                    Some(true) => "khronos".to_string(),
                    Some(false) => "none".to_string(),
                    None => s.to_ascii_lowercase(),
                };
                push(&mut a, "tone_mapping", v);
            }
            "point-sprites" => {
                let v = match truthy(&s) {
                    Some(true) => "sphere".to_string(),
                    Some(false) => "none".to_string(),
                    None => s.to_ascii_lowercase(),
                };
                push(&mut a, "point_sprites", v);
            }
            other => {
                if let Some((_, target)) = NAMES.iter().find(|(n, _)| *n == other) {
                    push(&mut a, target, s);
                } else if other.contains('.') {
                    // libf3d option syntax.
                    push(&mut a, other, s);
                } else {
                    log::debug!("config: option '{other}' has no igv equivalent, ignored");
                }
            }
        }
    }
    // F3D colouring: `scivis` colours by a data array, `direct` shows the file's own colours (igv's default).
    if let Some((m, force)) = mode {
        if m == "scivis" {
            let call = ("scalar_coloring".to_string(), array.unwrap_or_default());
            if force { a.post.push(call) } else { a.pre.push(call) }
        }
    }
    a
}

/// Run `set` calls. Options igv does not have are skipped quietly; bad values are reported.
pub fn run_sets(session: &mut Session, calls: &[SetCall]) {
    for (opt, val) in calls {
        match session.execute("set", json!({"option": opt, "value": val})) {
            Ok(_) => {}
            Err(CommandError { message, .. }) if message.starts_with("unknown option") => {
                log::debug!("config: {message}, ignored");
            }
            Err(e) => eprintln!("igv: warning: config option '{opt}={val}': {}", e.message),
        }
    }
}

/// Absolute form of a model path for matching (no `\\?\` prefix, no symlink resolution).
pub fn match_path(p: &Path) -> String {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().to_string()
}

/// Everything `main` does: choose the source from the command line, load, match against the input files, and
/// fold into `cli`.
pub fn load_and_apply(cli: &mut Cli) -> Result<Applied, String> {
    let source = choose_source(cli.config.as_deref(), cli.no_config);
    let blocks = load_blocks(&source, &igv_dirs(), &f3d_dirs())?;
    let mut sources = Vec::new();
    for b in &blocks {
        if !sources.contains(&b.source) {
            sources.push(b.source.clone());
        }
    }
    let paths: Vec<String> = cli.files.iter().map(|f| match_path(f)).collect();
    let resolved = resolve(&blocks, &paths);
    let mut applied = apply_to_cli(cli, &resolved);
    applied.sources = sources;
    Ok(applied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn globre(g: &str, text: &str) -> bool {
        full_match(&glob_to_regex(g).unwrap(), text)
    }

    #[test]
    fn glob_basics() {
        assert!(globre("*.txt", "file.txt"));
        assert!(globre("*.txt", "/a/b/file.txt"));
        assert!(!globre("*.txt", "file.txt.bak"));
        assert!(globre("*.{step,stp,iges}", "/m/part.STEP"));
        assert!(!globre("*.{step,stp,iges}", "/m/part.stl"));
        assert!(globre("*.usd{,a,c,z}", "x.usd"));
        assert!(globre("*.usd{,a,c,z}", "x.usdz"));
        assert!(globre("f?le.[ab]", "file.a"));
        assert!(!globre("f?le.[!ab]", "file.a"));
        assert!(globre("*vt?", "/x/y/a.vtp"));
    }

    #[test]
    fn glob_globstars() {
        assert!(globre("**/*gl{tf,b}", "/path/to/model.glb"));
        assert!(globre("**/*gl{tf,b}", "model.gltf"));
        assert!(globre("/data/**/*.stl", "/data/a/b/c.stl"));
        assert!(globre("/data/**/*.stl", "/data/c.stl"));
        // With a globstar present a single `*` stops at separators.
        assert!(!globre("/data/**/x/*.stl", "/data/a/x/y/c.stl"));
        assert!(!globre("*/**/*.stl", "a.stl"));
    }

    #[test]
    fn glob_errors() {
        assert!(glob_to_regex("abc\\").is_err());
        assert!(glob_to_regex("[abc").is_err());
        assert!(glob_to_regex("{a,b").is_err());
    }

    #[test]
    fn match_types() {
        let mk = |t: MatchType, p: &str| Block {
            source: "t".into(),
            match_type: t,
            pattern: Some(p.into()),
            options: vec![],
            bindings: vec![],
        };
        // Regex: whole string, case-insensitive, either path separator.
        assert!(mk(MatchType::Regex, ".*vt.").matches("C:\\m\\a.VTU"));
        assert!(!mk(MatchType::Regex, "vt.").matches("/m/a.vtu"));
        assert!(mk(MatchType::Regex, ".*gl(tf|b)").matches("/m/a.glb"));
        assert!(mk(MatchType::Regex, "C:/m/.*").matches("C:\\m\\a.glb"));
        assert!(mk(MatchType::Glob, "**/*gl{tf,b}").matches("C:\\m\\a.glb"));
        assert!(mk(MatchType::Exact, "/a/b.mhd").matches("/a/b.mhd"));
        assert!(!mk(MatchType::Exact, "/a/b.mhd").matches("/a/B.mhd"));
        // No pattern: every file, and no file at all.
        let all = Block { pattern: None, ..mk(MatchType::Regex, "") };
        assert!(all.matches("") && all.matches("/x.stl"));
        // An invalid regex never matches (and does not panic).
        assert!(!mk(MatchType::Regex, "(").matches("("));
    }

    const SAMPLE: &str = r#"[
      {"options": {"grid": true, "roughness": 0.2, "axis": true}},
      {"match": ".*vt.", "options": {"edges": true, "!axis": false}},
      {"match-type": "glob", "match": "**/*gl{tf,b}", "options": {"raytracing": true, "roughness": 0.9},
       "bindings": {"ctrl+shift+o": "toggle ui.filename", "Any+3": ["roll_camera -90", "render"]}},
      {"match": ".*glb", "bindings": {"Shift+Ctrl+O": "toggle render.grid.enable"}}
    ]"#;

    #[test]
    fn parse_and_resolve_in_order() {
        let blocks = parse_blocks(SAMPLE, "s").unwrap();
        assert_eq!(blocks.len(), 4);
        let r = resolve(&blocks, &["/m/a.glb".into()]);
        let get = |n: &str| r.options.iter().find(|(k, _, _)| k == n).cloned();
        assert_eq!(get("grid").unwrap().1, json!(true));
        assert_eq!(get("roughness").unwrap().1, json!(0.9), "later block overrides");
        assert_eq!(get("raytracing").unwrap().1, json!(true));
        assert!(get("edges").is_none());
        // Same bind in two blocks (different spellings): the later one wins.
        let o = r.bindings.iter().find(|(b, _)| b == "Ctrl+Shift+O").unwrap();
        assert_eq!(o.1, vec!["toggle render.grid.enable".to_string()]);
        let any = r.bindings.iter().find(|(b, _)| b == "Any+3").unwrap();
        assert_eq!(any.1.len(), 2);
        let r = resolve(&blocks, &["/m/a.vtu".into()]);
        let axis = r.options.iter().find(|(k, _, _)| k == "axis").unwrap();
        assert_eq!((&axis.1, axis.2), (&json!(false), true), "`!axis` is imperative and replaces `axis`");
    }

    #[test]
    fn restricted_options_are_dropped() {
        let b = parse_blocks(r#"[{"options": {"help": true, "config": "x", "grid": true}}]"#, "s").unwrap();
        let r = resolve(&b, &[]);
        assert_eq!(r.options.len(), 1);
    }

    #[test]
    fn bad_json_is_an_error() {
        assert!(parse_blocks("{", "s").is_err());
        assert!(parse_blocks("3", "s").is_err());
        assert!(parse_blocks(r#"[{"match-type": "fuzzy"}]"#, "s").is_err());
        assert!(parse_blocks(r#"[{"bindings": {"O": 3}}]"#, "s").is_err());
    }

    #[test]
    fn bind_normalisation() {
        assert_eq!(normalize_bind("ctrl+shift+o"), "Ctrl+Shift+O");
        assert_eq!(normalize_bind("Shift+Ctrl+O"), "Ctrl+Shift+O");
        assert_eq!(normalize_bind("None+I"), "I");
        assert_eq!(normalize_bind("Any+3"), "Any+3");
        assert_eq!(normalize_bind("Ctrl+Insert"), "Ctrl+Insert");
        assert_eq!(normalize_bind("Drop"), "Drop");
        assert_eq!(normalize_bind("None+Drop"), "Drop");
    }

    #[test]
    fn embedded_defaults_parse_and_match_f3d_rules() {
        let blocks = parse_blocks(EMBEDDED_DEFAULTS, "e").unwrap();
        let opts = |p: &str| resolve(&blocks, &[p.to_string()]).options;
        let has = |o: &[(String, Value, bool)], k: &str, v: Value| o.iter().any(|(n, x, _)| n == k && *x == v);
        for f in ["a.step", "a.STP", "a.igs", "a.brep", "a.FCStd"] {
            assert!(has(&opts(f), "coloring-mode", json!("direct")), "{f}");
        }
        assert!(has(&opts("c.ply"), "coloring-mode", json!("direct")));
        for f in ["a.vtp", "a.vtu"] {
            assert!(has(&opts(f), "coloring-mode", json!("scivis")), "{f}");
        }
        let o = opts("C:\\m\\x.3ds");
        assert!(has(&o, "up", json!("+Z")) && has(&o, "camera-direction", json!("-1,1,-0.5")));
        assert!(opts("a.glb").is_empty());
    }

    #[test]
    fn source_selection() {
        assert_eq!(choose_source(None, false), Source::Default);
        assert_eq!(choose_source(Some("x"), true), Source::None);
        assert_eq!(choose_source(Some("f3d"), false), Source::F3d);
        assert_eq!(choose_source(Some("thumbnail"), false), Source::Stem("thumbnail".into()));
        assert_eq!(choose_source(Some("a/b.json"), false), Source::Path("a/b.json".into()));
    }

    #[test]
    fn discovery_reads_json_then_d_alphabetically_with_overrides() {
        let root = std::env::temp_dir().join(format!("igv-cfg-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(a.join("config.d")).unwrap();
        std::fs::create_dir_all(b.join("config.d")).unwrap();
        std::fs::write(a.join("config.json"), r#"[{"options": {"line-width": 1}}]"#).unwrap();
        std::fs::write(a.join("config.d").join("20_b.json"), r#"[{"options": {"line-width": 2}}]"#).unwrap();
        std::fs::write(a.join("config.d").join("10_a.json"), r#"[{"options": {"line-width": 3, "grid": true}}]"#)
            .unwrap();
        std::fs::write(a.join("config.d").join("notes.txt"), "ignored").unwrap();
        std::fs::write(b.join("config.d").join("05_z.json"), r#"[{"options": {"line-width": 4}}]"#).unwrap();
        let files = files_for_stem(&[a.clone(), b.clone()], "config");
        let names: Vec<String> =
            files.iter().map(|f| f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/")).collect();
        assert_eq!(names, ["a/config.json", "a/config.d/10_a.json", "a/config.d/20_b.json", "b/config.d/05_z.json"]);
        let blocks = load_blocks(&Source::Default, &[a.clone(), b], &[]).unwrap();
        let r = resolve(&blocks, &[]);
        let lw = r.options.iter().find(|(k, _, _)| k == "line-width").unwrap();
        assert_eq!(lw.1, json!(4), "the last directory wins");
        assert!(r.options.iter().any(|(k, _, _)| k == "grid"));
        // --no-config reads nothing; a missing explicit path is an error; a stem must exist.
        assert!(load_blocks(&Source::None, std::slice::from_ref(&a), &[]).unwrap().is_empty());
        assert!(load_blocks(&Source::Path(root.join("missing.json")), &[], &[]).is_err());
        assert!(load_blocks(&Source::Stem("nothing".into()), std::slice::from_ref(&a), &[]).is_err());
        let one = load_blocks(&Source::Path(a.join("config.json")), &[], &[]).unwrap();
        assert_eq!(one.len(), 1, "an explicit path reads a single file and skips the embedded defaults");
        let dir = load_blocks(&Source::Path(a.join("config.d")), &[], &[]).unwrap();
        assert_eq!(dir.len(), 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn cli(args: &[&str]) -> Cli {
        let mut v = vec!["igv"];
        v.extend_from_slice(args);
        Cli::try_parse_from(v).unwrap()
    }

    fn resolved(json_text: &str, path: &str) -> Resolved {
        resolve(&parse_blocks(json_text, "t").unwrap(), &[path.to_string()])
    }

    #[test]
    fn app_and_overlay_options_from_config() {
        let r = resolved(
            r#"[{"options": {"verbose": "info", "no-background": true, "max-size": 3, "fps": true, "grid-unit": 2,
                 "font-scale": 1.5, "notifications": true}}]"#,
            "a.stl",
        );
        let mut c = cli(&["--max-size=7"]);
        let a = apply_to_cli(&mut c, &r);
        assert_eq!(c.verbose.as_deref(), Some("info"));
        assert!(c.no_background);
        assert_eq!(c.max_size, Some(7.0), "the command line wins");
        let has = |k: &str, v: &str| a.pre.iter().any(|(n, x)| n == k && x == v);
        assert!(has("ui.fps", "true") && has("render.grid.unit", "2"));
        assert!(has("ui.font_scale", "1.5") && has("ui.notifications.enable", "true"));
        let mut s = Session::new(std::sync::Arc::new(NoLoader));
        run_sets(&mut s, &a.pre);
        assert!(s.options.fps && s.options.notifications);
        assert_eq!((s.options.grid_unit, s.options.font_scale), (Some(2.0), 1.5));
    }

    #[test]
    fn command_line_beats_config_and_imperative_beats_command_line() {
        let r = resolved(
            r#"[{"options": {"up": "+Z", "camera-direction": "-1,1,-0.5", "background-color": "0.7,0.7,0.7",
                 "!camera-view-angle": 30, "camera-azimuth-angle": 5, "resolution": "640,480"}}]"#,
            "a.stl",
        );
        let mut c = cli(&["--up=+y", "--camera-view-angle=60", "--camera-azimuth-angle=9"]);
        apply_to_cli(&mut c, &r);
        assert_eq!(c.up.as_deref(), Some("+y"));
        assert_eq!(c.camera_direction.as_deref(), Some("-1,1,-0.5"));
        assert_eq!(c.background_color.as_deref(), Some("0.7,0.7,0.7"));
        assert_eq!(c.camera_view_angle, Some(30.0), "imperative overrides the command line");
        assert_eq!(c.camera_azimuth_angle, Some(9.0));
        assert_eq!(c.resolution.as_deref(), Some("640,480"));
        let mut c = cli(&["--resolution=10,10"]);
        apply_to_cli(&mut c, &r);
        assert_eq!(c.resolution.as_deref(), Some("10,10"));
    }

    #[test]
    fn options_become_set_calls() {
        let r = resolved(
            r#"[{"options": {"grid": true, "tone-mapping": false, "anti-aliasing": "ssaa", "point-sprites": true,
                 "!edges": true, "coloring-mode": "scivis", "coloring-array": "T", "load-plugins": "occt",
                 "render.line_width": 3, "color": "1, 0, 0", "coloring-range": [0, 1]}}]"#,
            "a.vtu",
        );
        let mut c = cli(&[]);
        let a = apply_to_cli(&mut c, &r);
        let pre = |o: &str| a.pre.iter().find(|(k, _)| k == o).map(|(_, v)| v.as_str());
        assert_eq!(pre("render.grid.enable"), Some("true"));
        assert_eq!(pre("tone_mapping"), Some("none"));
        assert_eq!(pre("anti_aliasing"), Some("ssaa"));
        assert_eq!(pre("point_sprites"), Some("sphere"));
        assert_eq!(pre("scalar_coloring"), Some("T"));
        assert_eq!(pre("render.line_width"), Some("3"));
        assert_eq!(pre("model.color.rgb"), Some("1, 0, 0"));
        assert_eq!(pre("model.scivis.range"), Some("0,1"));
        assert_eq!(a.post, vec![("render.show_edges".to_string(), "true".to_string())]);
        // `load-plugins` has no igv equivalent and is not forwarded.
        assert!(a.pre.iter().all(|(k, _)| k != "load-plugins"));
        // `direct` colouring is igv's default: nothing to set.
        let r = resolved(r#"[{"options": {"coloring-mode": "direct", "coloring-array": "color"}}]"#, "a.ply");
        let a = apply_to_cli(&mut cli(&[]), &r);
        assert!(a.pre.is_empty() && a.post.is_empty());
    }

    #[test]
    fn colormap_and_final_shader_keys_are_forwarded() {
        let r = resolved(
            r#"[{"options": {"colormap-file": "viridis", "colormap-discretization": 4,
                 "final-shader": "vec4 pixel(vec2 uv) { return vec4(uv, 0.0, 1.0); }"}}]"#,
            "a.vtu",
        );
        let a = apply_to_cli(&mut cli(&[]), &r);
        let pre = |o: &str| a.pre.iter().find(|(k, _)| k == o).map(|(_, v)| v.as_str());
        assert_eq!(pre("colormap"), Some("file:viridis"));
        assert_eq!(pre("model.scivis.discretization"), Some("4"));
        assert!(pre("render.effect.final_shader").is_some_and(|c| c.contains("pixel")));
    }

    struct NoLoader;
    impl igv_scene::Loader for NoLoader {
        fn load(&self, _: &Path) -> Result<igv_scene::Scene, igv_scene::LoadError> {
            Ok(igv_scene::Scene::new("t"))
        }
        fn formats(&self) -> Vec<igv_scene::FormatInfo> {
            Vec::new()
        }
    }

    #[test]
    fn set_calls_change_session_options() {
        let r = resolved(
            r#"[{"options": {"grid": true, "tone-mapping": false, "anti-aliasing": "none", "line-width": 4,
                 "color": "1,0,0", "coloring-mode": "scivis", "blending": "ddp", "no-such-option": 1}}]"#,
            "a.vtp",
        );
        let a = apply_to_cli(&mut cli(&[]), &r);
        let mut s = Session::new(std::sync::Arc::new(NoLoader));
        run_sets(&mut s, &a.pre);
        assert!(s.options.grid);
        assert_eq!(s.options.line_width, 4.0);
        assert_eq!(s.options.scalar_coloring.as_deref(), Some(""));
        assert_eq!(s.options.tone_mapping, igv_scene::ToneMapping::None);
        assert_eq!(s.options.anti_aliasing, igv_scene::AntiAliasing::None);
        assert!(s.options.override_color.is_some());
    }

    #[test]
    fn interaction_and_camera_options_apply_from_config_and_cli() {
        let r = resolved(
            r#"[{"options": {"interaction-style": "Trackball", "invert-zoom": true, "camera-zoom-factor": 0.5,
                 "camera-index": 3}}]"#,
            "a.glb",
        );
        let a = apply_to_cli(&mut cli(&[]), &r);
        let mut s = Session::new(std::sync::Arc::new(NoLoader));
        run_sets(&mut s, &a.pre);
        assert_eq!(s.options.interaction_style, igv_scene::InteractionStyle::Trackball);
        assert!(s.options.invert_zoom);
        assert_eq!(s.options.camera_zoom_factor, Some(0.5));
        assert_eq!(s.options.camera_index, Some(3));
        // Command-line flags: `-k` is the short form of --interaction-style.
        let c = cli(&["-k", "2d", "--invert-zoom", "--camera-zoom-factor=1.5", "--camera-index=1"]);
        let patch = crate::options_patch(&c).unwrap();
        assert_eq!(patch["interaction_style"], "2d");
        assert_eq!(patch["invert_zoom"], true);
        assert_eq!(patch["camera_zoom_factor"], 1.5);
        assert_eq!(patch["camera_index"], 1);
        let mut o = igv_scene::RenderOptions::default();
        o.apply_json(&patch).unwrap();
        assert_eq!(o.interaction_style, igv_scene::InteractionStyle::TwoD);
        let long = cli(&["--interaction-style=trackball"]);
        assert_eq!(crate::options_patch(&long).unwrap()["interaction_style"], "trackball");
        for bad in [&["-k", "orbit"][..], &["--camera-zoom-factor=0"][..], &["--camera-zoom-factor=-2"][..]] {
            assert_eq!(crate::options_patch(&cli(bad)).unwrap_err().code, "invalid_params", "{bad:?}");
        }
    }

    #[test]
    fn embedded_thumbnail_config_works_without_disk_files() {
        let src = choose_source(Some("thumbnail"), false);
        assert_eq!(src, Source::Stem("thumbnail".into()));
        let blocks = load_blocks(&src, &[], &[]).expect("load embedded thumbnail config");
        assert!(!blocks.is_empty());
        let r = resolve(&blocks, &["part.vtu".to_string()]);
        let mut c = cli(&[]);
        let a = apply_to_cli(&mut c, &r);
        assert!(c.no_background, "thumbnail profile enables transparent background");
        let mut s = Session::new(std::sync::Arc::new(NoLoader));
        run_sets(&mut s, &a.pre);
        assert!(!s.options.grid && !s.options.axes && !s.options.scalar_bar);
        assert!(s.options.ambient_occlusion);
        assert_eq!(s.options.camera_zoom_factor, Some(1.0));
        assert_eq!(s.options.scalar_coloring.as_deref(), Some(""));
    }
}
