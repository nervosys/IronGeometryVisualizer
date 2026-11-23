//! The winit application: input to commands, rendering policy, watch mode.

use crate::console::{
    CONSOLE_WORDS, Completer, ConsoleCmd, classify, file_name, rt_next_spp, screenshot_name_now, title_for,
};
use crate::gfx::{Gfx, SCENE_FORMAT};
use crate::input::{Action, KeyContext, PointerFrame, PointerMode, key_action, pointer_actions};
use crate::ui::{self, Ui, UiStyle, ViewInfo, notification_text};
use igv_command::{CommandError, Session};
use igv_scene::{FrameMeta, Projection};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Fullscreen, Window, WindowId};

/// Samples per pixel while the view is changing.
const INTERACTIVE_SPP: u32 = 2;
/// File-change polling period for watch mode.
const WATCH_PERIOD: Duration = Duration::from_millis(500);

#[derive(Default)]
struct RtState {
    /// Samples accumulated in the image currently shown (0 = none).
    done: u32,
    /// Why ray tracing is unavailable; the window falls back to raster.
    failed: Option<String>,
}

/// A command script held back until the window's wgpu backend is registered with the session.
#[derive(Debug, Clone)]
pub struct DeferredScript {
    /// Name shown in error messages (the script path).
    pub name: String,
    pub text: String,
}

/// What running a deferred script produced.
#[derive(Debug, Default, PartialEq)]
pub struct ScriptOutcome {
    /// Values printed by the script (`print`, `stats`, ...), one per line.
    pub output: Vec<String>,
    /// `exit` / `stop_interactor` was reached: the window should close.
    pub exit: bool,
    /// Error message with the script name and line, if the script failed (the window stays open).
    pub error: Option<String>,
}

/// Run a script through `Session::run_script`, folding errors into the outcome instead of propagating them.
pub fn run_deferred(session: &mut Session, script: &DeferredScript) -> ScriptOutcome {
    match session.run_script(&script.text) {
        Ok(r) => ScriptOutcome {
            output: r["output"].as_array().into_iter().flatten().filter_map(Value::as_str).map(String::from).collect(),
            exit: r["exit"] == true,
            error: None,
        },
        Err(e) => ScriptOutcome { error: Some(format!("{}: {}", script.name, e.message)), ..Default::default() },
    }
}

/// Where a held-back open came from.
enum OpenKind {
    /// Left / Right: another file group.
    Step { forward: bool, keep_camera: bool },
    /// A drop: the file or directory joins the file groups, and its group loads.
    Drop,
}

/// A file open held back one frame so the loading bar can be drawn first (`--loading-progress`).
struct PendingOpen {
    /// The first file of the target group, or the dropped path (for the loading bar and `--max-size`).
    path: PathBuf,
    kind: OpenKind,
    /// The loading overlay has been drawn once.
    drawn: bool,
}

pub struct App {
    pending_open: Option<PendingOpen>,
    /// Font file and UI scale currently installed in egui.
    applied_font: Option<String>,
    applied_zoom: f32,
    pending_script: Option<DeferredScript>,
    session: Session,
    ctx: egui::Context,
    ui: Ui,
    gfx: Option<Gfx>,
    started: Instant,
    fatal: Option<String>,
    dirty: bool,
    title_dirty: bool,
    first_frame_done: bool,
    // files
    watched: Vec<PathBuf>,
    mtimes: Vec<Option<SystemTime>>,
    next_poll: Instant,
    egui_wake: Option<Instant>,
    // render state
    last_meta: Option<FrameMeta>,
    rt: RtState,
    pick_text: Option<String>,
    stats_cache: Option<(u64, Value)>,
    last_redraw: Instant,
    fps: f32,
    /// Final shader in use: (hash of its source, when it was enabled).
    final_since: Option<(u64, Instant)>,
    /// A final shader that reads `time` is active, so frames are redrawn continuously.
    final_animating: bool,
    // pointer
    was_down: bool,
    drag_ok: bool,
}

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

impl App {
    fn new(session: Session, pending_script: Option<DeferredScript>) -> Self {
        let watched = session.files.clone();
        let mtimes = watched.iter().map(|p| mtime(p)).collect();
        let now = Instant::now();
        Self {
            pending_open: None,
            applied_font: None,
            applied_zoom: 1.0,
            pending_script,
            session,
            ctx: egui::Context::default(),
            ui: Ui::default(),
            gfx: None,
            started: now,
            fatal: None,
            dirty: true,
            title_dirty: true,
            first_frame_done: false,
            watched,
            mtimes,
            next_poll: now + WATCH_PERIOD,
            egui_wake: None,
            last_meta: None,
            rt: RtState::default(),
            pick_text: None,
            stats_cache: None,
            last_redraw: now,
            final_since: None,
            final_animating: false,
            fps: 0.0,
            was_down: false,
            drag_ok: false,
        }
    }

    // ---- commands ----

    /// Run a command through the session (history, agents and the window share this path).
    fn exec(&mut self, name: &str, params: Value, toast_errors: bool) -> Result<Value, CommandError> {
        let r = self.session.execute(name, params);
        if let (Err(e), true) = (&r, toast_errors) {
            self.ui.toast(format!("{}: {}", e.code, e.message), true);
        }
        self.dirty = true;
        self.sync_files();
        r
    }

    /// Keep the watch list and window title in step with the loaded files.
    fn sync_files(&mut self) {
        if !self.session.files.is_empty() && self.session.files != self.watched {
            self.watched = self.session.files.clone();
            self.mtimes = self.watched.iter().map(|p| mtime(p)).collect();
            self.title_dirty = true;
        }
    }

    fn apply(&mut self, a: Action, from_key: bool, el: &ActiveEventLoop, window: &Window) {
        match a {
            Action::Command { name, params } => {
                let shown = params.clone();
                if let Ok(v) = self.exec(name, params, true) {
                    if name == "pick" {
                        self.pick_text = Some(describe_pick(&v));
                    }
                    // F3D notifications: hotkeys announce what they changed (Ctrl + K turns them on).
                    if from_key && self.session.options.notifications {
                        if let Some(t) = notification_text(name, &shown, &v) {
                            self.ui.toast(t, false);
                        }
                    }
                }
                // Turning notifications on announces itself, as in F3D.
                if from_key && name == "set_options" && shown["options"].get("notifications") == Some(&json!(true)) {
                    self.ui.toast("Notifications: ON", false);
                }
            }
            Action::ToggleCheatSheet => self.ui.cheat = !self.ui.cheat,
            Action::ToggleInfo => self.ui.info = !self.ui.info,
            Action::ToggleConsole => {
                if self.ui.console_open {
                    self.ui.console_open = false;
                } else {
                    self.ui.open_console(false);
                }
            }
            Action::OpenMinimalConsole => self.ui.open_console(true),
            Action::CloseConsole => self.ui.console_open = false,
            Action::Fullscreen => {
                window.set_fullscreen(if window.fullscreen().is_some() {
                    None
                } else {
                    Some(Fullscreen::Borderless(None))
                });
            }
            Action::Screenshot | Action::MinimalScreenshot => {
                let minimal = a == Action::MinimalScreenshot;
                let ctx = igv_command::template::TemplateCtx::new(&self.session.files);
                let path = igv_command::template::screenshot_path(&crate::userconf::screenshot_template(), &ctx)
                    .unwrap_or_else(|_| PathBuf::from(screenshot_name_now()));
                let name = path.to_string_lossy().to_string();
                let params = if minimal { json!({"path": name, "minimal": true}) } else { json!({"path": name}) };
                if self.exec("render", params, true).is_ok() {
                    let full = std::path::absolute(&path).unwrap_or(path);
                    self.ui.toast(format!("saved {}", full.display()), false);
                }
            }
            Action::UserScript(lines) => {
                for line in lines {
                    match self.session.run_script(&line) {
                        Ok(_) => {}
                        Err(e) => self.ui.toast(format!("{}: {}", e.code, e.message), true),
                    }
                }
                self.dirty = true;
                self.sync_files();
            }
            Action::StepFile { forward, keep_camera } => {
                let target = self.session.groups.relative(if forward { 1 } else { -1 });
                match target.and_then(|t| self.session.groups.paths(t)).and_then(|p| p.first()) {
                    Some(path) => {
                        let path = path.clone();
                        self.begin_open(PendingOpen { path, kind: OpenKind::Step { forward, keep_camera }, drawn: false });
                    }
                    None => self.ui.toast("no file loaded", false),
                }
            }
            Action::Quit => el.exit(),
        }
    }

    /// Open a dropped or stepped-to file now, or after one frame with the loading bar when `--loading-progress`.
    fn begin_open(&mut self, p: PendingOpen) {
        if !crate::userconf::within_max_size(&p.path) {
            self.ui.toast(format!("{} skipped, file is bigger than max size", p.path.display()), true);
            return;
        }
        if self.session.options.loader_progress {
            self.ui.loading = Some(file_name(&p.path));
            self.pending_open = Some(p);
            self.dirty = true;
        } else {
            self.finish_open(p);
        }
    }

    fn finish_open(&mut self, p: PendingOpen) {
        self.ui.loading = None;
        match p.kind {
            OpenKind::Step { forward, keep_camera } => {
                let name = if forward { "load_next_file_group" } else { "load_previous_file_group" };
                let _ = self.exec(name, json!({"keep_camera": keep_camera}), true);
            }
            OpenKind::Drop => match self.session.add_path(&p.path) {
                Ok(Some(i)) => {
                    let _ = self.exec("load_file_group", json!({"index": i}), true);
                }
                Ok(None) => self.ui.toast(format!("{} has no files", p.path.display()), true),
                Err(e) => self.ui.toast(format!("{}: {}", e.code, e.message), true),
            },
        }
    }

    /// A file dropped on the window: an `.hdr` / `.exr` sets the HDRI, anything else opens. With Shift the file is
    /// the HDRI whatever its extension (F3D "Shift + drop HDRI").
    fn drop_file(&mut self, path: PathBuf, shift: bool) {
        let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if shift || ext == "hdr" || ext == "exr" {
            let p = path.to_string_lossy().to_string();
            let _ = self.exec("set_options", json!({"options": {"hdri_file": p}}), true);
            return;
        }
        self.begin_open(PendingOpen { path, kind: OpenKind::Drop, drawn: false });
    }

    /// Tab completion data from the session: igv commands and their parameters, F3D script commands, aliases and
    /// option names.
    fn build_completer(&self) -> Completer {
        let cmds: Vec<(String, Vec<String>)> = igv_command::specs()
            .iter()
            .map(|s| {
                let params = s
                    .params
                    .get("properties")
                    .and_then(Value::as_object)
                    .map(|o| o.keys().cloned().collect())
                    .unwrap_or_default();
                (s.name.to_string(), params)
            })
            .collect();
        let options = igv_command::option_names(&serde_json::to_value(&self.session.options).unwrap_or_default());
        Completer::new(&cmds, igv_command::SCRIPT_COMMANDS, self.session.aliases(), options)
    }

    /// Run one console line. Returns true when the window should close (`exit`).
    fn run_console(&mut self, line: &str) -> bool {
        self.ui.log(format!("> {line}"), false);
        self.ui.completer = None;
        let specs = igv_command::specs();
        let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
        let cmd = match classify(line, self.session.aliases(), &names) {
            Ok(c) => c,
            Err(e) => {
                self.ui.say(e, true);
                return false;
            }
        };
        match cmd {
            ConsoleCmd::Empty => {}
            ConsoleCmd::Clear => self.ui.console_log.clear(),
            ConsoleCmd::Exit => return true,
            ConsoleCmd::Help => {
                let mut all: Vec<&str> = names.clone();
                all.extend(igv_command::SCRIPT_COMMANDS.iter().filter(|n| !names.contains(n)));
                for w in CONSOLE_WORDS {
                    if !all.contains(w) {
                        all.push(w);
                    }
                }
                self.ui.say(
                    format!(
                        "commands: {}. Syntax: name {{\"param\": value}}, name key=value, or F3D syntax (set render.grid.enable true). \
                         Tab completes, Up / Down browse history, `clear` clears this console, `alias name command`, `exit` quits.",
                        all.join(", ")
                    ),
                    false,
                );
            }
            ConsoleCmd::Run { name, params } => match self.exec(&name, params, false) {
                Ok(v) => {
                    if name == "pick" {
                        self.pick_text = Some(describe_pick(&v));
                    }
                    let mut text = serde_json::to_string_pretty(&v).unwrap_or_default();
                    if text.len() > 4000 {
                        let cut = (0..=4000).rev().find(|i| text.is_char_boundary(*i)).unwrap_or(0);
                        text.truncate(cut);
                        text.push_str("\n...");
                    }
                    self.ui.say(text, false);
                }
                Err(e) => self.ui.say(format!("{}: {}", e.code, e.message), true),
            },
            ConsoleCmd::Script(text) => {
                let r = self.session.run_script(&text);
                self.dirty = true;
                self.sync_files();
                match r {
                    Ok(v) => {
                        let out: Vec<&str> =
                            v["output"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                        self.ui.say(if out.is_empty() { "ok".to_string() } else { out.join("\n") }, false);
                        return v["exit"] == true;
                    }
                    Err(e) => self.ui.say(format!("{}: {}", e.code, e.message), true),
                }
            }
        }
        false
    }

    // ---- watch mode ----

    fn poll_files(&mut self) {
        if self.watched.is_empty() {
            return;
        }
        let cur: Vec<Option<SystemTime>> = self.watched.iter().map(|p| mtime(p)).collect();
        if cur == self.mtimes || cur.iter().any(Option::is_none) {
            return;
        }
        self.mtimes = cur;
        let watched = self.watched.clone();
        let r = self.exec("reload", json!({}), true);
        if r.is_err() && self.session.files.is_empty() {
            // A failed reload empties the file list; restore it so the next change retries.
            self.session.files = watched;
        }
    }

    // ---- input ----

    fn gather(&mut self, ctx: &egui::Context) -> (Vec<(Action, bool)>, Vec<PathBuf>, bool) {
        let mut actions: Vec<(Action, bool)> = Vec::new();
        let wants_kb = ctx.wants_keyboard_input();
        let over_ui = ctx.wants_pointer_input();

        let (keys, drops) = ctx.input(|i| {
            let mut keys = Vec::new();
            for e in &i.events {
                if let egui::Event::Key { key, pressed: true, repeat: false, modifiers, .. } = e {
                    keys.push((*key, *modifiers));
                }
            }
            let drops: Vec<PathBuf> = i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect();
            (keys, drops)
        });
        if !keys.is_empty() {
            let orthographic = matches!(self.session.camera.projection, Projection::Orthographic { .. });
            let kc = KeyContext { options: &self.session.options, orthographic, console_open: self.ui.console_open };
            for (key, mods) in keys {
                if wants_kb && key != egui::Key::Escape {
                    continue;
                }
                if let Some(cmds) = crate::userconf::user_binding(key, mods) {
                    actions.push((Action::UserScript(cmds), false));
                    continue;
                }
                actions.extend(key_action(key, mods, &kc).map(|a| (a, true)));
            }
        }

        let mut pf = ctx.input(|i| PointerFrame {
            delta: (i.pointer.delta().x, i.pointer.delta().y),
            left: i.pointer.primary_down(),
            right: i.pointer.secondary_down(),
            middle: i.pointer.middle_down(),
            ctrl: i.modifiers.ctrl,
            shift: i.modifiers.shift,
            scroll_y: i.raw_scroll_delta.y,
            pos: i.pointer.latest_pos().map(|p| (p.x, p.y)),
            double_click: if i.pointer.button_double_clicked(egui::PointerButton::Primary) {
                i.pointer.interact_pos().map(|p| (p.x, p.y))
            } else {
                None
            },
            middle_click: if i.pointer.button_clicked(egui::PointerButton::Middle) {
                i.pointer.interact_pos().map(|p| (p.x, p.y))
            } else {
                None
            },
            screen: (i.screen_rect().width(), i.screen_rect().height()),
        });
        let any_down = pf.left || pf.right || pf.middle;
        if any_down && !self.was_down {
            self.drag_ok = !over_ui;
        }
        self.was_down = any_down;
        if !any_down {
            self.drag_ok = false;
        }
        if !self.drag_ok {
            pf.left = false;
            pf.right = false;
            pf.middle = false;
        }
        if over_ui {
            pf.scroll_y = 0.0;
            pf.double_click = None;
            pf.middle_click = None;
        }
        actions.extend(pointer_actions(&pf, &PointerMode::from_options(&self.session.options)).into_iter().map(|a| (a, false)));
        let shift = ctx.input(|i| i.modifiers.shift);
        (actions, drops, shift)
    }

    // ---- overlay text ----

    fn view_info(&mut self) -> ViewInfo {
        let mut v = ViewInfo::default();
        let o = &self.session.options;
        if o.raytracing {
            match (&self.rt.failed, &self.last_meta) {
                (Some(why), _) => v.status_lines.push(format!("RTX unavailable, raster fallback: {why}")),
                (None, Some(m)) if m.backend.starts_with("rtx") => {
                    v.status_lines.push(format!(
                        "RTX {} spp{}",
                        m.samples,
                        if m.denoised { " (denoised)" } else { "" }
                    ));
                }
                _ => v.status_lines.push("RTX ...".into()),
            }
        }
        if let Some(name) = &o.scalar_coloring {
            let comp = igv_scene::ColorComponent::from_option(o.scalar_component).label().to_lowercase();
            let n = if name.is_empty() { "first array" } else { name.as_str() };
            let field = if o.coloring_by_cells { "cell" } else { "point" };
            v.status_lines.push(format!("scalars: {field} {n} ({comp}, {})", o.colormap));
        }
        v.style = UiStyle::from_options(o);
        v.loading = self.ui.loading.clone();
        if o.fps {
            v.fps_line = Some(if self.fps > 0.0 {
                format!("{:.0} fps, {:.1} ms", self.fps, self.last_meta.as_ref().map_or(0.0, |m| m.frame_ms))
            } else {
                format!("idle, last frame {:.1} ms", self.last_meta.as_ref().map_or(0.0, |m| m.frame_ms))
            });
        }
        let name = match self.session.files.as_slice() {
            [] => "(no file)".to_string(),
            [f] => file_name(f),
            [f, rest @ ..] => format!("{} (+{} more)", file_name(f), rest.len()),
        };
        if o.filename && !self.ui.info {
            v.info_lines.push(name.clone());
        }
        if o.hdri_filename {
            v.info_lines.push(match &o.hdri_file {
                Some(h) => format!("HDRI: {}", file_name(Path::new(h))),
                None => "HDRI: (built-in)".to_string(),
            });
        }
        if o.metadata {
            let meta = &self.session.scene.metadata;
            if meta.is_empty() {
                v.info_lines.push("Metadata: (none)".to_string());
            }
            for (k, val) in meta.iter().take(40) {
                v.info_lines.push(format!("{k}: {}", val.lines().next().unwrap_or_default()));
            }
        }
        if self.ui.info {
            let rev = self.session.scene.revision;
            if self.stats_cache.as_ref().is_none_or(|(r, _)| *r != rev) {
                self.stats_cache = Some((rev, self.session.scene.stats()));
            }
            let s = &self.stats_cache.as_ref().expect("just set").1;
            v.info_lines.push(format!("file: {name}"));
            v.info_lines.push(format!(
                "{} triangles, {} vertices, {} points, {} instances",
                s["triangles"], s["vertices"], s["points"], s["instances"]
            ));
            if let Some(m) = &self.last_meta {
                v.info_lines.push(format!("backend: {} on {}", m.backend, m.adapter));
                v.info_lines.push(format!("frame: {:.1} ms, {} spp", m.frame_ms, m.samples));
            }
            v.info_lines.push(format!("window: {}x{}", o.width, o.height));
            if let Some(p) = &self.pick_text {
                v.info_lines.push(p.clone());
            }
        } else if let Some(p) = &self.pick_text {
            v.status_lines.push(p.clone());
        }
        v
    }

    // ---- rendering ----

    /// Set `final_shader_time` to the seconds since the current final shader was enabled (0 without one) and report
    /// whether that shader uses `time`, in which case every frame changes and redraws must continue.
    fn update_final_shader_time(&mut self) -> bool {
        let src = self.session.options.final_shader.as_deref().filter(|c| c.contains("pixel"));
        let Some(src) = src else {
            self.final_since = None;
            self.final_animating = false;
            self.session.options.final_shader_time = 0.0;
            return false;
        };
        let key = igv_scene::fnv1a(src.as_bytes());
        let uses_time = src.contains("time");
        let since = match self.final_since {
            Some((k, t)) if k == key => t,
            _ => {
                let t = Instant::now();
                self.final_since = Some((key, t));
                t
            }
        };
        self.session.options.final_shader_time = if uses_time { since.elapsed().as_secs_f32() } else { 0.0 };
        self.final_animating = uses_time;
        uses_time
    }

    fn render_scene(&mut self, g: &mut Gfx) {
        let recreated = g.ensure_scene_tex();
        self.session.options.width = g.config.width;
        self.session.options.height = g.config.height;
        let animating = self.update_final_shader_time();
        let changed = self.dirty || recreated || animating;

        if !self.session.options.raytracing {
            self.rt.failed = None;
            self.rt.done = 0;
        }
        if self.session.options.raytracing && self.rt.failed.is_none() {
            let max = self.session.options.raytracing_samples.max(1);
            let Some(n) = rt_next_spp(self.rt.done, changed, INTERACTIVE_SPP, max) else { return };
            let saved = self.session.options.raytracing_samples;
            self.session.options.raytracing_samples = n;
            let r = self.session.render_frame(Some("rtx")).map(|o| (o.meta.clone(), o.image.width, o.image.height));
            self.session.options.raytracing_samples = saved;
            match r {
                Ok((meta, w, h)) => {
                    let img = &self.session.last_frame.as_ref().expect("rendered").image;
                    if g.upload_image(&img.rgba8, w, h) {
                        self.rt.done = n;
                        self.last_meta = Some(meta);
                        self.dirty = false;
                        if n < max {
                            g.window.request_redraw();
                        }
                        return;
                    }
                    self.rt.failed = Some(format!("frame size {w}x{h} does not match the window"));
                }
                Err(e) => {
                    log::warn!("ray tracing unavailable: {e}");
                    self.ui.toast(format!("ray tracing: {e}"), true);
                    self.rt.failed = Some(e.message);
                }
            }
            self.rt.done = 0;
        } else if !changed {
            return;
        }

        let view = &g.scene_tex.as_ref().expect("created").view;
        let (w, h) = (g.config.width, g.config.height);
        match g.renderer.render_to_view(
            &self.session.scene,
            &self.session.camera,
            &self.session.options,
            view,
            SCENE_FORMAT,
            w,
            h,
        ) {
            Ok(meta) => self.last_meta = Some(meta),
            Err(e) => self.ui.toast(format!("{}: {e}", e.code()), true),
        }
        self.dirty = false;
    }

    /// Install `--font-file` and `--font-scale` in egui when they change.
    fn sync_ui_text(&mut self, ctx: &egui::Context) {
        let o = &self.session.options;
        let zoom = if o.font_scale.is_finite() && o.font_scale > 0.0 { o.font_scale } else { 1.0 };
        if (zoom - self.applied_zoom).abs() > f32::EPSILON {
            ctx.set_zoom_factor(zoom);
            self.applied_zoom = zoom;
        }
        if o.font_file != self.applied_font {
            let want = o.font_file.clone();
            let mut fonts = egui::FontDefinitions::default();
            if let Some(path) = &want {
                match std::fs::read(path) {
                    Ok(bytes) => {
                        fonts.font_data.insert("igv-user".into(), Arc::new(egui::FontData::from_owned(bytes)));
                        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                            fonts.families.entry(fam).or_default().insert(0, "igv-user".into());
                        }
                    }
                    Err(e) => self.ui.toast(format!("--font-file {path}: {e}"), true),
                }
            }
            ctx.set_fonts(fonts);
            self.applied_font = want;
        }
    }

    fn redraw(&mut self, el: &ActiveEventLoop) {
        let Some(mut g) = self.gfx.take() else { return };
        let size = g.window.inner_size();
        if size.width > 0 && size.height > 0 {
            self.redraw_with(&mut g, el);
        }
        self.gfx = Some(g);
    }

    fn redraw_with(&mut self, g: &mut Gfx, el: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_redraw).as_secs_f32();
        self.last_redraw = now;
        self.fps = if dt > 0.0 && dt < 0.5 { 0.9 * self.fps + 0.1 / dt } else { 0.0 };

        let ctx = self.ctx.clone();
        let raw = g.egui_state.take_egui_input(&g.window);
        ctx.begin_pass(raw);
        let (actions, drops, shift) = self.gather(&ctx);
        for (a, from_key) in actions {
            self.apply(a, from_key, el, &g.window);
        }
        for p in drops {
            self.drop_file(p, shift);
        }
        // A file waiting behind its loading bar opens once the bar has been on screen for a frame.
        if self.pending_open.as_ref().is_some_and(|p| p.drawn) {
            if let Some(p) = self.pending_open.take() {
                self.finish_open(p);
            }
        }
        self.sync_ui_text(&ctx);
        if self.title_dirty {
            g.window.set_title(&title_for(&self.session.files));
            self.title_dirty = false;
        }
        let mut view = self.view_info();
        if self.session.options.axes_grid {
            view.axes_labels = igv_render_wgpu::axes_grid::axes_grid_screen_labels(
                &self.session.scene.bounds(),
                &self.session.camera,
                g.config.width,
                g.config.height,
            );
        }
        if self.ui.console_open && self.ui.completer.is_none() {
            self.ui.completer = Some(self.build_completer());
        }
        let submitted = ui::draw(&ctx, &mut self.ui, &view);
        if let Some(p) = self.pending_open.as_mut() {
            p.drawn = true;
            g.window.request_redraw();
        }
        let out = ctx.end_pass();
        if let Some(line) = submitted {
            if self.run_console(&line) {
                el.exit();
            }
            g.window.request_redraw();
        }

        let rendered = self.dirty;
        self.render_scene(g);

        let repaint = out.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |v| v.repaint_delay);
        g.egui_state.handle_platform_output(&g.window, out.platform_output);
        g.present(&ctx, out.shapes, &out.textures_delta, out.pixels_per_point);

        if !self.first_frame_done {
            self.first_frame_done = true;
            let ms = self.started.elapsed().as_secs_f64() * 1000.0;
            log::info!("first frame presented {ms:.0} ms after start ({})", g.adapter_name);
            if std::env::var_os("IGV_TIMING").is_some() {
                eprintln!("igv: first frame {ms:.0} ms after event loop start ({})", g.adapter_name);
            }
        }
        if repaint.is_zero() || self.final_animating || (rendered && (self.ui.info || self.session.options.fps)) {
            g.window.request_redraw();
        } else if repaint < Duration::from_secs(3600) {
            let t = Instant::now() + repaint;
            self.egui_wake = Some(self.egui_wake.map_or(t, |w| w.min(t)));
        }
    }
}

fn describe_pick(v: &Value) -> String {
    if v["hit"].as_bool() == Some(false) {
        return "pick: no hit".into();
    }
    let p = &v["position"];
    format!(
        "pick: {} (instance {}, triangle {}) distance {:.4} at [{:.3}, {:.3}, {:.3}]",
        v["name"].as_str().unwrap_or("?"),
        v["instance"],
        v["triangle"],
        v["distance"].as_f64().unwrap_or(0.0),
        p[0].as_f64().unwrap_or(0.0),
        p[1].as_f64().unwrap_or(0.0),
        p[2].as_f64().unwrap_or(0.0)
    )
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let o = &self.session.options;
        // F3D --dpi-aware: scale the requested size by the display scale factor.
        let dpi = if o.dpi_aware { el.primary_monitor().map_or(1.0, |m| m.scale_factor()) } else { 1.0 };
        let (w, h) = ((f64::from(o.width) * dpi) as u32, (f64::from(o.height) * dpi) as u32);
        let attrs = Window::default_attributes()
            .with_title(title_for(&self.session.files))
            .with_inner_size(PhysicalSize::new(w.clamp(160, 8192), h.clamp(120, 8192)));
        let window = match el.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.fatal = Some(format!("cannot create window: {e}"));
                el.exit();
                return;
            }
        };
        match Gfx::new(window.clone(), &mut self.session, &self.ctx) {
            Ok(g) => {
                self.session.options.width = g.config.width;
                self.session.options.height = g.config.height;
                self.gfx = Some(g);
                // The wgpu backend is registered now, so render-type script commands can run.
                if let Some(script) = self.pending_script.take() {
                    let out = run_deferred(&mut self.session, &script);
                    for line in &out.output {
                        println!("{line}");
                    }
                    if let Some(e) = &out.error {
                        eprintln!("igv: error: {e}");
                        self.ui.toast(e.clone(), true);
                    }
                    self.dirty = true;
                    self.title_dirty = true;
                    self.sync_files();
                    if out.exit {
                        el.exit();
                        return;
                    }
                }
                window.request_redraw();
            }
            Err(e) => {
                self.fatal = Some(e);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(g) = self.gfx.as_mut() else { return };
        match &event {
            WindowEvent::CloseRequested => {
                el.exit();
                return;
            }
            WindowEvent::RedrawRequested => {
                self.redraw(el);
                return;
            }
            WindowEvent::Resized(s) => {
                g.resize(s.width, s.height);
                self.session.options.width = g.config.width;
                self.session.options.height = g.config.height;
                self.dirty = true;
                g.window.request_redraw();
            }
            _ => {}
        }
        let resp = g.egui_state.on_window_event(&g.window, &event);
        if resp.repaint {
            g.window.request_redraw();
        }
    }

    fn new_events(&mut self, _el: &ActiveEventLoop, _cause: StartCause) {}

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        if now >= self.next_poll {
            self.next_poll = now + WATCH_PERIOD;
            let before = self.dirty;
            self.poll_files();
            if self.dirty && !before {
                if let Some(g) = &self.gfx {
                    g.window.request_redraw();
                }
            }
        }
        if self.egui_wake.is_some_and(|t| t <= now) {
            self.egui_wake = None;
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        }
        let mut wake: Option<Instant> = self.egui_wake;
        if !self.watched.is_empty() {
            wake = Some(wake.map_or(self.next_poll, |w| w.min(self.next_poll)));
        }
        el.set_control_flow(wake.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }
}

pub fn run(session: Session, script: Option<DeferredScript>) -> Result<(), String> {
    let el = EventLoop::new().map_err(|e| format!("cannot create event loop: {e}"))?;
    el.set_control_flow(ControlFlow::Wait);
    let mut app = App::new(session, script);
    el.run_app(&mut app).map_err(|e| format!("event loop: {e}"))?;
    match app.fatal.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::{FormatInfo, LoadError, Loader, Scene};

    struct NoLoader;
    impl Loader for NoLoader {
        fn load(&self, _: &Path) -> Result<Scene, LoadError> {
            Ok(Scene::new("empty"))
        }
        fn formats(&self) -> Vec<FormatInfo> {
            vec![]
        }
    }

    fn script(text: &str) -> DeferredScript {
        DeferredScript { name: "s.txt".into(), text: text.into() }
    }

    #[test]
    fn deferred_script_exit_and_errors() {
        let mut s = Session::new(Arc::new(NoLoader));
        let ok = run_deferred(
            &mut s,
            &script(
                "# c
exit
",
            ),
        );
        assert!(ok.exit && ok.error.is_none());
        let bad = run_deferred(
            &mut s,
            &script(
                "

no_such_command
",
            ),
        );
        let e = bad.error.expect("error");
        assert!(e.starts_with("s.txt: ") && e.contains("line 3"), "{e}");
        assert!(!bad.exit);
    }
}
