//! The winit application: input to commands, rendering policy, watch mode.

use crate::console::{
    CONSOLE_WORDS, Completer, ConsoleCmd, classify, file_name, result_preview, rt_next_spp, screenshot_name_now,
    title_for,
};
use crate::gfx::{Gfx, GraphicsTarget, PreparedGfx, ScenePresent};
use crate::input::{Action, KeyContext, PointerFrame, PointerMode, key_action, pointer_actions};
use crate::playback::{FetchRequest, Fetched, Player};
use crate::ui::{self, Ui, UiStyle, ViewInfo, notification_text};
use igv_command::{CfdJob, CommandError, FileLoad, PreparedCfd, PreparedFileLoad, Session};
use igv_scene::{FrameMeta, Projection};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Fullscreen, Window, WindowId};

/// Samples per pixel while the view is changing.
const INTERACTIVE_SPP: u32 = 2;
/// File-change polling period for watch mode.
const WATCH_PERIOD: Duration = Duration::from_millis(500);

#[derive(PartialEq, Eq)]
struct ScalarBarKey {
    rev: u64,
    w: u32,
    h: u32,
    bar: bool,
    volume: bool,
    by_cells: bool,
    component: Option<i32>,
    coloring: Option<String>,
    range: Option<[u32; 2]>,
    font_scale: u32,
}

impl ScalarBarKey {
    fn from(scene: &igv_scene::Scene, o: &igv_scene::RenderOptions, w: u32, h: u32) -> Self {
        Self {
            rev: scene.revision,
            w,
            h,
            bar: o.scalar_bar,
            volume: o.volume,
            by_cells: o.coloring_by_cells,
            component: o.scalar_component,
            coloring: o.scalar_coloring.clone(),
            range: o.scalar_range.map(|r| [r[0].to_bits(), r[1].to_bits()]),
            font_scale: o.font_scale.to_bits(),
        }
    }
}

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

enum FileRequest {
    Startup(Vec<PathBuf>),
    Drop(PathBuf),
    Step { forward: bool, keep_camera: bool },
    Command { name: String, params: Value, console: bool },
}

enum Queued {
    File(FileRequest),
    ConsoleCommand { name: String, params: Value },
    ConsoleScript(String),
    Bindings(Vec<String>),
}

enum LoadFeedback {
    Startup,
    Drop(PathBuf),
    Interactive { console: bool },
}

struct FilesReady {
    feedback: LoadFeedback,
    result: Result<Option<PreparedFileLoad>, CommandError>,
}

enum AppEvent {
    #[cfg(windows)]
    Graphics(Result<Option<Box<PreparedGfx>>, String>),
    Files(Box<FilesReady>),
    Cfd(Result<(PreparedCfd, Option<String>), CommandError>),
    /// A snapshot loaded in the background for playback.
    Prefetch(Box<Fetched>),
    /// A resampled direct-volume grid prepared off the UI thread.
    Volume(Box<igv_render_wgpu::PreparedVolumeGrid>),
}

type AfterStartup<'a> = Box<dyn FnOnce(&mut Session, Option<&Value>) -> Result<(), CommandError> + 'a>;

fn prepare_files(
    load: FileLoad,
    request: FileRequest,
    step_path: Option<PathBuf>,
) -> Result<Option<PreparedFileLoad>, CommandError> {
    let check_size = |path: &Path| {
        crate::userconf::within_max_size(path).then_some(()).ok_or_else(|| {
            CommandError::new("file_too_large", format!("{} skipped, file is bigger than max size", path.display()))
        })
    };
    match request {
        FileRequest::Startup(paths) => load.paths(
            &paths,
            |path| {
                let allowed = check_size(path);
                if let Err(e) = &allowed {
                    log::warn!("{}", e.message);
                }
                allowed.is_ok()
            },
            true,
        ),
        FileRequest::Drop(path) => {
            check_size(&path)?;
            load.paths(&[path], crate::userconf::within_max_size, false)
        }
        FileRequest::Step { forward, keep_camera } => {
            check_size(step_path.as_deref().expect("step target"))?;
            let name = if forward { "load_next_file_group" } else { "load_previous_file_group" };
            load.command(name, json!({"keep_camera": keep_camera})).map(Some)
        }
        FileRequest::Command { name, params, .. } => load.command(&name, params).map(Some),
    }
}

struct App<'a> {
    proxy: EventLoopProxy<AppEvent>,
    queue: VecDeque<Queued>,
    working: bool,
    after_startup: Option<AfterStartup<'a>>,
    pending_startup_files: Option<FilesReady>,
    /// Font file and UI scale currently installed in egui.
    applied_font: Option<String>,
    applied_zoom: f32,
    pending_script: Option<DeferredScript>,
    pending_interaction_play: Option<PathBuf>,
    recorder: Option<igv_command::InteractionRecorder>,
    session: Session,
    ctx: egui::Context,
    ui: Ui,
    window: Option<Arc<Window>>,
    graphics_backends: std::vec::IntoIter<wgpu::Backends>,
    graphics_error: Option<String>,
    startup_shift: bool,
    startup_ctrl: bool,
    gfx: Option<Gfx>,
    started: Instant,
    fatal: Option<String>,
    dirty: bool,
    title_dirty: bool,
    title_time: Option<f64>,
    first_frame_done: bool,
    // files
    watched: Vec<PathBuf>,
    mtimes: Vec<Option<SystemTime>>,
    next_poll: Instant,
    egui_wake: Option<Instant>,
    // render state
    last_meta: Option<FrameMeta>,
    rt: RtState,
    volume_pending: Option<u64>,
    pick_text: Option<String>,
    stats_cache: Option<(u64, Value)>,
    scalar_bar_cache: Option<(ScalarBarKey, Option<igv_render_wgpu::scalar_bar::ScalarBarLayout>)>,
    /// True after a direct-to-swapchain motion frame when `scene_tex` no longer holds the latest image.
    scene_tex_stale: bool,
    last_redraw: Instant,
    fps: f32,
    /// Final shader in use: (hash of its source, when it was enabled).
    final_since: Option<(u64, Instant)>,
    /// A final shader that reads `time` is active, so frames are redrawn continuously.
    final_animating: bool,
    /// Animated flow dashes are on: (when they were turned on, `flow_time` then). Frames are redrawn continuously.
    flow_since: Option<(Instant, f32)>,
    /// Splats are burning: when their ages were last advanced.
    burn_since: Option<Instant>,
    // pointer
    was_down: bool,
    drag_ok: bool,
    scrolled_this_frame: bool,
    // playback
    player: Player,
    next_tick: Instant,
    /// Refresh rate of the display the window is on, in Hz.
    display_rate: Option<f64>,
    /// When frames were presented, for the `IGV_TIMING` summary.
    presented: Vec<Instant>,
}

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

impl<'a> App<'a> {
    fn new(
        mut session: Session,
        pending_script: Option<DeferredScript>,
        proxy: EventLoopProxy<AppEvent>,
        startup: Option<(Vec<PathBuf>, AfterStartup<'a>)>,
    ) -> Self {
        session.set_file_dialog(Arc::new(crate::dialog::pick_files));
        let mut ui = Ui::default();
        let recorder =
            crate::userconf::interaction_test_record().and_then(|path| match igv_command::InteractionRecorder::create(
                &path,
            ) {
                Ok(rec) => Some(rec),
                Err(e) => {
                    log::warn!("--interaction-test-record: {e}");
                    ui.toast(format!("interaction record: {e}"), true);
                    None
                }
            });
        let pending_interaction_play = crate::userconf::interaction_test_play();
        let watched = session.files.clone();
        let title_time = session.groups.current_frame().map(|frame| frame.time);
        let mtimes = watched.iter().map(|p| mtime(p)).collect();
        let now = Instant::now();
        let mut queue = VecDeque::new();
        let after_startup = startup.map(|(paths, after)| {
            queue.push_back(Queued::File(FileRequest::Startup(paths)));
            after
        });
        Self {
            proxy,
            queue,
            working: false,
            after_startup,
            pending_startup_files: None,
            applied_font: None,
            applied_zoom: 1.0,
            pending_script,
            pending_interaction_play,
            recorder,
            session,
            ctx: egui::Context::default(),
            ui,
            window: None,
            graphics_backends: igv_render_wgpu::backend_preference().into_iter(),
            graphics_error: None,
            startup_shift: false,
            startup_ctrl: false,
            gfx: None,
            started: now,
            fatal: None,
            dirty: true,
            title_dirty: true,
            title_time,
            first_frame_done: false,
            watched,
            mtimes,
            next_poll: now + WATCH_PERIOD,
            egui_wake: None,
            last_meta: None,
            rt: RtState::default(),
            volume_pending: None,
            pick_text: None,
            stats_cache: None,
            scalar_bar_cache: None,
            scene_tex_stale: true,
            last_redraw: now,
            final_since: None,
            final_animating: false,
            flow_since: None,
            burn_since: None,
            fps: 0.0,
            was_down: false,
            drag_ok: false,
            scrolled_this_frame: false,
            player: Player::default(),
            next_tick: now,
            display_rate: None,
            presented: Vec::new(),
        }
    }

    // ---- commands ----

    /// Run a command through the session (history, agents and the window share this path).
    fn exec(&mut self, name: &str, params: Value, toast_errors: bool) -> Result<Value, CommandError> {
        let recorded = if self.recorder.is_some() { Some(params.clone()) } else { None };
        let r = self.session.execute(name, params);
        if r.is_ok()
            && let (Some(rec), Some(p)) = (&mut self.recorder, recorded.as_ref())
            && let Err(e) = rec.record(name, p)
        {
            log::warn!("interaction record: {e}");
        }
        if let (Err(e), true) = (&r, toast_errors) {
            self.ui.toast(format!("{}: {}", e.code, e.message), true);
        }
        self.dirty = true;
        self.sync_files();
        r
    }

    /// Keep the watch list and window title in step with the loaded files.
    fn sync_files(&mut self) {
        if self.session.files != self.watched {
            self.watched = self.session.files.clone();
            self.mtimes = self.watched.iter().map(|p| mtime(p)).collect();
            self.title_dirty = true;
        }
        let time = self.session.groups.current_frame().map(|frame| frame.time);
        if self.title_time != time {
            self.title_time = time;
            self.title_dirty = true;
        }
    }

    fn apply(&mut self, a: Action, from_key: bool, el: &ActiveEventLoop, window: &Window) {
        match a {
            Action::Command { name, params } => {
                if FileLoad::supports(name)
                    && !(self.session.uses_scene_animation()
                        && matches!(name, "seek_time" | "jump_to_frame" | "advance_animation"))
                {
                    self.queue(Queued::File(FileRequest::Command { name: name.into(), params, console: false }));
                    return;
                }
                let shown = params.clone();
                if let Ok(v) = self.exec(name, params, true) {
                    if name == "pick" {
                        self.pick_text = Some(describe_pick(&v));
                    }
                    // F3D notifications: hotkeys announce what they changed (Ctrl + K turns them on).
                    if from_key
                        && self.session.options.notifications
                        && let Some(t) = notification_text(name, &shown, &v)
                    {
                        self.ui.toast(t, false);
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
            Action::UserScript(lines) => self.queue(Queued::Bindings(lines)),
            Action::StepFile { forward, keep_camera } => {
                self.queue(Queued::File(FileRequest::Step { forward, keep_camera }));
            }
            Action::Quit => el.exit(),
        }
    }

    fn queue(&mut self, request: Queued) {
        if self.queue.len() < 16 {
            self.queue.push_back(request);
        } else {
            self.ui.toast("Command queue is full", true);
        }
    }

    fn pump_queue(&mut self, el: &ActiveEventLoop) {
        while !self.working {
            match self.queue.pop_front() {
                Some(Queued::File(request)) => self.start_file_request(request),
                Some(Queued::ConsoleCommand { name, params }) => {
                    if let Some(job) = self.session.cfd_job(&name, &params) {
                        self.start_cfd_job(job);
                    } else {
                        let result = self.exec(&name, params, false);
                        self.show_console_result(result);
                    }
                }
                Some(Queued::ConsoleScript(text)) => {
                    if self.run_console_script(&text) {
                        el.exit();
                        break;
                    }
                }
                Some(Queued::Bindings(lines)) => {
                    for line in lines {
                        if let Err(e) = self.session.run_script(&line) {
                            self.ui.toast(format!("{}: {}", e.code, e.message), true);
                        }
                    }
                    self.dirty = true;
                    self.sync_files();
                }
                None => break,
            }
            if self.fatal.is_some() {
                el.exit();
                break;
            }
        }
    }

    fn start_file_request(&mut self, request: FileRequest) {
        let startup = matches!(&request, FileRequest::Startup(_));
        let label = match &request {
            FileRequest::Startup(paths) => paths.first().map(|path| file_name(path)),
            FileRequest::Drop(path) => Some(file_name(path)),
            FileRequest::Step { forward, .. } => self.step_path(*forward).map(file_name),
            FileRequest::Command { params, .. } => params["path"]
                .as_str()
                .map(Path::new)
                .or_else(|| self.session.files.first().map(PathBuf::as_path))
                .map(file_name),
        };
        let step_path = match &request {
            FileRequest::Step { forward, .. } => match self.step_path(*forward) {
                Some(path) => Some(path.to_path_buf()),
                None => {
                    self.ui.toast("no file loaded", false);
                    return;
                }
            },
            _ => None,
        };
        let feedback = match &request {
            FileRequest::Startup(_) => LoadFeedback::Startup,
            FileRequest::Drop(path) => LoadFeedback::Drop(path.clone()),
            FileRequest::Step { .. } => LoadFeedback::Interactive { console: false },
            FileRequest::Command { console, .. } => LoadFeedback::Interactive { console: *console },
        };
        let load = self.session.file_load();
        let proxy = self.proxy.clone();
        let worker = std::thread::Builder::new().name("igv-file-load".into()).spawn(move || {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare_files(load, request, step_path)))
                    .unwrap_or_else(|_| Err(CommandError::new("load_error", "file loader panicked")));
            let _ = proxy.send_event(AppEvent::Files(Box::new(FilesReady { feedback, result })));
        });
        if let Err(e) = worker {
            let message = format!("cannot start file loader: {e}");
            if startup {
                self.fatal = Some(message);
            } else {
                self.ui.toast(message, true);
            }
            return;
        }
        self.working = true;
        if self.session.options.loader_progress {
            self.ui.loading = label;
        }
    }

    fn start_cfd_job(&mut self, job: CfdJob) {
        let proxy = self.proxy.clone();
        match std::thread::Builder::new().name("igv-cfd".into()).spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                job.run().map(|mut ready| {
                    let preview = ready.take_query_output().map(|value| result_preview(&value));
                    (ready, preview)
                })
            }))
            .unwrap_or_else(|_| Err(CommandError::new("cfd_error", "CFD worker panicked")));
            let _ = proxy.send_event(AppEvent::Cfd(result));
        }) {
            Ok(_) => self.working = true,
            Err(e) => self.ui.say(format!("cannot start CFD worker: {e}"), true),
        }
    }

    fn start_graphics(&mut self, el: &ActiveEventLoop) {
        let window = self.window.as_ref().expect("graphics requires a window").clone();
        while let Some(backends) = self.graphics_backends.next() {
            let target = match GraphicsTarget::new(window.clone(), backends) {
                Ok(target) => target,
                Err(e) => {
                    self.graphics_error = Some(e);
                    continue;
                }
            };
            self.startup_timing("native surface created");
            #[cfg(windows)]
            {
                let proxy = self.proxy.clone();
                if let Err(e) = std::thread::Builder::new().name("igv-graphics".into()).spawn(move || {
                    let result =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| PreparedGfx::prepare(target)))
                            .unwrap_or_else(|_| Err("graphics initialization panicked".into()))
                            .map(|ready| ready.map(Box::new));
                    let _ = proxy.send_event(AppEvent::Graphics(result));
                }) {
                    self.fatal = Some(format!("cannot start graphics worker: {e}"));
                    el.exit();
                }
                return;
            }
            #[cfg(not(windows))]
            match PreparedGfx::prepare(target) {
                Ok(None) => continue,
                result => {
                    self.finish_graphics(el, result.map(|ready| ready.expect("adapter selected")));
                    window.request_redraw();
                    return;
                }
            }
        }
        self.fatal = Some(self.graphics_error.take().unwrap_or_else(|| "no compatible GPU adapter found".into()));
        el.exit();
    }

    fn finish_graphics(&mut self, el: &ActiveEventLoop, result: Result<PreparedGfx, String>) {
        let prepared = match result {
            Ok(prepared) => prepared,
            Err(e) => {
                self.fatal = Some(e);
                el.exit();
                return;
            }
        };
        let window = self.window.as_ref().expect("graphics requires a window").clone();
        let g = Gfx::attach(window, prepared, &mut self.session, &self.ctx);
        self.session.options.width = g.config.width;
        self.session.options.height = g.config.height;
        self.gfx = Some(g);
        self.startup_timing("graphics ready");
        if let Some(ready) = self.pending_startup_files.take() {
            self.working = false;
            self.finish_file_request(el, ready);
        } else if self.after_startup.is_none() {
            self.run_pending_script(el);
        }
    }

    fn startup_timing(&self, stage: &str) {
        if std::env::var_os("IGV_TIMING").is_some() {
            let ms = self.started.elapsed().as_secs_f64() * 1000.0;
            eprintln!("igv: {stage} {ms:.0} ms after event loop start");
        }
    }

    /// Print the intervals between rendered frames, every 120 frames.
    fn frame_timing(&mut self) {
        self.presented.push(Instant::now());
        if self.presented.len() > 120 {
            let mut ms: Vec<f64> = self.presented.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect();
            ms.sort_by(f64::total_cmp);
            let mean = ms.iter().sum::<f64>() / ms.len() as f64;
            eprintln!(
                "igv: frame intervals: {:.1} fps, median {:.1} ms, 95% {:.1} ms, longest {:.1} ms",
                1e3 / mean,
                ms[60],
                ms[114],
                ms[119]
            );
            self.presented.clear();
        }
    }

    fn finish_file_request(&mut self, el: &ActiveEventLoop, ready: FilesReady) {
        self.ui.loading = None;
        let result = ready.result.map(|load| load.map(|load| self.session.finish_file_load(load)));
        if let Ok(Some(value)) = &result {
            self.dirty = true;
            self.sync_files();
            if let Some(warning) = crate::playback::filter_warning(value) {
                self.ui.toast(warning, true);
            }
        }
        match ready.feedback {
            LoadFeedback::Startup => {
                let result = match result {
                    Ok(value) => value,
                    Err(e) => {
                        log::error!("{e}");
                        self.ui.toast(e.to_string(), true);
                        None
                    }
                };
                if let Some(after) = self.after_startup.take() {
                    if let Err(e) = after(&mut self.session, result.as_ref()) {
                        self.fatal = Some(e.to_string());
                        el.exit();
                        return;
                    }
                    self.dirty = true;
                    self.sync_files();
                }
                if let Some(time) = crate::userconf::animation_time() {
                    if self.session.uses_scene_animation() {
                        let _ = self.exec("seek_time", json!({"time": time}), true);
                    } else {
                        self.queue(Queued::File(FileRequest::Command {
                            name: "seek_time".into(),
                            params: json!({"time": time}),
                            console: false,
                        }));
                    }
                }
                self.run_pending_script(el);
            }
            LoadFeedback::Drop(path) => match result {
                Ok(None) => self.ui.toast(format!("{} has no files", path.display()), true),
                Err(e) => self.ui.toast(e.to_string(), true),
                Ok(Some(_)) => {}
            },
            LoadFeedback::Interactive { console: true } => {
                self.show_console_result(result.map(Option::unwrap_or_default))
            }
            LoadFeedback::Interactive { console: false } => {
                if let Err(e) = result {
                    self.ui.toast(e.to_string(), true);
                }
            }
        }
    }

    fn step_path(&self, forward: bool) -> Option<&Path> {
        let target = self.session.groups.relative(if forward { 1 } else { -1 })?;
        self.session.groups.paths(target)?.first().map(PathBuf::as_path)
    }

    /// A file dropped on the window: an `.hdr` / `.exr` sets the HDRI, anything else opens. With Shift the file is
    /// the HDRI whatever its extension (F3D "Shift + drop HDRI"). With Ctrl it is always opened as a scene file
    /// (F3D "Ctrl + drop").
    fn drop_file(&mut self, path: PathBuf, shift: bool, ctrl: bool) {
        let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if shift || (!ctrl && (ext == "hdr" || ext == "exr")) {
            let p = path.to_string_lossy().to_string();
            let _ = self.exec("set_options", json!({"options": {"hdri_file": p}}), true);
            return;
        }
        self.queue(Queued::File(FileRequest::Drop(path)));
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
            ConsoleCmd::Run { name, params } => {
                if FileLoad::supports(&name)
                    && !(self.session.uses_scene_animation()
                        && matches!(name.as_str(), "seek_time" | "jump_to_frame" | "advance_animation"))
                {
                    self.queue(Queued::File(FileRequest::Command { name, params, console: true }));
                } else if matches!(name.as_str(), "remove_filter" | "clear_filters") {
                    self.edit_filters(&name, params);
                } else if CfdJob::supports(&name)
                    || matches!(name.as_str(), "calculate" | "replay" | "run_script" | "coloring_range")
                {
                    self.queue(Queued::ConsoleCommand { name, params });
                } else {
                    let result = self.exec(&name, params, false);
                    if let ("pick", Ok(value)) = (name.as_str(), &result) {
                        self.pick_text = Some(describe_pick(value));
                    }
                    self.show_console_result(result);
                }
            }
            ConsoleCmd::Script(text) => self.queue(Queued::ConsoleScript(text)),
        }
        false
    }

    /// `remove_filter` / `clear_filters`: edit the pipeline now and rebuild the snapshot with a background reload, so
    /// the window does not wait for the files. The history records the edit without rebuild, then the reload.
    fn edit_filters(&mut self, name: &str, mut params: Value) {
        let rebuild = match params.get("rebuild") {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => false,
        };
        if params.get("rebuild").is_none_or(Value::is_boolean) {
            params["rebuild"] = json!(false);
        }
        let result = self.exec(name, params, false);
        let removed = result.as_ref().is_ok_and(|v| v["removed"].as_array().is_some_and(|r| !r.is_empty()));
        self.show_console_result(result);
        if rebuild && removed && !self.session.files.is_empty() {
            self.queue(Queued::File(FileRequest::Command { name: "reload".into(), params: json!({}), console: true }));
        }
    }

    // ---- playback ----

    /// Advance playback by the wall time since the last tick: install a prefetched snapshot or start a load.
    fn tick_playback(&mut self, now: Instant) {
        if self.working {
            // Another file command is running; its result decides what is shown next.
            self.player.hold(now);
            return;
        }
        let tick = self.player.tick(&mut self.session, now);
        if let Some(applied) = &tick.applied {
            log::debug!("playback: {}", result_preview(applied));
            self.dirty = true;
            self.sync_files();
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        }
        if let Some(e) = tick.error {
            self.ui.toast(format!("playback stopped: {e}"), true);
            self.dirty = true;
        }
        if let Some(request) = tick.fetch {
            self.start_prefetch(request);
        }
    }

    fn start_prefetch(&mut self, request: FetchRequest) {
        let proxy = self.proxy.clone();
        let (group, epoch) = (request.group, request.epoch);
        let spawned =
            std::thread::Builder::new().name("igv-prefetch".into()).spawn(move || {
                let fetched =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| request.run())).unwrap_or_else(|_| {
                        Fetched { group, epoch, result: Err(CommandError::new("load_error", "file loader panicked")) }
                    });
                let _ = proxy.send_event(AppEvent::Prefetch(Box::new(fetched)));
            });
        if let Err(e) = spawned {
            let result = Err(CommandError::new("load_error", format!("cannot start loader: {e}")));
            self.player.arrived(Fetched { group, epoch, result }, &self.session);
        }
    }

    fn run_console_script(&mut self, text: &str) -> bool {
        let result = self.session.run_script(text);
        self.dirty = true;
        self.sync_files();
        match result {
            Ok(v) => {
                let out: Vec<&str> = v["output"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
                self.ui.say(if out.is_empty() { "ok".to_string() } else { out.join("\n") }, false);
                v["exit"] == true
            }
            Err(e) => {
                self.ui.say(format!("{}: {}", e.code, e.message), true);
                false
            }
        }
    }

    fn show_console_result(&mut self, result: Result<Value, CommandError>) {
        match result {
            Ok(value) => self.ui.say(result_preview(&value), false),
            Err(e) => self.ui.say(format!("{}: {}", e.code, e.message), true),
        }
    }

    // ---- watch mode ----

    fn poll_files(&mut self) {
        if self.watched.is_empty() || self.working || !self.queue.is_empty() {
            return;
        }
        let cur: Vec<Option<SystemTime>> = self.watched.iter().map(|p| mtime(p)).collect();
        if cur == self.mtimes || cur.iter().any(Option::is_none) {
            return;
        }
        self.mtimes = cur;
        self.queue(Queued::File(FileRequest::Command { name: "reload".into(), params: json!({}), console: false }));
    }

    // ---- input ----

    fn gather(&mut self, ctx: &egui::Context) -> (Vec<(Action, bool)>, Vec<PathBuf>, bool, bool) {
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
            click: if i.pointer.button_clicked(egui::PointerButton::Primary) {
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
            pf.click = None;
            pf.double_click = None;
            pf.middle_click = None;
        }
        self.scrolled_this_frame = pf.scroll_y.abs() > f32::EPSILON;
        actions.extend(
            pointer_actions(&pf, &PointerMode::from_options(&self.session.options)).into_iter().map(|a| (a, false)),
        );
        let (shift, ctrl) = ctx.input(|i| (i.modifiers.shift, i.modifiers.ctrl));
        (actions, drops, shift, ctrl)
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
        if let Some(line) = crate::playback::status_line(&self.session) {
            v.status_lines.push(line);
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
        let name = igv_command::overlay::filename_text(&self.session.files);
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
        if o.animation_progress {
            if self.session.uses_scene_animation() {
                if let Some((lo, hi)) = self.session.scene_animation_range() {
                    let t = self.session.playback.time.unwrap_or(lo).clamp(lo, hi);
                    let span = (hi - lo).max(1e-12);
                    let frac = ((t - lo) / span).clamp(0.0, 1.0) as f32;
                    v.animation_progress = Some((frac, format!("t={t:.2}s / {hi:.2}s")));
                }
            } else {
                let tl = igv_command::Timeline::from_groups(&self.session.groups, self.session.playback.frame_rate);
                if !tl.is_empty() {
                    let cur_pos = self.session.groups.current().and_then(|g| tl.position(g)).unwrap_or(0);
                    let frac = if tl.len() <= 1 {
                        1.0
                    } else if let Some(t) = self.session.playback.time {
                        let span = (tl.end() - tl.start()).max(1e-12);
                        ((t - tl.start()) / span).clamp(0.0, 1.0) as f32
                    } else {
                        cur_pos as f32 / (tl.len() - 1) as f32
                    };
                    let label = if tl.solver_time() {
                        let t = self.session.playback.time.unwrap_or_else(|| tl.time(cur_pos));
                        format!("{}/{}  t={t:.3}", cur_pos + 1, tl.len())
                    } else {
                        format!("{}/{}", cur_pos + 1, tl.len())
                    };
                    v.animation_progress = Some((frac, label));
                }
            }
        }
        if o.scene_hierarchy {
            let s = &self.session.scene;
            let items: Vec<ui::HierarchyItem> = s
                .instances
                .iter()
                .enumerate()
                .map(|(i, inst)| {
                    let detail = match inst.geometry {
                        igv_scene::Geometry::Mesh(mi) => s.meshes.get(mi).map_or_else(
                            || "mesh".into(),
                            |m| {
                                let tris = m.indices.len() / 3;
                                let lines = m.lines.len() / 2;
                                if tris > 0 {
                                    format!("{tris} tris")
                                } else if lines > 0 {
                                    format!("{lines} lines")
                                } else {
                                    format!("{} pts", m.positions.len())
                                }
                            },
                        ),
                        igv_scene::Geometry::Points(pi) => {
                            s.points.get(pi).map_or_else(|| "points".into(), |p| format!("{} pts", p.positions.len()))
                        }
                        igv_scene::Geometry::Field(_) => "radiance field".into(),
                        igv_scene::Geometry::Splats(si) => {
                            s.splats.get(si).map_or_else(|| "splats".into(), |sp| format!("{} splats", sp.len()))
                        }
                    };
                    let item_name = if inst.name.is_empty() { format!("instance[{i}]") } else { inst.name.clone() };
                    ui::HierarchyItem { instance: i, name: item_name, detail, visible: inst.visible }
                })
                .collect();
            let vols: Vec<String> = s
                .volumes
                .iter()
                .enumerate()
                .map(|(i, vol)| {
                    let vname = if vol.name.is_empty() { format!("volume[{i}]") } else { vol.name.clone() };
                    format!("volume: {vname} ({} tets)", vol.tets.len())
                })
                .collect();
            v.hierarchy = Some((name, items, vols));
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

    /// Advance `flow_time` while animated flow is on (from its value when it was turned on, so a `--flow-time` start
    /// holds) and report whether it is on, in which case redraws must continue.
    fn update_flow_time(&mut self) -> bool {
        if !self.session.options.flow_animation {
            self.flow_since = None;
            return false;
        }
        let (since, base) = *self.flow_since.get_or_insert((Instant::now(), self.session.options.flow_time));
        self.session.options.flow_time = base + since.elapsed().as_secs_f32();
        true
    }

    /// Let burning splats burn on, paused or not, and end those that are over. True when that changes the picture.
    fn update_burns(&mut self) -> bool {
        let burns = &mut self.session.options.burns;
        if burns.is_empty() {
            self.burn_since = None;
            return false;
        }
        let now = Instant::now();
        let dt = self.burn_since.map_or(0.0, |t| (now - t).as_secs_f32());
        burns.iter_mut().for_each(|b| b.age += dt);
        burns.retain(|b| b.age < igv_scene::Burn::DURATION);
        self.burn_since = (!burns.is_empty()).then_some(now);
        true
    }

    /// Prepare and present the 3D scene + egui overlay in one command encoder and one `queue.submit`.
    /// During active camera motion or animation, raster frames render straight onto the swapchain texture
    /// (skipping `scene_tex` and the fullscreen blit pass); idle UI redraws reuse `scene_tex`.
    fn render_and_present(
        &mut self,
        g: &mut Gfx,
        ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        textures: &egui::TexturesDelta,
        ppp: f32,
    ) {
        self.session.options.width = g.config.width;
        self.session.options.height = g.config.height;
        let flowing = self.update_flow_time();
        let burning = self.update_burns();
        let animating = self.update_final_shader_time() || flowing || burning;
        let taa_more = !self.session.options.raytracing && g.renderer.taa_converging();

        if !self.session.options.raytracing {
            self.rt.failed = None;
            self.rt.done = 0;
        }
        let mut rtx_handled = false;
        if self.session.options.raytracing && self.rt.failed.is_none() {
            let recreated = g.ensure_scene_tex();
            let changed = self.dirty || recreated || animating || taa_more || self.scene_tex_stale;
            let max = self.session.options.raytracing_samples.max(1);
            if let Some(n) = rt_next_spp(self.rt.done, changed, INTERACTIVE_SPP, max) {
                let saved = (self.session.options.raytracing_samples, self.session.options.filename);
                self.session.options.raytracing_samples = n;
                // The window draws the file name itself.
                self.session.options.filename = false;
                let r = self.session.render_frame(Some("rtx")).map(|o| (o.meta.clone(), o.image.width, o.image.height));
                (self.session.options.raytracing_samples, self.session.options.filename) = saved;
                match r {
                    Ok((meta, w, h)) => {
                        let img = &self.session.last_frame.as_ref().expect("rendered").image;
                        if g.upload_image(&img.rgba8, w, h) {
                            self.rt.done = n;
                            self.last_meta = Some(meta);
                            self.dirty = false;
                            self.scene_tex_stale = false;
                            rtx_handled = true;
                            if n < max {
                                g.window.request_redraw();
                            }
                        } else {
                            self.rt.failed = Some(format!("frame size {w}x{h} does not match the window"));
                            self.rt.done = 0;
                        }
                    }
                    Err(e) => {
                        log::warn!("ray tracing unavailable: {e}");
                        self.ui.toast(format!("ray tracing: {e}"), true);
                        self.rt.failed = Some(e.message);
                        self.rt.done = 0;
                    }
                }
            } else {
                rtx_handled = true;
            }
        }

        let (w, h) = (g.config.width, g.config.height);
        let frame_options: std::borrow::Cow<'_, igv_scene::RenderOptions> = if !rtx_handled {
            if let Some(req) = g.renderer.pending_volume_resample(&self.session.scene, &self.session.options) {
                let key = req.key();
                if self.volume_pending != Some(key) {
                    let proxy = self.proxy.clone();
                    match std::thread::Builder::new().name("igv-volume".into()).spawn(move || {
                        let prepared = req.run();
                        let _ = proxy.send_event(AppEvent::Volume(Box::new(prepared)));
                    }) {
                        Ok(_) => {
                            self.volume_pending = Some(key);
                            self.ui.toast("resampling volume...", false);
                        }
                        Err(e) => {
                            log::warn!("volume resample thread failed: {e}; resampling synchronously");
                        }
                    }
                }
                if self.volume_pending == Some(key) {
                    std::borrow::Cow::Owned(igv_scene::RenderOptions { volume: false, ..self.session.options.clone() })
                } else {
                    std::borrow::Cow::Borrowed(&self.session.options)
                }
            } else {
                std::borrow::Cow::Borrowed(&self.session.options)
            }
        } else {
            std::borrow::Cow::Borrowed(&self.session.options)
        };
        let has_grid_refl = frame_options.grid && frame_options.grid_reflection > 0.0;
        let changed = self.dirty || animating || taa_more || (!rtx_handled && g.renderer.field_refining());
        let interactive_motion = self.drag_ok || self.scrolled_this_frame || animating || taa_more;
        let cache_missing = g.scene_tex.as_ref().is_none_or(|t| t.width != w || t.height != h);

        let (present_action, mark_direct_stale, wanted_render) = if rtx_handled {
            (ScenePresent::BlitCached, false, false)
        } else if has_grid_refl {
            let recreated = g.ensure_scene_tex();
            if changed || recreated || self.scene_tex_stale {
                let view = &g.scene_tex.as_ref().expect("created").view;
                match g.renderer.render_to_view(
                    &self.session.scene,
                    &self.session.camera,
                    &frame_options,
                    view,
                    g.scene_format,
                    w,
                    h,
                ) {
                    Ok(meta) => self.last_meta = Some(meta),
                    Err(e) => self.ui.toast(format!("{}: {e}", e.code()), true),
                }
                self.dirty = false;
                self.scene_tex_stale = false;
            }
            (ScenePresent::BlitCached, false, false)
        } else if changed && interactive_motion {
            (
                ScenePresent::RenderDirect {
                    scene: &self.session.scene,
                    camera: &self.session.camera,
                    options: &frame_options,
                },
                true,
                true,
            )
        } else if changed || self.scene_tex_stale || cache_missing {
            (
                ScenePresent::RenderToCacheAndBlit {
                    scene: &self.session.scene,
                    camera: &self.session.camera,
                    options: &frame_options,
                },
                false,
                true,
            )
        } else {
            (ScenePresent::BlitCached, false, false)
        };

        let (presented, render_result) = g.present_with(present_action, ctx, shapes, textures, ppp);
        if let Some(res) = render_result {
            match res {
                Ok(meta) => {
                    self.last_meta = Some(meta);
                    self.dirty = false;
                    self.scene_tex_stale = mark_direct_stale;
                }
                Err(e) => {
                    self.ui.toast(format!("{}: {e}", e.code()), true);
                    self.dirty = false;
                }
            }
        } else if !presented && wanted_render {
            // Surface was Outdated/Lost before presenting; keep dirty so the next redraw paints it.
            self.dirty = true;
            g.window.request_redraw();
        }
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
        let (actions, drops, shift, ctrl) = self.gather(&ctx);
        for (a, from_key) in actions {
            self.apply(a, from_key, el, &g.window);
        }
        for p in drops {
            self.drop_file(p, shift, ctrl);
        }
        self.pump_queue(el);
        self.sync_ui_text(&ctx);
        if self.title_dirty {
            g.window.set_title(&title_for(&self.session.files, self.title_time));
            self.title_dirty = false;
        }
        let mut view = self.view_info();
        if self.session.options.axes_grid {
            view.axes_labels = igv_render_wgpu::axes_grid::axes_grid_screen_labels(
                &g.renderer.scene_bounds(&self.session.scene),
                &self.session.camera,
                g.config.width,
                g.config.height,
            );
        }
        if !self.session.scene.annotations.is_empty() {
            view.annotations = igv_scene::text::project_annotations(
                &self.session.scene,
                &self.session.camera,
                g.config.width,
                g.config.height,
            );
        }
        view.banners = self.session.scene.banners.clone();
        if !self.session.options.raytracing {
            // The GPU draws the bar itself; its title and value labels are window text, laid out from the same
            // rectangle and colouring range as the frame. Cache by scene revision + scalar options so orbiting does
            // not re-run scalar range resolution twice per frame.
            let key = ScalarBarKey::from(&self.session.scene, &self.session.options, g.config.width, g.config.height);
            if self.scalar_bar_cache.as_ref().is_none_or(|(k, _)| *k != key) {
                let layout = g.renderer.scalar_bar_layout(
                    &self.session.scene,
                    &self.session.options,
                    g.config.width,
                    g.config.height,
                );
                self.scalar_bar_cache = Some((key, layout));
            }
            view.scalar_bar = self.scalar_bar_cache.as_ref().and_then(|(_, l)| l.clone());
        }
        if self.ui.console_open && self.ui.completer.is_none() {
            self.ui.completer = Some(self.build_completer());
        }
        let ui_out = ui::draw(&ctx, &mut self.ui, &view);
        let out = ctx.end_pass();
        if ui_out.close_hierarchy {
            let _ = self.exec("set_options", json!({"options": {"scene_hierarchy": false}}), true);
            g.window.request_redraw();
        }
        for (instances, visible) in ui_out.visibility {
            let _ = self.exec("set_visibility", json!({"instances": instances, "visible": visible}), true);
            g.window.request_redraw();
        }
        if let Some(line) = ui_out.console_line {
            if self.run_console(&line) {
                el.exit();
            } else {
                self.pump_queue(el);
            }
            g.window.request_redraw();
        }

        let rendered = self.dirty;
        let repaint = out.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |v| v.repaint_delay);
        g.egui_state.handle_platform_output(&g.window, out.platform_output);
        self.render_and_present(g, &ctx, out.shapes, &out.textures_delta, out.pixels_per_point);

        if rendered && std::env::var_os("IGV_TIMING").is_some() {
            self.frame_timing();
        }
        if !self.first_frame_done {
            self.first_frame_done = true;
            let ms = self.started.elapsed().as_secs_f64() * 1000.0;
            log::info!("first frame presented {ms:.0} ms after start ({})", g.adapter_name);
            if std::env::var_os("IGV_TIMING").is_some() {
                eprintln!("igv: first frame {ms:.0} ms after event loop start ({})", g.adapter_name);
            }
        }
        let animating = self.final_animating
            || self.flow_since.is_some()
            || self.burn_since.is_some()
            || (!self.session.options.raytracing && (g.renderer.taa_converging() || g.renderer.field_refining()));
        if repaint.is_zero() || animating || (rendered && (self.ui.info || self.session.options.fps)) {
            g.window.request_redraw();
        } else if repaint < Duration::from_secs(3600) {
            let t = Instant::now() + repaint;
            self.egui_wake = Some(self.egui_wake.map_or(t, |w| w.min(t)));
        }
    }
    /// The wgpu backend is registered now, so render-type script commands can run.
    fn run_pending_script(&mut self, el: &ActiveEventLoop) {
        if let Some(script) = self.pending_script.take() {
            let out = run_deferred(&mut self.session, &script);
            for line in &out.output {
                println!("{line}");
            }
            if let Some(error) = out.error {
                eprintln!("igv: error: {error}");
                self.ui.toast(error, true);
            }
            self.dirty = true;
            self.title_dirty = true;
            self.sync_files();
            if out.exit {
                el.exit();
                return;
            }
        }
        if let Some(log_path) = self.pending_interaction_play.take() {
            match self.session.play_interaction_log(&log_path) {
                Ok(report) => {
                    for line in &report.output {
                        println!("{line}");
                    }
                    self.dirty = true;
                    self.title_dirty = true;
                    self.sync_files();
                    if report.exit {
                        el.exit();
                    }
                }
                Err(e) => {
                    let msg = format!("{}: {}", e.code, e.message);
                    eprintln!("igv: error: {msg}");
                    self.ui.toast(msg, true);
                }
            }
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

impl ApplicationHandler<AppEvent> for App<'_> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let o = &self.session.options;
        // F3D --dpi-aware: scale the requested size by the display scale factor.
        let dpi = if o.dpi_aware { el.primary_monitor().map_or(1.0, |m| m.scale_factor()) } else { 1.0 };
        let (w, h) = ((f64::from(o.width) * dpi) as u32, (f64::from(o.height) * dpi) as u32);
        let mut attrs = Window::default_attributes()
            .with_title(title_for(&self.session.files, self.title_time))
            .with_inner_size(PhysicalSize::new(w.clamp(160, 8192), h.clamp(120, 8192)));
        if let Some([x, y]) = crate::userconf::window_position() {
            attrs = attrs.with_position(winit::dpi::PhysicalPosition::new(x, y));
        }
        let window = match el.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.fatal = Some(format!("cannot create window: {e}"));
                el.exit();
                return;
            }
        };
        self.window = Some(window);
        self.startup_timing("native window created");
        self.pump_queue(el);
        if self.fatal.is_none() {
            self.start_graphics(el);
        }
    }

    fn user_event(&mut self, el: &ActiveEventLoop, event: AppEvent) {
        match event {
            #[cfg(windows)]
            AppEvent::Graphics(result) => match result {
                Ok(Some(prepared)) => self.finish_graphics(el, Ok(*prepared)),
                Ok(None) => {
                    self.start_graphics(el);
                    return;
                }
                Err(e) => self.finish_graphics(el, Err(e)),
            },
            AppEvent::Files(ready) => {
                // Startup callbacks can render, so wait until the graphics backend is available.
                if self.gfx.is_none() && matches!(&ready.feedback, LoadFeedback::Startup) {
                    self.pending_startup_files = Some(*ready);
                    return;
                }
                self.working = false;
                self.finish_file_request(el, *ready);
            }
            AppEvent::Cfd(result) => {
                self.working = false;
                let result = result
                    .and_then(|(ready, preview)| self.session.finish_cfd_job(ready).map(|value| (value, preview)));
                match result {
                    Ok((_, Some(preview))) => self.ui.say(preview, false),
                    Ok((value, None)) => {
                        self.dirty |= value["added"] == true;
                        self.show_console_result(Ok(value));
                    }
                    Err(e) => self.show_console_result(Err(e)),
                }
            }
            AppEvent::Prefetch(fetched) => {
                self.player.arrived(*fetched, &self.session);
                // A held clock can go on now.
                if self.session.playback.playing && !self.working {
                    self.tick_playback(Instant::now());
                }
            }
            AppEvent::Volume(prepared) => {
                let key = prepared.key();
                if self.volume_pending.is_some_and(|pending| pending != key) {
                    return;
                }
                if self.volume_pending == Some(key) {
                    self.volume_pending = None;
                }
                if let Some(g) = &mut self.gfx {
                    g.renderer.install_volume_grid(*prepared);
                }
                self.dirty = true;
            }
        }
        if !el.exiting() {
            self.pump_queue(el);
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|window| window.id() != id) {
            return;
        }
        if matches!(&event, WindowEvent::CloseRequested) {
            el.exit();
            return;
        }
        let Some(g) = self.gfx.as_mut() else {
            match event {
                WindowEvent::ModifiersChanged(modifiers) => {
                    self.startup_shift = modifiers.state().shift_key();
                    self.startup_ctrl = modifiers.state().control_key();
                }
                WindowEvent::DroppedFile(path) => self.drop_file(path, self.startup_shift, self.startup_ctrl),
                _ => {}
            }
            return;
        };
        match &event {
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

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if self.gfx.is_none() {
            el.set_control_flow(ControlFlow::Wait);
            return;
        }
        let now = Instant::now();
        if now >= self.next_poll {
            self.next_poll = now + WATCH_PERIOD;
            self.display_rate = self
                .gfx
                .as_ref()
                .and_then(|g| g.window.current_monitor()?.refresh_rate_millihertz())
                .map(|r| f64::from(r) / 1e3);
            self.poll_files();
            if !self.queue.is_empty() && !self.working {
                self.pump_queue(el);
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
        if !self.watched.is_empty() && !self.working {
            wake = Some(wake.map_or(self.next_poll, |w| w.min(self.next_poll)));
        }
        if self.session.playback.playing {
            if now >= self.next_tick {
                let period = Player::period(&self.session, self.display_rate);
                self.next_tick = Player::next_tick(self.next_tick, now, period);
                self.tick_playback(now);
            }
            if self.session.playback.playing {
                wake = Some(wake.map_or(self.next_tick, |w| w.min(self.next_tick)));
            }
        } else {
            self.player.tick(&mut self.session, now);
            // A camera that stands still takes a sharp picture.
            if self.session.options.motion.take().is_some() {
                self.dirty = true;
                if let Some(g) = &self.gfx {
                    g.window.request_redraw();
                }
            }
        }
        el.set_control_flow(wake.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }
}

pub fn run(session: Session, script: Option<DeferredScript>) -> Result<(), String> {
    run_loop(session, script, None)
}

/// Open the desktop immediately, then load the initial files and finish session setup in that order.
pub fn run_with_files<'a>(
    session: Session,
    paths: Vec<PathBuf>,
    script: Option<DeferredScript>,
    after_load: impl FnOnce(&mut Session, Option<&Value>) -> Result<(), CommandError> + 'a,
) -> Result<(), String> {
    run_loop(session, script, Some((paths, Box::new(after_load))))
}

fn run_loop<'a>(
    session: Session,
    script: Option<DeferredScript>,
    startup: Option<(Vec<PathBuf>, AfterStartup<'a>)>,
) -> Result<(), String> {
    let el = EventLoop::<AppEvent>::with_user_event().build().map_err(|e| format!("cannot create event loop: {e}"))?;
    el.set_control_flow(ControlFlow::Wait);
    let mut app = App::new(session, script, el.create_proxy(), startup);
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
