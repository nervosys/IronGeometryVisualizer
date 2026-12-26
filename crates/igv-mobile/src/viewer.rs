//! The render thread, and the handle the host holds.

use crate::{blit::Blit, governor::Governor, motion::Motion};
use igv_command::{Session, encode_png};
use igv_load::ConverterLoader;
use igv_render_wgpu::WgpuRenderer;
use igv_scene::{FormatInfo, LoadError, Loader, Scene};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

/// Makes the wgpu surface of a native view. It runs on the render thread, and again if a second backend is tried.
/// Whatever keeps the native window alive belongs in the closure, which lives as long as the surface.
pub type SurfaceSource = Box<dyn Fn(&wgpu::Instance) -> Result<wgpu::Surface<'static>, String> + Send>;

type Reply = Sender<Result<Value, Failure>>;

/// What went wrong, as `code` (for programs) and `message` (for people).
#[derive(Debug, Clone)]
struct Failure {
    code: String,
    message: String,
}

impl Failure {
    fn new(code: &str, message: impl Into<String>) -> Self {
        Self { code: code.into(), message: message.into() }
    }
}

impl From<igv_command::CommandError> for Failure {
    fn from(e: igv_command::CommandError) -> Self {
        Self { code: e.code, message: e.message }
    }
}

enum Msg {
    Attach { source: SurfaceSource, width: u32, height: u32, refresh_hz: f32 },
    Resize { width: u32, height: u32 },
    Detach { done: Sender<()> },
    Touch,
    Drag { dx: f64, dy: f64 },
    Pinch { dx: f64, dy: f64, zoom: f64 },
    Release { vx: f64, vy: f64 },
    Loaded { path: PathBuf, scene: Box<Scene>, load_ms: f64, reply: Reply },
    Call { name: String, params: Value, reply: Reply },
    Quit,
}

/// Hands a scene that was read on another thread to `Session::open`, so opening a file does all of the session's own
/// bookkeeping without making the render thread wait for the file.
struct Handoff {
    files: ConverterLoader,
    ready: Mutex<Option<(PathBuf, Scene)>>,
}

impl Loader for Handoff {
    fn load(&self, path: &Path) -> Result<Scene, LoadError> {
        self.load_with_options(path, None, &BTreeMap::new())
    }

    fn load_with_options(
        &self,
        path: &Path,
        format: Option<&str>,
        options: &BTreeMap<String, String>,
    ) -> Result<Scene, LoadError> {
        let ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner).take();
        match ready {
            Some((p, scene)) if p == path => Ok(scene),
            _ => self.files.load_with_options(path, format, options),
        }
    }

    fn formats(&self) -> Vec<FormatInfo> {
        self.files.formats()
    }
}

/// A viewer on its own render thread. Every method may be called from any thread. `open` and `call` wait for their
/// result, so the host calls them off its UI thread; the others return at once, except `detach`.
pub struct Viewer {
    tx: Mutex<Sender<Msg>>,
    status: Arc<Mutex<Value>>,
    thread: Option<JoinHandle<()>>,
}

impl Viewer {
    pub fn new() -> Result<Self, String> {
        let (tx, rx) = channel();
        let status = Arc::new(Mutex::new(json!({})));
        let shared = status.clone();
        let thread = std::thread::Builder::new()
            .name("igv-render".into())
            .stack_size(8 << 20)
            .spawn(move || {
                if catch_unwind(AssertUnwindSafe(|| RenderThread::new(shared.clone()).run(&rx))).is_err() {
                    log::error!("the render thread panicked");
                    let mut s = shared.lock().unwrap_or_else(PoisonError::into_inner);
                    s["error"] = json!("the renderer stopped after an internal error");
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self { tx: Mutex::new(tx), status, thread: Some(thread) })
    }

    fn send(&self, msg: Msg) -> bool {
        self.tx.lock().unwrap_or_else(PoisonError::into_inner).send(msg).is_ok()
    }

    /// Starts drawing into a native surface. `refresh_hz` is the display's refresh rate.
    pub fn attach(&self, source: SurfaceSource, width: u32, height: u32, refresh_hz: f32) {
        self.send(Msg::Attach { source, width, height, refresh_hz });
    }

    pub fn resize(&self, width: u32, height: u32) {
        self.send(Msg::Resize { width, height });
    }

    /// Stops drawing. Returns once nothing uses the surface any more, as Android requires.
    pub fn detach(&self) {
        let (done, wait) = channel();
        if self.send(Msg::Detach { done }) {
            let _ = wait.recv();
        }
    }

    /// A finger touched the view.
    pub fn touch(&self) {
        self.send(Msg::Touch);
    }

    /// One finger moved, in pixels.
    pub fn drag(&self, dx: f64, dy: f64) {
        self.send(Msg::Drag { dx, dy });
    }

    /// Two fingers moved, in pixels, and spread by the factor `zoom`.
    pub fn pinch(&self, dx: f64, dy: f64, zoom: f64) {
        self.send(Msg::Pinch { dx, dy, zoom });
    }

    /// The finger left the view, in pixels per second.
    pub fn release(&self, vx: f64, vy: f64) {
        self.send(Msg::Release { vx, vy });
    }

    /// Reads a file on the calling thread and shows it. Returns JSON: `{"ok": stats}` or `{"error": {code, message}}`.
    pub fn open(&self, path: &str) -> String {
        let path = PathBuf::from(path);
        let start = Instant::now();
        let read = catch_unwind(AssertUnwindSafe(|| ConverterLoader::new().load(&path)))
            .unwrap_or_else(|_| Err(LoadError::Parse("the reader failed on this file".into())));
        let scene = match read {
            Ok(s) => Box::new(s),
            Err(e) => return envelope(Err(Failure::new(e.code(), e.to_string()))),
        };
        let load_ms = start.elapsed().as_secs_f64() * 1e3;
        self.ask(|reply| Msg::Loaded { path, scene, load_ms, reply })
    }

    /// Runs one viewer command, `{"name": ..., "params": {...}}`, with the same names as `igv --describe`.
    pub fn call(&self, request: &str) -> String {
        let mut request: Value = match serde_json::from_str(request) {
            Ok(v) => v,
            Err(e) => return envelope(Err(Failure::new("invalid_params", format!("malformed request: {e}")))),
        };
        let Some(name) = request.get("name").and_then(Value::as_str).map(str::to_owned) else {
            return envelope(Err(Failure::new("invalid_params", "the request has no `name`")));
        };
        let params = request.get_mut("params").map_or_else(|| json!({}), Value::take);
        self.ask(|reply| Msg::Call { name, params, reply })
    }

    /// Frame rate, render scale, GPU name and any start-up error, as JSON. Never waits for the render thread's work.
    pub fn status(&self) -> String {
        self.status.lock().unwrap_or_else(PoisonError::into_inner).to_string()
    }

    fn ask(&self, msg: impl FnOnce(Reply) -> Msg) -> String {
        let (reply, answer) = channel();
        self.send(msg(reply));
        envelope(answer.recv().unwrap_or_else(|_| Err(Failure::new("stopped", "the renderer has stopped"))))
    }
}

impl Drop for Viewer {
    fn drop(&mut self) {
        self.send(Msg::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn envelope(result: Result<Value, Failure>) -> String {
    match result {
        Ok(v) => json!({ "ok": v }),
        Err(e) => json!({ "error": { "code": e.code, "message": e.message } }),
    }
    .to_string()
}

/// The device and what was made with it. Kept while the view has no surface, so returning to the app is quick.
struct Gpu {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    renderer: WgpuRenderer,
    blit: Option<Blit>,
}

/// Dropped in this order: the surface before what keeps its window alive.
struct Screen {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    _source: SurfaceSource,
}

struct RenderThread {
    session: Session,
    handoff: Arc<Handoff>,
    gpu: Option<Gpu>,
    screen: Option<Screen>,
    motion: Motion,
    governor: Governor,
    status: Arc<Mutex<Value>>,
    /// The picture is out of date.
    dirty: bool,
    /// The last frame was drawn at a reduced size, so a sharp one is due once movement stops.
    soft: bool,
    last_frame: Option<Instant>,
    frame_ms: f32,
}

impl RenderThread {
    fn new(status: Arc<Mutex<Value>>) -> Self {
        let handoff = Arc::new(Handoff { files: ConverterLoader::new(), ready: Mutex::new(None) });
        Self {
            session: Session::new(handoff.clone()),
            handoff,
            gpu: None,
            screen: None,
            motion: Motion::default(),
            governor: Governor::new(60.0),
            status,
            dirty: true,
            soft: false,
            last_frame: None,
            frame_ms: 0.0,
        }
    }

    fn run(mut self, rx: &Receiver<Msg>) {
        loop {
            // Sleep until there is something to do, then take everything that has arrived: many touches, one frame.
            let mut next = if self.wants_frame() {
                match rx.try_recv() {
                    Ok(m) => Some(m),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => return,
                }
            } else {
                self.last_frame = None;
                match rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => return,
                }
            };
            while let Some(m) = next {
                if matches!(m, Msg::Quit) {
                    return;
                }
                self.handle(m);
                next = rx.try_recv().ok();
            }
            if self.wants_frame() {
                self.frame();
            }
        }
    }

    fn wants_frame(&self) -> bool {
        self.screen.is_some()
            && (self.dirty
                || self.soft
                || self.motion.is_moving()
                || self.session.playback.playing
                || self.session.options.flow_animation
                || self.gpu.as_ref().is_some_and(|g| g.renderer.taa_converging()))
    }

    fn size(&self) -> (u32, u32) {
        self.screen.as_ref().map_or((1, 1), |s| (s.config.width, s.config.height))
    }

    fn handle(&mut self, msg: Msg) {
        let (w, h) = self.size();
        match msg {
            Msg::Attach { source, width, height, refresh_hz } => {
                self.governor = Governor::new(refresh_hz);
                let error = self.attach(source, width.max(1), height.max(1)).err();
                if let Some(e) = &error {
                    log::error!("cannot draw: {e}");
                }
                self.set_status("error", error.map_or(Value::Null, Value::from));
            }
            Msg::Resize { width, height } => self.resize(width, height),
            Msg::Detach { done } => {
                self.screen = None;
                if let Some(g) = &mut self.gpu {
                    g.device.poll(wgpu::Maintain::Wait);
                    g.renderer.flush_pipeline_cache();
                }
                let _ = done.send(());
            }
            Msg::Touch => self.motion.stop(),
            Msg::Drag { dx, dy } => self.motion.drag(dx, dy, w, h),
            Msg::Pinch { dx, dy, zoom } => self.motion.pinch(dx, dy, zoom, h),
            Msg::Release { vx, vy } => self.motion.release(vx, vy, w, h),
            Msg::Loaded { path, scene, load_ms, reply } => {
                *self.handoff.ready.lock().unwrap_or_else(PoisonError::into_inner) = Some((path.clone(), *scene));
                let result = self.guarded(|s| s.open(&path, false).map_err(Failure::from)).map(|mut stats| {
                    stats["load_ms"] = json!(load_ms);
                    stats
                });
                let _ = reply.send(result);
            }
            Msg::Call { name, params, reply } => {
                let result = match name.as_str() {
                    "screenshot" => self.screenshot(&params),
                    "bench" => self.bench(&params),
                    _ => self.guarded(|s| s.execute(&name, params).map_err(Failure::from)),
                };
                let _ = reply.send(result);
            }
            Msg::Quit => {}
        }
    }

    /// Runs `f` on the session. A panic there is an error for the caller, not the end of the viewer.
    fn guarded(&mut self, f: impl FnOnce(&mut Session) -> Result<Value, Failure>) -> Result<Value, Failure> {
        self.motion.stop();
        self.dirty = true;
        let result = catch_unwind(AssertUnwindSafe(|| f(&mut self.session)))
            .unwrap_or_else(|_| Err(Failure::new("internal", "the engine failed on this command")));
        // Commands may set a size of their own; picking and framing here go by the view's.
        self.sync_size();
        result
    }

    fn sync_size(&mut self) {
        if let Some(s) = &self.screen {
            (self.session.options.width, self.session.options.height) = (s.config.width, s.config.height);
        }
    }

    fn attach(&mut self, source: SurfaceSource, width: u32, height: u32) -> Result<(), String> {
        self.screen = None;
        let surface = match &self.gpu {
            Some(g) => source(&g.instance)?,
            None => {
                let (gpu, surface) = open_gpu(&source)?;
                let info = gpu.adapter.get_info();
                self.set_status("gpu", json!(info.name));
                self.set_status("backend", json!(info.backend.to_str()));
                // Screenshots are drawn off screen, on the same device.
                let (d, q) = (gpu.device.clone(), gpu.queue.clone());
                self.session
                    .add_backend_factory("wgpu", Box::new(move || Ok(Box::new(WgpuRenderer::from_device(d, q, info)))));
                self.gpu = Some(gpu);
                surface
            }
        };
        let gpu = self.gpu.as_mut().ok_or("no GPU")?;
        let caps = surface.get_capabilities(&gpu.adapter);
        // The renderer writes sRGB-encoded pixels to a plain format without a conversion per pixel.
        let format = [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Bgra8UnormSrgb,
        ]
        .into_iter()
        .find(|f| caps.formats.contains(f))
        .ok_or("the surface has no 8-bit colour format")?;
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            // Every device has it, and it never draws frames that are not shown.
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
        };
        surface.configure(&gpu.device, &config);
        if gpu.blit.is_none() {
            gpu.renderer.prewarm_window(format, format);
            gpu.blit = Some(Blit::new(&gpu.device, format));
        }
        self.screen = Some(Screen { surface, config, _source: source });
        self.reframe(width, height);
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) {
        let (Some(s), Some(g)) = (&mut self.screen, &self.gpu) else { return };
        if width == 0 || height == 0 || (s.config.width, s.config.height) == (width, height) {
            return;
        }
        (s.config.width, s.config.height) = (width, height);
        s.surface.configure(&g.device, &s.config);
        self.reframe(width, height);
    }

    /// Takes over a new view size. The first size also frames a scene that was opened before there was a view.
    fn reframe(&mut self, width: u32, height: u32) {
        let first = (self.session.options.width, self.session.options.height) != (width, height)
            && self.last_frame.is_none()
            && self.frame_ms == 0.0;
        self.sync_size();
        if first {
            self.session.reset_camera();
        }
        self.dirty = true;
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let interval = self.last_frame.map(|t| now.duration_since(t).as_secs_f32());
        self.last_frame = Some(now);
        let dt = interval.map_or(1.0 / 60.0, f64::from);
        let mut moving = self.motion.apply(&mut self.session.camera, dt);
        moving |= self.play(dt);
        if let Some(dt) = interval {
            self.frame_ms = if self.frame_ms == 0.0 { dt * 1e3 } else { self.frame_ms * 0.9 + dt * 1e2 };
            if moving {
                self.governor.record(dt * 1e3);
            }
        }
        let scale = if moving { self.governor.scale() } else { 1.0 };
        self.dirty = false;
        self.soft = scale < 1.0;
        if let Err(e) = self.draw(scale) {
            log::warn!("frame: {e}");
            self.set_status("error", json!(e));
        }
        let status = json!({ "fps": if self.frame_ms > 0.0 { 1e3 / self.frame_ms } else { 0.0 }, "scale": scale });
        let mut s = self.status.lock().unwrap_or_else(PoisonError::into_inner);
        (s["fps"], s["scale"]) = (status["fps"].clone(), status["scale"].clone());
    }

    /// Moves animations on by `dt` seconds. True while something plays.
    fn play(&mut self, dt: f64) -> bool {
        let s = &mut self.session;
        if s.playback.playing && s.advance_scene_animation(dt).is_none() {
            // Only animations inside the file play here; snapshots on disk would stall the render thread.
            s.playback.playing = false;
        }
        if s.options.flow_animation {
            s.options.flow_time += dt as f32;
        }
        s.playback.playing || s.options.flow_animation
    }

    /// Turns the camera once around the scene and times every frame, waiting for the GPU after each, so the display's
    /// refresh rate does not hide what a frame costs.
    fn bench(&mut self, params: &Value) -> Result<Value, Failure> {
        let frames = params.get("frames").and_then(Value::as_u64).unwrap_or(120).clamp(1, 2000) as usize;
        let no_view = || Failure::new("invalid_state", "there is no view to draw in");
        let screen = self.screen.as_ref().ok_or_else(no_view)?;
        let gpu = self.gpu.as_mut().ok_or_else(no_view)?;
        let (w, h, format) = (screen.config.width, screen.config.height, screen.config.format);
        let target = gpu.blit.as_mut().ok_or_else(no_view)?.target(&gpu.device, w, h);
        let mut camera = self.session.camera;
        let mut ms = Vec::with_capacity(frames);
        // The first frames upload the scene and compile pipelines.
        for i in 0..frames + 3 {
            let start = Instant::now();
            camera.orbit(360.0 / frames as f64, 0.0);
            let s = &self.session;
            gpu.renderer
                .render_to_view(&s.scene, &camera, &s.options, &target, format, w, h)
                .map_err(|e| Failure::new("render", e.to_string()))?;
            gpu.device.poll(wgpu::Maintain::Wait);
            if i >= 3 {
                ms.push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        self.dirty = true;
        ms.sort_by(f64::total_cmp);
        let at = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
        Ok(json!({ "frames": frames, "width": w, "height": h, "median_ms": at(0.5), "p95_ms": at(0.95) }))
    }

    fn draw(&mut self, scale: f32) -> Result<(), String> {
        let (Some(screen), Some(gpu)) = (&self.screen, &mut self.gpu) else { return Ok(()) };
        let Some(blit) = &mut gpu.blit else { return Ok(()) };
        let frame = match screen.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                screen.surface.configure(&gpu.device, &screen.config);
                self.dirty = true;
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => {
                self.dirty = true;
                return Ok(());
            }
            Err(e) => return Err(e.to_string()),
        };
        let view = frame.texture.create_view(&Default::default());
        let (w, h, format) = (screen.config.width, screen.config.height, screen.config.format);
        let s = &self.session;
        let drawn = if scale < 1.0 {
            let (rw, rh) = (((w as f32 * scale) as u32).max(1), ((h as f32 * scale) as u32).max(1));
            let target = blit.target(&gpu.device, rw, rh);
            let done = gpu.renderer.render_to_view(&s.scene, &s.camera, &s.options, &target, format, rw, rh);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            blit.draw(&mut encoder, &view);
            gpu.queue.submit([encoder.finish()]);
            done
        } else {
            gpu.renderer.render_to_view(&s.scene, &s.camera, &s.options, &view, format, w, h)
        };
        frame.present();
        drawn.map(|_| ()).map_err(|e| e.to_string())
    }

    /// Writes the picture as a PNG file to `path`.
    fn screenshot(&mut self, params: &Value) -> Result<Value, Failure> {
        let path = params
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| Failure::new("invalid_params", "path is required"))?
            .to_owned();
        self.guarded(move |s| {
            let image = &s.render_frame(Some("wgpu"))?.image;
            let png = encode_png(image)?;
            std::fs::write(&path, png).map_err(|e| Failure::new("io", format!("{path}: {e}")))?;
            Ok(json!({ "path": path }))
        })
    }

    fn set_status(&self, key: &str, value: Value) {
        self.status.lock().unwrap_or_else(PoisonError::into_inner)[key] = value;
    }
}

/// Opens the first backend that can draw on the surface: Vulkan or Metal, then OpenGL ES.
fn open_gpu(source: &SurfaceSource) -> Result<(Gpu, wgpu::Surface<'static>), String> {
    let mut why = String::from("no GPU driver found");
    for backends in igv_render_wgpu::backend_preference() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            flags: igv_render_wgpu::instance_flags(),
            ..Default::default()
        });
        let surface = match source(&instance) {
            Ok(s) => s,
            Err(e) => {
                why = format!("{backends:?}: {e}");
                continue;
            }
        };
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
        })) else {
            continue;
        };
        let made = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("igv-mobile"),
                required_features: igv_render_wgpu::required_features(&adapter),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ));
        let (device, queue) = match made {
            Ok(d) => d,
            Err(e) => {
                why = format!("{}: {e}", adapter.get_info().name);
                continue;
            }
        };
        device.on_uncaptured_error(Box::new(|e| log::error!("wgpu: {e}")));
        let (device, queue) = (Arc::new(device), Arc::new(queue));
        let renderer = WgpuRenderer::from_device(device.clone(), queue.clone(), adapter.get_info());
        return Ok((Gpu { instance, adapter, device, queue, renderer, blit: None }, surface));
    }
    Err(why)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Value {
        serde_json::from_str(s).unwrap()
    }

    const TRIANGLE: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

    #[test]
    fn opens_a_file_without_a_surface() {
        let path = std::env::temp_dir().join(format!("igv-mobile-{}.obj", std::process::id()));
        std::fs::write(&path, TRIANGLE).unwrap();
        let v = Viewer::new().unwrap();
        let r = parse(&v.open(path.to_str().unwrap()));
        std::fs::remove_file(&path).unwrap();
        assert!(r["ok"]["load_ms"].is_number(), "{r}");
        let scene = parse(&v.call(r#"{"name":"stats"}"#));
        assert_eq!(scene["ok"]["triangles"], 1, "{scene}");
    }

    #[test]
    fn errors_come_back_as_json() {
        let v = Viewer::new().unwrap();
        assert!(parse(&v.open("no/such/file.glb"))["error"]["code"].is_string());
        assert_eq!(parse(&v.call("{"))["error"]["code"], "invalid_params");
        assert_eq!(parse(&v.call("{}"))["error"]["code"], "invalid_params");
        assert!(parse(&v.call(r#"{"name":"no_such_command"}"#))["error"]["message"].is_string());
        // and the viewer still works
        assert!(parse(&v.call(r#"{"name":"stats"}"#))["ok"].is_object());
    }

    #[test]
    fn touches_without_a_surface_do_no_harm() {
        let v = Viewer::new().unwrap();
        v.touch();
        v.drag(10.0, 10.0);
        v.pinch(1.0, 1.0, 1.1);
        v.release(1e9, -1e9);
        v.resize(0, 0);
        v.detach();
        assert!(parse(&v.call(r#"{"name":"stats"}"#))["ok"].is_object());
    }
}
