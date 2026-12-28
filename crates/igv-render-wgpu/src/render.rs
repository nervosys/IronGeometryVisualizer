//! The renderer: device management, per-frame preparation and pass encoding.

use crate::axes_grid::{self, axes_grid_segments};
use crate::colormap;
use crate::env::{self, Env, EnvImage, IblGpu};
use crate::final_shader::{FinalParams, FinalShaderGpu};
use crate::gpu_types::*;
use crate::mipmap::MipGen;
use crate::pipelines::*;
use crate::scalar_bar::{self, ScalarBarLayout};
use crate::scene_gpu::*;
use crate::splats::{self, SplatRenderer};
use crate::volume::{self, VolumeRenderer};
use glam::{DMat3, DMat4, DQuat, DVec3};
use igv_scene::{
    Aabb, AntiAliasing, BackfaceType, BlendingMode, Camera, ColorComponent, FrameMeta, Geometry, Image, LightKind,
    PointSprites, RenderBackend, RenderError, RenderOptions, RenderOutput, Scene, ToneMapping,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use wgpu::util::DeviceExt;

static NEXT_RES_ID: AtomicU64 = AtomicU64::new(1);

fn next_res_id() -> u64 {
    NEXT_RES_ID.fetch_add(1, Ordering::Relaxed)
}

const SHADOW_SIZE: u32 = 2048;
/// Every how many points one has its depth drawn first (`CLOUD_SAMPLE` in points.wgsl).
const CLOUD_SAMPLE: u32 = 8;
/// The point size in pixels from which that is done, and the fewest points.
const CLOUD_DEPTH_SIZE: f32 = 8.0;
const CLOUD_DEPTH_COUNT: u32 = 100_000;
/// F3D's default HDRI as ambient light is used at full strength.
const DEFAULT_ENV_INTENSITY: f32 = 1.0;
/// Key light of the default light kit as radiance divided by pi. `vtkLightKit`'s key intensity is 0.75, and VTK's
/// PBR shader divides the Lambert term by pi without scaling the light up by it.
const KIT_KEY_INTENSITY: f32 = 0.75 * std::f32::consts::FRAC_1_PI;
/// Head light as a fraction of the key light (`vtkLightKit`'s key-to-head ratio of 3).
const KIT_HEAD_RATIO: f32 = 1.0 / 3.0;

struct Tex {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
}

fn make_tex(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Tex {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    Tex { tex, view }
}

struct AoTargets {
    id: u64,
    raw: Tex,
    blur: Tex,
    blur_bg: wgpu::BindGroup,
}

struct BlurTargets {
    bg: Tex,
    vert: Tex,
    diag: Tex,
    dir_bg: wgpu::BindGroup,
    rhomboid_bg: wgpu::BindGroup,
}

/// Time for a radiance field to take in the window while the view changes, in ms.
const FIELD_FRAME_MS: f64 = 30.0;

struct Targets {
    id: u64,
    w: u32,
    h: u32,
    hdr: Tex,
    depth: Tex,
    ldr: Tex,
    hdr_bg: wgpu::BindGroup,
    final_ldr_bg: wgpu::BindGroup,
    depth_tex_bg: wgpu::BindGroup,
    oit: Option<(Tex, Tex, wgpu::BindGroup)>,
    ao: Option<AoTargets>,
    blur: Option<BlurTargets>,
}

struct GrowBuf {
    id: u64,
    buf: wgpu::Buffer,
    size: u64,
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct EnvKey {
    path: String,
    mtime: Option<std::time::SystemTime>,
}

const TAA_WINDOW_SAMPLES: u32 = 16;
const TAA_OFFSCREEN_SAMPLES: u32 = 8;

struct TaaBgs {
    ldr_gen: u64,
    prev_taa: wgpu::BindGroup,
    curr_taa: wgpu::BindGroup,
    prev_final: wgpu::BindGroup,
    curr_final: wgpu::BindGroup,
}

struct TaaState {
    prev: Tex,
    curr: Tex,
    w: u32,
    h: u32,
    frame: u32,
    key: u64,
    bgs: Option<TaaBgs>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct EnvBgKey {
    env_id: u64,
    shadow_gen: u64,
    ao_gen: u64,
    cmap_id: u64,
    ov_ids: [u64; 5],
}

#[derive(Default)]
struct FrameScratch {
    entries: Vec<MeshEntry>,
    uniforms: Vec<DrawUniform>,
    aux: Vec<Aux>,
    splat_pending: Vec<splats::Pending>,
    insts: Vec<InstanceData>,
    shadow_insts: Vec<InstanceData>,
    opaque_runs: Vec<Run>,
    trans_runs: Vec<Run>,
    shadow_runs: Vec<Run>,
    draw_staging: Vec<u8>,
}

impl FrameScratch {
    fn clear(&mut self) {
        self.entries.clear();
        self.uniforms.clear();
        self.aux.clear();
        self.splat_pending.clear();
        self.insts.clear();
        self.shadow_insts.clear();
        self.opaque_runs.clear();
        self.trans_runs.clear();
        self.shadow_runs.clear();
    }
}

fn halton(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    let b = f64::from(base);
    while index > 0 {
        f /= b;
        r += f * f64::from(index % base);
        index /= base;
    }
    r
}

fn taa_key(scene: &Scene, camera: &Camera, options: &RenderOptions, w: u32, h: u32) -> u64 {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(&scene.revision.to_le_bytes());
    buf.extend_from_slice(&w.to_le_bytes());
    buf.extend_from_slice(&h.to_le_bytes());
    for v in camera.eye().to_array().into_iter().chain(camera.target().to_array()).chain(camera.up().to_array()) {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    match camera.projection {
        igv_scene::Projection::Perspective { fov_y_deg } => {
            buf.push(0);
            buf.extend_from_slice(&fov_y_deg.to_bits().to_le_bytes());
        }
        igv_scene::Projection::Orthographic { height } => {
            buf.push(1);
            buf.extend_from_slice(&height.to_bits().to_le_bytes());
        }
    }
    buf.extend_from_slice(format!("{options:?}").as_bytes());
    igv_scene::fnv1a(&buf)
}

struct MeshEntry {
    geom: usize,
    mat: usize,
    translucent: bool,
    double_sided: bool,
    in_frustum: bool,
    view_z: f32,
    data: InstanceData,
    shadow_mv: [[f32; 4]; 4],
}

/// Six view-space frustum planes extracted from the reverse-Z projection matrix (`z_clip in [0, w_clip]`).
/// Each plane `(a, b, c, d)` keeps points with `a*x + b*y + c*z + d >= 0`.
#[derive(Clone, Copy)]
struct Frustum {
    planes: [[f64; 4]; 6],
}

impl Frustum {
    fn from_proj(proj: &DMat4) -> Self {
        let row = |k: usize| [proj.col(0)[k], proj.col(1)[k], proj.col(2)[k], proj.col(3)[k]];
        let add = |a: [f64; 4], b: [f64; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f64; 4], b: [f64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        Self {
            planes: [
                add(r3, r0), // left:   x + w >= 0
                sub(r3, r0), // right:  w - x >= 0
                add(r3, r1), // bottom: y + w >= 0
                sub(r3, r1), // top:    w - y >= 0
                r2,          // far:    z >= 0 (reverse-Z)
                sub(r3, r2), // near:   w - z >= 0 (reverse-Z)
            ],
        }
    }

    /// Conservative Arvo AABB-in-frustum test: transforms `local` by `mv` into a view-space AABB, expands by `pad`,
    /// and returns `false` only when the entire box lies strictly outside at least one plane.
    fn intersects_local_aabb(&self, local: &Aabb, mv: &DMat4, pad: f64) -> bool {
        if local.is_empty() || !mv.is_finite() {
            return true;
        }
        let mut vmin = mv.w_axis.truncate().to_array();
        let mut vmax = vmin;
        for j in 0..3 {
            let col = mv.col(j).truncate().to_array();
            let lo = local.min[j];
            let hi = local.max[j];
            for i in 0..3 {
                let a = col[i] * lo;
                let b = col[i] * hi;
                vmin[i] += a.min(b);
                vmax[i] += a.max(b);
            }
        }
        if pad > 0.0 {
            for i in 0..3 {
                vmin[i] -= pad;
                vmax[i] += pad;
            }
        }
        for [nx, ny, nz, d] in self.planes {
            let px = if nx >= 0.0 { vmax[0] } else { vmin[0] };
            let py = if ny >= 0.0 { vmax[1] } else { vmin[1] };
            let pz = if nz >= 0.0 { vmax[2] } else { vmin[2] };
            if nx * px + ny * py + nz * pz + d < 0.0 {
                return false;
            }
        }
        true
    }
}

struct Run {
    geom: usize,
    mat: usize,
    first: u32,
    count: u32,
    double_sided: bool,
}

enum AuxKind {
    PointChunk {
        set: usize,
        chunk: usize,
        first: u32,
        end: u32,
    },
    MeshPoints {
        mesh: usize,
    },
    /// `flow`: bind the mesh's flow parameter (animated dashes) instead of the dummy.
    Segments {
        mesh: usize,
        edges: bool,
        flow: bool,
    },
}

struct Aux {
    kind: AuxKind,
    offset: u32,
    scalar: bool,
}

/// The raster PBR renderer.
pub struct WgpuRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_info: wgpu::AdapterInfo,
    max_texture_dim: u32,
    max_buffer: u64,
    max_storage_binding: u64,
    uniform_align: u64,
    layouts: Layouts,
    defaults: Defaults,
    pipes: Pipelines,
    mipgen: MipGen,
    ibl: IblGpu,
    scene_gpu: Option<SceneGpu>,
    bounds_cache: Option<(u64, Aabb)>,
    local_bounds: Option<(u64, igv_scene::scene::LocalBounds)>,
    default_env: Option<Arc<Env>>,
    env_cache: Vec<(EnvKey, Arc<Env>)>,
    cmaps: HashMap<String, (u64, wgpu::Texture, wgpu::TextureView)>,
    /// Colour maps that failed to resolve (keyed like `cmaps`; the entry holds the default map instead) and why.
    cmap_errors: HashMap<String, String>,
    /// Key in `cmaps` of the map used by the current frame.
    cmap_key: String,
    /// Images of the `--texture-*` overrides, by `path|srgb` (`None`: failed to load).
    override_tex: HashMap<String, Option<(u64, wgpu::Texture, wgpu::TextureView)>>,
    scalar_cache: Option<(u64, Option<(f32, f32)>)>,
    /// Group 3 of line draws without a flow parameter.
    flow_dummy_bg: wgpu::BindGroup,
    /// Static bind groups for persistent uniform buffers.
    grid_bg: wgpu::BindGroup,
    axes_grid_bg: wgpu::BindGroup,
    /// Cached per-resource-generation bind groups (avoiding per-frame `create_bind_group`).
    frame_bgs: Option<(u64, wgpu::BindGroup, wgpu::BindGroup)>,
    env_bg_cache: Option<(EnvBgKey, wgpu::BindGroup)>,
    cmap_bg_cache: Option<(u64, wgpu::BindGroup)>,
    sky_bg_cache: Option<(u64, wgpu::BindGroup)>,
    targets: Option<Targets>,
    shadow: Option<(u64, Tex)>,
    /// Fingerprint of the shadow map contents currently stored in `shadow`; skips re-rendering on orbit when unchanged.
    shadow_cache_key: Option<u64>,
    last_shadow_cached: bool,
    frame_buf: wgpu::Buffer,
    shadow_frame_buf: wgpu::Buffer,
    /// Render targets for temporal anti-aliasing (`--anti-aliasing=taa`): ping-pong history + convergence state.
    taa: Option<TaaState>,
    taa_buf: wgpu::Buffer,
    post_buf: wgpu::Buffer,
    bokeh_buf: wgpu::Buffer,
    grid_buf: wgpu::Buffer,
    axes_grid_buf: wgpu::Buffer,
    /// Set while drawing the grid-reflection pass: reflects every instance through the grid plane.
    mirror: Option<DMat4>,
    draw_buf: Option<GrowBuf>,
    inst_buf: Option<GrowBuf>,
    shadow_inst_buf: Option<GrowBuf>,
    offscreen: Option<(Tex, u32, u32)>,
    readback: Option<GrowBuf>,
    splats: SplatRenderer,
    fields: crate::field::FieldRenderer,
    /// The view the window showed last, and how long a field takes at full resolution, in ms.
    field_view: Option<(Camera, u64, [u32; 2])>,
    field_cost: Arc<std::sync::atomic::AtomicU32>,
    field_refining: u32,
    splat_gpu_default: bool,
    /// Volume rendering (F3D `--volume`): resampled grid cache and the ray-marching pass.
    volumes: VolumeRenderer,
    /// Compiled `--final-shader`, rebuilt when the source text changes.
    final_shader: Option<FinalShaderGpu>,
    /// Image the normal final pass writes when a final shader runs: (texture, render view, raw non-sRGB view, w, h, format).
    final_tex: Option<FinalTex>,
    lens: Option<crate::lens::Lens>,
    /// Final shader source that failed to compile, with the error (not recompiled until the source changes).
    final_shader_failed: Option<(String, String)>,
    /// Persistent per-frame scratch buffers (reused across frames to avoid heap allocations).
    scratch: FrameScratch,
    /// Number of visible scene instances skipped by view-frustum culling on the most recent frame.
    last_culled_instances: u32,
}

type FinalTex = (wgpu::Texture, wgpu::TextureView, wgpu::TextureView, u32, u32, wgpu::TextureFormat);

/// Current and peak working set in MB (Windows only; used by the `IGV_TIMING` stage prints).
#[cfg(windows)]
fn working_set_mb() -> (f64, f64) {
    #[repr(C)]
    struct Pmc {
        cb: u32,
        page_faults: u32,
        peak_ws: usize,
        ws: usize,
        rest: [usize; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Pmc, cb: u32) -> i32;
        fn GetCurrentProcess() -> isize;
    }
    let mut c = Pmc { cb: std::mem::size_of::<Pmc>() as u32, page_faults: 0, peak_ws: 0, ws: 0, rest: [0; 6] };
    // SAFETY: plain FFI with a correctly sized, initialised struct.
    unsafe {
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) != 0 {
            return (c.ws as f64 / 1048576.0, c.peak_ws as f64 / 1048576.0);
        }
    }
    (0.0, 0.0)
}
#[cfg(not(windows))]
fn working_set_mb() -> (f64, f64) {
    (0.0, 0.0)
}

/// Stage timing on stderr when `IGV_TIMING` is set.
fn tm(label: &str, t0: Instant) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("IGV_TIMING").is_some()) {
        let (ws, peak) = working_set_mb();
        eprintln!(
            "igv timing: gpu {label} +{:.1} ms (ws {ws:.0} MB, peak {peak:.0} MB)",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// GPU backend sets to try, in order. `WGPU_BACKEND` (e.g. "vulkan", "dx12") overrides.
///
/// Initialising one backend is much faster than several: on Windows with an NVIDIA GPU, Vulkan alone reaches a
/// device in ~0.2 s, DX12 alone in ~0.5 s, and both together take longer than either. So the platform's fastest
/// backend is tried first and the rest only when it yields no adapter.
pub fn backend_preference() -> Vec<wgpu::Backends> {
    if let Some(b) = wgpu::Backends::from_env().filter(|b| !b.is_empty()) {
        return vec![b];
    }
    if cfg!(target_vendor = "apple") {
        vec![wgpu::Backends::METAL, wgpu::Backends::VULKAN]
    } else {
        vec![wgpu::Backends::VULKAN, wgpu::Backends::DX12 | wgpu::Backends::METAL | wgpu::Backends::GL]
    }
}

/// Instance flags for wgpu initialization. External GPU SDK validation layers are off by default for fast
/// cold-start and low-overhead rendering; set `IGV_WGPU_VALIDATION=1` to enable them.
pub fn instance_flags() -> wgpu::InstanceFlags {
    if std::env::var_os("IGV_WGPU_VALIDATION").is_some() {
        wgpu::InstanceFlags::VALIDATION | wgpu::InstanceFlags::DEBUG
    } else {
        wgpu::InstanceFlags::empty()
    }
}

/// While alive, the Vulkan loader starts only NVIDIA's driver. By default it starts every installed one, and on a PC
/// that also has an integrated GPU the second takes ~40 ms to be passed over. If this finds no GPU, the caller
/// looks again without the limit.
#[cfg(windows)]
struct OnlyNvidiaDriver;

#[cfg(windows)]
impl OnlyNvidiaDriver {
    const VAR: &str = "VK_LOADER_DRIVERS_SELECT";

    /// `None` when the user already chooses the backend or drivers, or NVIDIA's driver is not installed.
    fn new() -> Option<Self> {
        let chosen = [Self::VAR, "VK_LOADER_DRIVERS_DISABLE", "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "WGPU_BACKEND"];
        if chosen.iter().any(|v| std::env::var_os(v).is_some()) {
            return None;
        }
        let system = std::path::PathBuf::from(std::env::var_os("SystemRoot")?).join("System32");
        if !system.join("nvapi64.dll").exists() {
            return None;
        }
        // SAFETY: changing the environment is safe on Windows, also with other threads running.
        unsafe { std::env::set_var(Self::VAR, "*nv-vk64*") };
        Some(Self)
    }
}

#[cfg(windows)]
impl Drop for OnlyNvidiaDriver {
    fn drop(&mut self) {
        // SAFETY: as above.
        unsafe { std::env::remove_var(Self::VAR) };
    }
}

/// Optional adapter features requested by IGV (currently hardware pipeline caching when supported).
pub fn required_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut wanted = wgpu::Features::PIPELINE_CACHE;
    if std::env::var_os("IGV_TIMING").is_some() {
        wanted |= wgpu::Features::TIMESTAMP_QUERY;
    }
    adapter.features() & wanted
}

fn validate_interactive() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) || std::env::var_os("IGV_WGPU_VALIDATION").is_some())
}

impl WgpuRenderer {
    /// Headless: create instance, adapter and device (high-performance adapter; Vulkan, DX12 or Metal).
    pub fn new_headless() -> Result<Self, RenderError> {
        let t0 = std::time::Instant::now();
        let timing = std::env::var_os("IGV_TIMING").is_some();
        let flags = instance_flags();
        let mut found = None;
        let mut tries: Vec<(wgpu::Backends, bool)> = backend_preference().into_iter().map(|b| (b, false)).collect();
        if cfg!(windows) {
            tries.insert(0, (wgpu::Backends::VULKAN, true));
        }
        for (backends, _nvidia_only) in tries {
            #[cfg(windows)]
            let limit = if _nvidia_only {
                let Some(l) = OnlyNvidiaDriver::new() else { continue };
                Some(l)
            } else {
                None
            };
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends, flags, ..Default::default() });
            #[cfg(windows)]
            drop(limit);
            if timing {
                eprintln!("igv timing: wgpu instance {backends:?} {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            if let Some(a) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })) {
                found = Some(a);
                break;
            }
        }
        let adapter =
            found.ok_or_else(|| RenderError::NoAdapter("no Vulkan, DX12, Metal or GL adapter found".into()))?;
        let info = adapter.get_info();
        if timing {
            eprintln!(
                "igv timing: adapter {:.1} ms ({:?} {})",
                t0.elapsed().as_secs_f64() * 1e3,
                info.backend,
                info.name
            );
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("igv-render-wgpu"),
                required_features: required_features(&adapter),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| RenderError::NoAdapter(format!("device creation failed on {}: {e}", info.name)))?;
        if timing {
            eprintln!("igv timing: device {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut r = Self::from_device(Arc::new(device), Arc::new(queue), info);
        // This runs on a thread while the scene loads, so the pipelines and environment the default frame needs are
        // built off the critical path (the first frame then only uploads and draws).
        r.prewarm_default_frame();
        if timing {
            eprintln!("igv timing: renderer ready {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(r)
    }

    /// Share an existing device (the windowed app and Physicality's GUI create their own).
    pub fn from_device(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>, adapter_info: wgpu::AdapterInfo) -> Self {
        let limits = device.limits();
        let layouts = Layouts::new(&device);
        let splats = SplatRenderer::new(&device, &queue);
        let fields = crate::field::FieldRenderer::new(&device);
        let volumes = VolumeRenderer::new(&device);
        let defaults = Defaults::new(&device, &queue);
        let mk = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let uni = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let frame_buf = mk("frame", std::mem::size_of::<FrameUniform>() as u64, uni);
        let shadow_frame_buf = mk("shadow frame", std::mem::size_of::<FrameUniform>() as u64, uni);
        let post_buf = mk("post params", std::mem::size_of::<PostParams>() as u64, uni);
        let taa_buf = mk("taa params", std::mem::size_of::<PostParams>() as u64, uni);
        let bokeh_buf = mk("bokeh params", std::mem::size_of::<PostParams>() as u64, uni);
        let grid_buf = mk("grid", std::mem::size_of::<GridUniform>() as u64, uni);
        let axes_grid_buf = mk("axes grid", std::mem::size_of::<AxesGridUniform>() as u64, uni);
        let flow_dummy_bg = flow_bind_group(&device, &layouts.flow, &defaults.dummy_storage);
        let grid_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grid bg"),
            layout: &layouts.grid,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: grid_buf.as_entire_binding() }],
        });
        let axes_grid_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("axes grid bg"),
            layout: &layouts.axes_grid,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: axes_grid_buf.as_entire_binding() }],
        });
        let pipes = Pipelines::new(&device, &adapter_info);
        let splat_gpu_default = !matches!(std::env::var("IGV_SPLAT_SORT").as_deref(), Ok("cpu"));
        Self {
            mipgen: MipGen::new(&device),
            ibl: IblGpu::new(&device),
            max_texture_dim: limits.max_texture_dimension_2d,
            max_buffer: limits.max_buffer_size,
            max_storage_binding: u64::from(limits.max_storage_buffer_binding_size),
            uniform_align: u64::from(limits.min_uniform_buffer_offset_alignment).max(16),
            device,
            queue,
            adapter_info,
            layouts,
            defaults,
            pipes,
            scene_gpu: None,
            bounds_cache: None,
            local_bounds: None,
            default_env: None,
            env_cache: Vec::new(),
            cmaps: HashMap::new(),
            cmap_errors: HashMap::new(),
            cmap_key: String::new(),
            override_tex: HashMap::new(),
            scalar_cache: None,
            flow_dummy_bg,
            grid_bg,
            axes_grid_bg,
            frame_bgs: None,
            env_bg_cache: None,
            cmap_bg_cache: None,
            sky_bg_cache: None,
            targets: None,
            shadow: None,
            shadow_cache_key: None,
            last_shadow_cached: false,
            frame_buf,
            shadow_frame_buf,
            taa: None,
            taa_buf,
            post_buf,
            bokeh_buf,
            grid_buf,
            axes_grid_buf,
            mirror: None,
            draw_buf: None,
            inst_buf: None,
            shadow_inst_buf: None,
            offscreen: None,
            readback: None,
            final_shader: None,
            final_tex: None,
            lens: None,
            final_shader_failed: None,
            scratch: FrameScratch::default(),
            last_culled_instances: 0,
            fields,
            field_view: None,
            field_cost: Arc::default(),
            field_refining: 1,
            splats,
            splat_gpu_default,
            volumes,
        }
    }

    /// Host time (ms) of the last frame that depth-sorted gaussian splats, and how many splats it sorted.
    pub fn last_splat_sort(&self) -> (f64, usize) {
        (self.splats.last_sort_ms, self.splats.last_sorted)
    }

    /// Choose the GPU (default) or CPU splat sort; `IGV_SPLAT_SORT=cpu` selects the CPU path at start-up.
    pub fn set_splat_gpu_sort(&mut self, on: bool) {
        self.splat_gpu_default = on;
        self.splats.set_gpu_sort(on);
    }

    /// Test hook: how many splat sets were uploaded so far. Not API.
    #[doc(hidden)]
    pub fn __splat_uploads(&self) -> u64 {
        self.splats.uploads
    }

    /// Test hook: the GPU splat order of `sd` and the average sort time in ms. Not API.
    #[doc(hidden)]
    pub fn __gpu_splat_order(
        &self,
        sd: &igv_scene::SplatData,
        zrow: [f32; 4],
        ortho: bool,
        iters: u32,
    ) -> Option<(Vec<u32>, f64)> {
        crate::gpu_sort::sort_blocking(&self.device, &self.queue, sd, zrow, ortho, iters)
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// World bounds shared by raster passes and viewport overlays. Camera and option changes reuse the scan.
    pub fn scene_bounds(&mut self, scene: &Scene) -> Aabb {
        if let Some((revision, bounds)) = self.bounds_cache
            && revision == scene.revision
        {
            return bounds;
        }
        // Where things are changes on every frame of an animation; what they are does not.
        if self.local_bounds.as_ref().is_none_or(|(content, _)| *content != scene.content_revision) {
            self.local_bounds = Some((scene.content_revision, scene.local_bounds()));
        }
        let bounds = self.local_bounds.as_ref().map_or(Aabb::EMPTY, |(_, local)| scene.bounds_within(local));
        self.bounds_cache = Some((scene.revision, bounds));
        bounds
    }

    /// Hardware pipeline cache shared across pipelines on this device, if supported.
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipes.cache()
    }

    /// Persist any newly compiled pipelines to the on-disk hardware pipeline cache now.
    pub fn flush_pipeline_cache(&mut self) {
        self.pipes.flush_cache();
    }

    /// Encode a 3D frame into a caller-supplied `CommandEncoder` targeting `view` (any common 8-bit sRGB/unorm
    /// format) without submitting. Lets the desktop window combine the 3D scene pass and the egui overlay pass into a
    /// single command buffer and a single `queue.submit`.
    ///
    /// Grid reflection (`options.grid && options.grid_reflection > 0.0`) requires an offscreen readback and is
    /// handled by [`Self::render_to_view`] instead.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to_view(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<FrameMeta, RenderError> {
        let t0 = Instant::now();
        let mut meta = self.encode_checked(
            encoder,
            scene,
            camera,
            options,
            view,
            format,
            width,
            height,
            true,
            None,
            validate_interactive(),
        )?;
        meta.frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(meta)
    }

    /// Render into a caller-owned texture view (the window's swapchain), any common 8-bit sRGB/unorm format.
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_view(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<FrameMeta, RenderError> {
        let t0 = Instant::now();
        let scale = self.field_scale(scene, camera, [width, height]);
        self.fields.scale = scale;
        let drawn = self.render_checked(
            scene,
            camera,
            options,
            view,
            format,
            width,
            height,
            true,
            None,
            validate_interactive(),
        );
        self.fields.scale = 1;
        let mut meta = drawn?;
        if self.fields.any() {
            let (cost, sent) = (Arc::clone(&self.field_cost), Instant::now());
            self.queue.on_submitted_work_done(move || {
                let ms = sent.elapsed().as_secs_f64() * 1e3 * f64::from(scale * scale);
                cost.store(ms as u32 + 1, std::sync::atomic::Ordering::Relaxed);
            });
            if scale > 1 {
                meta.approximations
                    .push(format!("radiance field drawn at 1/{scale} resolution while the view changes"));
            }
        }
        if options.grid && options.grid_reflection > 0.0 {
            // Same mirrored re-render as the offscreen path, blended over the finished frame. Costs nothing at 0.
            let mut o = options.clone();
            (o.width, o.height) = (width, height);
            if let Some((refl, cover, strength)) = self.reflection_images(scene, camera, &o)? {
                let overlay = Self::reflection_overlay(&refl, &cover, strength);
                self.draw_overlay(&overlay, view, format);
            }
        }
        meta.frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(meta)
    }

    /// Pixels per sample for a radiance field in the window: few enough samples to keep up while the view changes, then
    /// twice as many along each side with every frame until there is one per pixel.
    fn field_scale(&mut self, scene: &Scene, camera: &Camera, size: [u32; 2]) -> u32 {
        if scene.fields.is_empty() {
            self.field_view = None;
            self.field_refining = 1;
            return 1;
        }
        let view = Some((*camera, scene.revision, size));
        if self.field_view == view {
            self.field_refining = (self.field_refining / 2).max(1);
        } else {
            self.field_view = view;
            let full = match self.field_cost.load(std::sync::atomic::Ordering::Relaxed) {
                // Not measured yet: a guess from the size.
                0 => size[0] * size[1] / 4000,
                ms => ms,
            };
            let keeps_up = (f64::from(full) / FIELD_FRAME_MS).sqrt().ceil() as u32;
            self.field_refining = keeps_up.next_power_of_two().clamp(1, 8);
        }
        self.field_refining
    }

    /// Whether the window's last frame showed a radiance field coarsely, so that another frame would sharpen it.
    pub fn field_refining(&self) -> bool {
        self.field_refining > 1
    }

    /// Where the scalar bar of a `width` x `height` frame of `scene` goes and what its title and value labels say, or
    /// `None` when no bar is drawn (no colouring, direct scalars or `scalar_bar` off). The window draws this text
    /// over [`Self::render_to_view`] frames; offscreen frames ([`RenderBackend::render`]) already carry it. Uses the
    /// same cached scalar range as the frame itself.
    pub fn scalar_bar_layout(
        &mut self,
        scene: &Scene,
        options: &RenderOptions,
        width: u32,
        height: u32,
    ) -> Option<ScalarBarLayout> {
        let options = &*volume_forced(scene, options);
        if !options.scalar_bar || options.scalar_coloring.is_none() || width == 0 || height == 0 {
            return None;
        }
        self.ensure_scene(scene).ok()?;
        let ((lo, hi), name) = self.prepare_scalars(scene, options, &mut Vec::new()).ok()??;
        if !scalar_bar_visible(options, true) {
            return None;
        }
        let comp = ColorComponent::from_option(options.scalar_component);
        let title = scalar_bar::title(&name, comp);
        Some(ScalarBarLayout::new(title, f64::from(lo), f64::from(hi), width, height, options.font_scale))
    }

    /// The grid reflection inputs shared by the offscreen and window paths: the model re-rendered mirrored about the
    /// grid plane (`refl`), the unmirrored model's coverage (`cover`) and the clamped strength. `None` when the
    /// reflection is off (strength 0, no grid or an empty scene), in which case nothing is rendered.
    fn reflection_images(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
    ) -> Result<Option<(Image, Image, f32)>, RenderError> {
        let bounds = self.scene_bounds(scene);
        if !(options.grid && options.grid_reflection > 0.0 && !bounds.is_empty()) {
            return Ok(None);
        }
        let strength = options.grid_reflection.clamp(0.0, 1.0);
        let up = DVec3::from(options.up.vector()).normalize();
        let h = grid_plane_height(&bounds, up, options.grid_absolute);
        // x' = x - 2 (n.x - h) n
        let lin = DMat3::IDENTITY - DMat3::from_cols(up * (2.0 * up.x), up * (2.0 * up.y), up * (2.0 * up.z));
        let m = DMat4::from_cols(
            lin.x_axis.extend(0.0),
            lin.y_axis.extend(0.0),
            lin.z_axis.extend(0.0),
            (up * (2.0 * h)).extend(1.0),
        );
        let mut o = options.clone();
        o.grid = false;
        o.axes = false;
        o.axes_grid = false;
        o.scalar_bar = false;
        o.shadows = false;
        o.hdri_skybox = false;
        o.background[3] = 0.0;
        self.mirror = Some(m);
        let refl = self.render_once(scene, camera, &o);
        self.mirror = None;
        let refl = refl?;
        let cover = self.render_once(scene, camera, &o)?;
        Ok(Some((refl.image, cover.image, strength)))
    }

    /// Straight-alpha RGBA overlay equivalent to the offscreen "reflection under the frame" blend for an opaque
    /// frame: colour = reflection, alpha = strength * reflection alpha * (1 - model coverage).
    fn reflection_overlay(refl: &Image, cover: &Image, strength: f32) -> Image {
        let mut out = Image::new(refl.width, refl.height);
        for ((o, r), c) in out
            .rgba8
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(refl.rgba8.as_chunks::<4>().0)
            .zip(cover.rgba8.as_chunks::<4>().0)
        {
            let w = strength * (1.0 - f32::from(c[3]) / 255.0) * (f32::from(r[3]) / 255.0);
            o[..3].copy_from_slice(&r[..3]);
            o[3] = (w * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// Alpha-blend `overlay` (straight alpha, same size as the view) over the contents of `view`.
    fn draw_overlay(&mut self, overlay: &Image, view: &wgpu::TextureView, format: wgpu::TextureFormat) {
        let (w, h) = (overlay.width, overlay.height);
        self.pipes.ensure(&self.device, &self.layouts, PipeKey::Over { format });
        let tex = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("overlay"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &overlay.rgba8,
        );
        let tv = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let srgb = matches!(format, wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb);
        let post = PostParams { target_srgb: u32::from(srgb), mode: 0, a: 0, b: 0, texel: [0.0; 4] };
        let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("overlay params"),
            contents: bytemuck::bytes_of(&post),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let sampler = &self.defaults.clamp_sampler;
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay bg"),
            layout: &self.layouts.post,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tv) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&tv) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("overlay") });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(self.pipes.get(PipeKey::Over { format }));
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Create the pipelines and the default environment a plain headless frame (default options, 8-bit RGBA target)
    /// uses. Optional features (shadows, AO, OIT, grid, points, lines) stay lazy.
    pub fn prewarm_default_frame(&mut self) {
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let _ = self.get_env(&RenderOptions::default());
        for k in [
            PipeKey::Mesh { cull_back: true, prepass: false },
            PipeKey::Tonemap,
            PipeKey::Final { mode: FinalMode::Fxaa, format },
        ] {
            self.pipes.ensure(&self.device, &self.layouts, k);
        }
    }

    /// Lightweight window prewarm: loads the cached default environment and only the core swapchain/scene pipelines.
    pub fn prewarm_window(&mut self, surface_format: wgpu::TextureFormat, scene_format: wgpu::TextureFormat) {
        let _ = self.get_env(&RenderOptions::default());
        let mut keys = vec![
            PipeKey::Mesh { cull_back: true, prepass: false },
            PipeKey::Tonemap,
            PipeKey::TonemapDirect { format: surface_format },
            PipeKey::Final { mode: FinalMode::Fxaa, format: surface_format },
        ];
        if scene_format != surface_format {
            keys.push(PipeKey::TonemapDirect { format: scene_format });
            keys.push(PipeKey::Final { mode: FinalMode::Fxaa, format: scene_format });
        }
        for k in keys {
            self.pipes.ensure(&self.device, &self.layouts, k);
        }
    }

    /// Whether TAA is actively accumulating additional Halton jitter samples for the current static view.
    pub fn taa_converging(&self) -> bool {
        self.taa.as_ref().is_some_and(|t| t.frame > 0 && t.frame < TAA_WINDOW_SAMPLES)
    }

    /// Number of visible scene instances skipped by view-frustum culling on the most recent frame.
    pub fn last_culled_instances(&self) -> u32 {
        self.last_culled_instances
    }

    /// Whether the most recent shadowed frame reused the cached shadow map instead of re-rendering it.
    pub fn last_shadow_cached(&self) -> bool {
        self.last_shadow_cached
    }

    /// If direct volume rendering needs a CPU resample that is not yet cached on the GPU, return the self-contained
    /// work item so interactive callers can run [`VolumeResampleRequest::run`](crate::VolumeResampleRequest::run) on a
    /// worker thread and upload the result via [`Self::install_volume_grid`].
    pub fn pending_volume_resample(
        &self,
        scene: &Scene,
        options: &RenderOptions,
    ) -> Option<volume::VolumeResampleRequest> {
        if !volume_on(scene, options) || self.mirror.is_some() {
            return None;
        }
        let opts = volume_forced(scene, options);
        let name = opts.scalar_coloring.as_deref()?;
        let all = igv_scene::coloring::collect_arrays_with(scene, true);
        let resolved = igv_scene::coloring::resolve(&all, name, opts.coloring_by_cells)?;
        let comp = ColorComponent::from_option(opts.scalar_component);
        let vcomp = if comp == ColorComponent::Direct { None } else { comp.index() };
        let res = opts
            .volume_resolution
            .clamp(igv_scene::volume_render::MIN_RESOLUTION, igv_scene::volume_render::MAX_RESOLUTION);
        let key = volume::grid_key(&scene.volumes, &scene.image_volumes, &resolved.name, resolved.cells, vcomp, res);
        if self.volumes.has_grid(key) {
            return None;
        }
        Some(volume::VolumeResampleRequest::new(
            key,
            scene.volumes.clone(),
            scene.image_volumes.clone(),
            resolved.name.clone(),
            resolved.cells,
            vcomp,
            res,
        ))
    }

    /// Install a volume grid produced off-thread by [`VolumeResampleRequest::run`](crate::VolumeResampleRequest::run).
    pub fn install_volume_grid(&mut self, prepared: volume::PreparedVolumeGrid) {
        self.volumes.install_grid(&self.device, &self.queue, prepared);
    }

    /// Build every pipeline for `format` now instead of on first use (avoids a first-frame hitch), and surface
    /// shader or pipeline validation errors early.
    pub fn prepare_pipelines(&mut self, format: wgpu::TextureFormat) -> Result<(), RenderError> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let keys = [
            PipeKey::Mesh { cull_back: true, prepass: false },
            PipeKey::Mesh { cull_back: false, prepass: false },
            PipeKey::Mesh { cull_back: true, prepass: true },
            PipeKey::Mesh { cull_back: false, prepass: true },
            PipeKey::MeshOit,
            PipeKey::MeshAlpha,
            PipeKey::MeshStochastic,
            PipeKey::Depth { cull_back: false },
            PipeKey::Depth { cull_back: true },
            PipeKey::Points { compact: true, variant: PointVariant::Flat },
            PipeKey::Points { compact: false, variant: PointVariant::Flat },
            PipeKey::PointCloud,
            PipeKey::Lines,
            PipeKey::Grid,
            PipeKey::Sky { depth: true },
            PipeKey::Sky { depth: false },
            PipeKey::BokehDir,
            PipeKey::BokehRhomboid,
            PipeKey::Taa,
            PipeKey::Tonemap,
            PipeKey::TonemapDirect { format },
            PipeKey::DisplayDepth,
            PipeKey::OitComposite,
            PipeKey::Ssao,
            PipeKey::Blur,
            PipeKey::Axes,
            PipeKey::Bar,
            PipeKey::Final { mode: FinalMode::Copy, format },
            PipeKey::Final { mode: FinalMode::Fxaa, format },
            PipeKey::Final { mode: FinalMode::Downsample, format },
        ];
        for k in keys {
            self.pipes.ensure(&self.device, &self.layouts, k);
        }
        self.splats.ensure_pipeline(&self.device, &self.layouts);
        match pollster::block_on(self.device.pop_error_scope()) {
            Some(e) => Err(RenderError::Gpu(format!("pipeline validation error: {e}"))),
            None => Ok(()),
        }
    }

    fn backend_name(&self) -> String {
        format!("wgpu-{}", format!("{:?}", self.adapter_info.backend).to_lowercase())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_checked(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        opaque_alpha: bool,
        readback: Option<(&wgpu::Texture, &wgpu::Buffer, u32)>,
        validate: bool,
    ) -> Result<FrameMeta, RenderError> {
        if w == 0 || h == 0 {
            return Err(RenderError::Unsupported("render size must be non-zero".into()));
        }
        if w > self.max_texture_dim || h > self.max_texture_dim {
            return Err(RenderError::Unsupported(format!(
                "render size {w}x{h} exceeds the device texture limit {}",
                self.max_texture_dim
            )));
        }
        if !validate {
            return self.encode_frame(enc, scene, camera, options, target, format, w, h, opaque_alpha, readback);
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self.encode_frame(enc, scene, camera, options, target, format, w, h, opaque_alpha, readback);
        let err = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = err {
            return Err(RenderError::Gpu(format!("wgpu validation error: {e}")));
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn render_checked(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        opaque_alpha: bool,
        readback: Option<(&wgpu::Texture, &wgpu::Buffer, u32)>,
        validate: bool,
    ) -> Result<FrameMeta, RenderError> {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("igv frame") });
        let meta = self.encode_checked(
            &mut enc,
            scene,
            camera,
            options,
            target,
            format,
            w,
            h,
            opaque_alpha,
            readback,
            validate,
        )?;
        self.queue.submit([enc.finish()]);
        Ok(meta)
    }

    // ------------------------------------------------------------------------------------------------------------
    // Preparation helpers
    // ------------------------------------------------------------------------------------------------------------

    fn ensure_scene(&mut self, scene: &Scene) -> Result<(), RenderError> {
        let fp = scene_fingerprint(scene);
        if self.scene_gpu.as_ref().is_some_and(|s| s.fingerprint == fp) {
            return Ok(());
        }
        self.scene_gpu = None;
        self.scalar_cache = None;
        self.shadow_cache_key = None;
        let mut ctx = UploadCtx {
            device: &self.device,
            queue: &self.queue,
            layouts: &self.layouts,
            defaults: &self.defaults,
            mipgen: &mut self.mipgen,
            pipeline_cache: self.pipes.cache(),
            max_buffer: self.max_buffer,
            max_storage_binding: self.max_storage_binding,
            max_texture: self.max_texture_dim,
        };
        let t0 = Instant::now();
        self.scene_gpu = Some(SceneGpu::upload(&mut ctx, scene)?);
        if std::env::var_os("IGV_TIMING").is_some() {
            eprintln!("igv timing: gpu upload (host side) {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    /// Load the `--texture-*` override images that are not cached yet. Unreadable files are logged, noted in
    /// `approx` and replaced by the neutral default (as if the option were not given).
    fn ensure_override_textures(&mut self, options: &RenderOptions, approx: &mut Vec<String>) {
        let wanted = [
            (&options.texture_base_color, true),
            (&options.texture_material, false),
            (&options.texture_emissive, true),
            (&options.texture_normal, false),
            (&options.texture_matcap, true),
        ];
        for (path, srgb) in wanted {
            let Some(path) = path.as_deref().filter(|p| !p.trim().is_empty()) else { continue };
            let key = format!("{path}|{srgb}");
            if !self.override_tex.contains_key(&key) {
                let loaded = image::open(path).map_err(|e| e.to_string()).and_then(|img| {
                    let img = img.into_rgba8();
                    let t = igv_scene::Texture {
                        name: path.to_string(),
                        width: img.width(),
                        height: img.height(),
                        srgb,
                        rgba8: img.into_raw(),
                    };
                    let mut ctx = UploadCtx {
                        device: &self.device,
                        queue: &self.queue,
                        layouts: &self.layouts,
                        defaults: &self.defaults,
                        mipgen: &mut self.mipgen,
                        pipeline_cache: self.pipes.cache(),
                        max_buffer: self.max_buffer,
                        max_storage_binding: self.max_storage_binding,
                        max_texture: self.max_texture_dim,
                    };
                    upload_texture(&mut ctx, &t).ok_or_else(|| "unusable image".to_string())
                });
                if let Err(e) = &loaded {
                    log::warn!("texture override '{path}': {e}");
                }
                self.override_tex.insert(key.clone(), loaded.ok().map(|(tex, view)| (next_res_id(), tex, view)));
            }
            if self.override_tex.get(&key).is_some_and(Option::is_none) {
                approx.push(format!("texture override '{path}' could not be loaded and was ignored"));
            }
        }
    }

    /// Whether the override image for `path` is loaded, returning its monotonic cache id and view.
    fn override_view<'a>(
        map: &'a HashMap<String, Option<(u64, wgpu::Texture, wgpu::TextureView)>>,
        path: &Option<String>,
        srgb: bool,
    ) -> Option<(u64, &'a wgpu::TextureView)> {
        let p = path.as_deref().filter(|p| !p.trim().is_empty())?;
        map.get(&format!("{p}|{srgb}"))?.as_ref().map(|t| (t.0, &t.2))
    }

    /// Make the colour map of `options` available and remember its key. As F3D does, a map that cannot be loaded is
    /// logged and replaced by the default `f3d` map instead of failing the frame.
    fn ensure_cmap(&mut self, options: &RenderOptions, approx: &mut Vec<String>) {
        let disc = options.colormap_discretization;
        let key = colormap::cache_key(&options.colormap, disc);
        self.cmap_key = key.clone();
        if !self.cmaps.contains_key(&key) {
            let data = colormap::lut_rgba8(&options.colormap, disc).unwrap_or_else(|e| {
                log::warn!("{e}; using the default colormap");
                self.cmap_errors.insert(key.clone(), e);
                colormap::lut_rgba8("f3d", disc).expect("default colormap")
            });
            self.upload_cmap(key.clone(), &data);
        }
        if let Some(e) = self.cmap_errors.get(&key) {
            approx.push(format!(
                "colormap '{}' not usable ({e}); the default colormap was used",
                options.colormap.trim()
            ));
        }
    }

    fn upload_cmap(&mut self, key: String, data: &[u8]) {
        let tex = self.device.create_texture_with_data(
            &self.queue,
            &wgpu::TextureDescriptor {
                label: Some("colormap"),
                size: wgpu::Extent3d { width: 256, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            data,
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.cmaps.insert(key, (next_res_id(), tex, view));
    }

    /// Upload scalar data for the requested array; returns the value range and the resolved array name when
    /// colouring is active.
    fn prepare_scalars(
        &mut self,
        scene: &Scene,
        options: &RenderOptions,
        approx: &mut Vec<String>,
    ) -> Result<Option<ResolvedScalars>, RenderError> {
        let Some(name) = options.scalar_coloring.as_deref() else {
            if let Some(sg) = self.scene_gpu.as_mut()
                && self.scalar_cache.is_some()
            {
                for m in sg.meshes.iter_mut().flatten() {
                    m.scalar = None;
                }
                for p in sg.points.iter_mut().flatten() {
                    for c in &mut p.chunks {
                        c.scalar = None;
                    }
                }
            }
            self.scalar_cache = None;
            return Ok(None);
        };
        self.ensure_cmap(options, approx);
        // Resolve the array once for the whole scene (default name, alphabetical order, field), so every mesh and
        // point set colours with the same one.
        let with_volumes = volume_on(scene, options);
        let all = igv_scene::coloring::collect_arrays_with(scene, with_volumes);
        let Some(res) = igv_scene::coloring::resolve(&all, name, options.coloring_by_cells) else {
            approx.push(format!("scalar array '{name}' not found on any visible geometry; colouring skipped"));
            self.scalar_cache = None;
            return Ok(None);
        };
        let (name, by_cells) = (res.name.as_str(), res.cells);
        let comp = ColorComponent::from_option(options.scalar_component);
        let fp = self.scene_gpu.as_ref().map_or(0, |s| s.fingerprint);
        let mut key_bytes = fp.to_le_bytes().to_vec();
        key_bytes.extend_from_slice(name.as_bytes());
        key_bytes.push(u8::from(by_cells));
        key_bytes.extend_from_slice(&options.scalar_component.map_or(i32::MIN, |c| c.max(-2)).to_le_bytes());
        key_bytes.push(u8::from(with_volumes));
        let key = igv_scene::fnv1a(&key_bytes);

        let cached = self.scalar_cache.as_ref().filter(|(k, _)| *k == key).map(|(_, r)| *r);
        let auto = if let Some(r) = cached {
            r
        } else {
            let sg = self.scene_gpu.as_mut().expect("scene uploaded");
            let ctx = UploadCtx {
                device: &self.device,
                queue: &self.queue,
                layouts: &self.layouts,
                defaults: &self.defaults,
                mipgen: &mut self.mipgen,
                pipeline_cache: self.pipes.cache(),
                max_buffer: self.max_buffer,
                max_storage_binding: self.max_storage_binding,
                max_texture: self.max_texture_dim,
            };
            let mut range: Option<(f32, f32)> = None;
            let direct = comp == ColorComponent::Direct;
            let mut merge = |r: Option<(f32, f32)>| {
                if let Some((lo, hi)) = r {
                    range = Some(range.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
                }
            };
            for (i, m) in scene.meshes.iter().enumerate() {
                if let Some(Some(g)) = sg.meshes.get_mut(i)
                    && upload_mesh_scalars(&ctx, g, m, name, by_cells, comp)
                {
                    merge(if direct {
                        Some((0.0, 1.0))
                    } else {
                        find_array(&m.scalars, name, by_cells).and_then(|a| a.range(comp.index()))
                    });
                }
            }
            for (i, p) in scene.points.iter().enumerate() {
                if let Some(Some(g)) = sg.points.get_mut(i)
                    && upload_point_scalars(&ctx, g, p, name, by_cells, comp)
                {
                    merge(if direct {
                        Some((0.0, 1.0))
                    } else {
                        find_array(&p.scalars, name, by_cells).and_then(|a| a.range(comp.index()))
                    });
                }
            }
            // Volume rendering colours the volumes with the same scale: their range joins the automatic one.
            if with_volumes {
                let vcomp = if direct { None } else { comp.index() };
                merge(igv_scene::volume_render::volume_range_all(
                    &scene.volumes,
                    &scene.image_volumes,
                    name,
                    by_cells,
                    vcomp,
                ));
            }
            self.scalar_cache = Some((key, range));
            range
        };
        let Some(auto) = auto else {
            approx.push(format!("scalar array '{name}' not found on any visible geometry; colouring skipped"));
            return Ok(None);
        };
        if comp == ColorComponent::Direct {
            return Ok(Some(((0.0, 1.0), name.to_string())));
        }
        let (mut lo, mut hi) = options.scalar_range.map_or(auto, |r| (r[0], r[1]));
        if hi <= lo {
            hi = lo + 1e-6;
            lo -= 1e-6;
        }
        Ok(Some(((lo, hi), name.to_string())))
    }

    /// Resample (cached) the colouring field of the volumes for volume rendering and settle the colour range and
    /// opacity function. `None` when the frame draws no volume.
    fn prepare_volume(
        &mut self,
        scene: &Scene,
        options: &RenderOptions,
        resolved: Option<&ResolvedScalars>,
        approx: &mut Vec<String>,
    ) -> Option<VolumeFrame> {
        if !volume_on(scene, options) || self.mirror.is_some() {
            return None;
        }
        let Some(((lo, hi), name)) = resolved else {
            approx.push("volume rendering: no colouring array on the volumes; no volume drawn".into());
            return None;
        };
        let all = igv_scene::coloring::collect_arrays_with(scene, true);
        let by_cells = igv_scene::coloring::resolve(&all, name, options.coloring_by_cells).is_some_and(|a| a.cells);
        let comp = ColorComponent::from_option(options.scalar_component);
        let direct = comp == ColorComponent::Direct;
        let vcomp = if direct { None } else { comp.index() };
        let res = options.volume_resolution;
        let Some(grid) = self.volumes.prepare(&self.device, &self.queue, scene, name, by_cells, vcomp, res) else {
            approx.push(format!("volume rendering: no volume carries the array '{name}'; no volume drawn"));
            return None;
        };
        let (dims, bounds, array_range, direct_image) = (grid.dims, grid.bounds, grid.array_range, grid.direct_image);
        if self.volumes.drawable().is_none() {
            approx.push("volume rendering: the resampled grid is empty; no volume drawn".into());
            return None;
        }
        let mut color_range = (*lo, *hi);
        if direct {
            approx.push("volume rendering does not support direct scalars; the magnitude is coloured".into());
            let (mut a, mut b) = options.scalar_range.map_or(array_range.unwrap_or((0.0, 1.0)), |r| (r[0], r[1]));
            if b <= a {
                b = a + 1e-6;
                a -= 1e-6;
            }
            color_range = (a, b);
        }
        let map = self.volumes.opacity_map(&options.volume_opacity_map, options.volume_opacity_file.as_deref(), approx);
        if !igv_scene::volume_render::opacity_map_valid(&map) {
            approx.push("opacity map empty or with an odd number of elements; the linear opacity ramp was used".into());
        }
        if direct_image {
            approx.push(format!(
                "volume rendering: '{name}' on a {}x{}x{} regular image grid, emission-absorption ray marching at half the node spacing, unshaded",
                dims[0], dims[1], dims[2]
            ));
        } else {
            approx.push(format!(
                "volume rendering: '{name}' resampled onto a {}x{}x{} grid (barycentric per tetrahedron), emission-absorption ray marching at half the node spacing, unshaded",
                dims[0], dims[1], dims[2]
            ));
        }
        Some(VolumeFrame { bounds, color_range, opacity: igv_scene::opacity_table(&map, options.volume_inverse) })
    }

    fn get_env(&mut self, options: &RenderOptions) -> Result<(Arc<Env>, Option<Arc<Env>>), RenderError> {
        if self.ibl.ensure_brdf(&self.device, &self.queue, &self.defaults.white, self.pipes.cache()) {
            self.pipes.mark_aux_compiled(0x4942_4c5f_4252_4446);
        }
        if self.default_env.is_none() {
            let (e, compiled) =
                self.ibl.build_default_env(&self.device, &self.queue, &mut self.mipgen, self.pipes.cache());
            if compiled {
                self.pipes.mark_aux_compiled(0x4942_4c5f_4445_4601);
            }
            self.default_env = Some(e);
        }
        let default = self.default_env.clone().expect("default env");
        let Some(path) = options.hdri_file.as_deref() else {
            return Ok((default, None));
        };
        let key = EnvKey { path: path.to_string(), mtime: std::fs::metadata(path).and_then(|m| m.modified()).ok() };
        if let Some((_, e)) = self.env_cache.iter().find(|(k, _)| *k == key) {
            return Ok((default, Some(e.clone())));
        }
        let max_dim = self.max_texture_dim.min(4096);
        let img: EnvImage = env::load_hdri(path, max_dim)?;
        let cache_key = env::hdri_cache_key(path, max_dim);
        let (e, compiled) =
            self.ibl.build_env_cached(&self.device, &self.queue, &mut self.mipgen, &img, cache_key, self.pipes.cache());
        if compiled {
            self.pipes.mark_aux_compiled(0x4942_4c5f_4844_5249);
        }
        self.env_cache.retain(|(k, _)| k.path != key.path);
        if self.env_cache.len() >= 4 {
            self.env_cache.remove(0);
        }
        self.env_cache.push((key, e.clone()));
        Ok((default, Some(e)))
    }

    fn make_post_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buf: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        label: &str,
        a: &wgpu::TextureView,
        b: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(b) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        })
    }

    fn ensure_targets(&mut self, w: u32, h: u32, need_oit: bool, need_ao: bool, need_blur: bool) {
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        if self.targets.as_ref().is_none_or(|t| t.w != w || t.h != h) {
            let d = &self.device;
            let hdr = make_tex(d, "hdr", w, h, HDR_FORMAT, rt | wgpu::TextureUsages::COPY_SRC);
            let depth = make_tex(d, "depth", w, h, DEPTH_FORMAT, rt | wgpu::TextureUsages::COPY_SRC);
            let ldr = make_tex(d, "ldr", w, h, LDR_FORMAT, rt);
            let hdr_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hdr bg"),
                layout: &self.layouts.hdr,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr.view),
                }],
            });
            let final_ldr_bg = Self::make_post_bg(
                d,
                &self.layouts.post,
                &self.post_buf,
                &self.defaults.clamp_sampler,
                "final ldr bg",
                &ldr.view,
                &ldr.view,
            );
            let depth_tex_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("depth tex bg"),
                layout: &self.layouts.depth_tex,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&depth.view),
                }],
            });
            self.targets = Some(Targets {
                id: next_res_id(),
                w,
                h,
                hdr,
                depth,
                ldr,
                hdr_bg,
                final_ldr_bg,
                depth_tex_bg,
                oit: None,
                ao: None,
                blur: None,
            });
        }
        let t = self.targets.as_mut().expect("targets");
        if need_oit && t.oit.is_none() {
            let accum = make_tex(&self.device, "oit accum", w, h, OIT_ACCUM_FORMAT, rt);
            let reveal = make_tex(&self.device, "oit reveal", w, h, OIT_REVEAL_FORMAT, rt);
            let oit_bg = Self::make_post_bg(
                &self.device,
                &self.layouts.post,
                &self.post_buf,
                &self.defaults.clamp_sampler,
                "oit bg",
                &accum.view,
                &reveal.view,
            );
            t.oit = Some((accum, reveal, oit_bg));
        }
        if need_ao && t.ao.is_none() {
            let raw = make_tex(&self.device, "ao raw", w, h, AO_FORMAT, rt);
            let blur = make_tex(&self.device, "ao blur", w, h, AO_FORMAT, rt);
            let blur_bg = Self::make_post_bg(
                &self.device,
                &self.layouts.post,
                &self.post_buf,
                &self.defaults.clamp_sampler,
                "ao blur bg",
                &raw.view,
                &raw.view,
            );
            t.ao = Some(AoTargets { id: next_res_id(), raw, blur, blur_bg });
        }
        if need_blur && t.blur.is_none() {
            let bg = make_tex(&self.device, "blur bg", w, h, HDR_FORMAT, rt);
            let vert = make_tex(&self.device, "blur vert", w, h, HDR_FORMAT, rt);
            let diag = make_tex(&self.device, "blur diag", w, h, HDR_FORMAT, rt);
            let dir_bg = Self::make_post_bg(
                &self.device,
                &self.layouts.post,
                &self.bokeh_buf,
                &self.defaults.clamp_sampler,
                "bokeh dir bg",
                &bg.view,
                &bg.view,
            );
            let rhomboid_bg = Self::make_post_bg(
                &self.device,
                &self.layouts.post,
                &self.bokeh_buf,
                &self.defaults.clamp_sampler,
                "bokeh rhomboid bg",
                &vert.view,
                &diag.view,
            );
            t.blur = Some(BlurTargets { bg, vert, diag, dir_bg, rhomboid_bg });
        }
    }

    fn grow(device: &wgpu::Device, slot: &mut Option<GrowBuf>, needed: u64, usage: wgpu::BufferUsages, label: &str) {
        let needed = needed.max(256);
        if slot.as_ref().is_some_and(|b| b.size >= needed) {
            return;
        }
        let size = needed.next_power_of_two();
        *slot = Some(GrowBuf {
            id: next_res_id(),
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            size,
        });
    }

    // ------------------------------------------------------------------------------------------------------------
    // The frame
    // ------------------------------------------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn encode_frame(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        opaque_alpha: bool,
        readback: Option<(&wgpu::Texture, &wgpu::Buffer, u32)>,
    ) -> Result<FrameMeta, RenderError> {
        use wgpu::TextureFormat as F;
        let options = &*volume_forced(scene, options);
        let target_srgb = match format {
            F::Rgba8UnormSrgb | F::Bgra8UnormSrgb => true,
            F::Rgba8Unorm | F::Bgra8Unorm | F::Rgb10a2Unorm => false,
            other => {
                return Err(RenderError::Unsupported(format!(
                    "target format {other:?} is not supported; use an 8-bit RGBA/BGRA sRGB or unorm format"
                )));
            }
        };
        let mut fs_notes: Vec<String> = Vec::new();
        let mut final_src = options.final_shader.as_deref().filter(|c| !c.trim().is_empty());
        if let Some(src) = final_src {
            // F3D only warns about a source without `pixel` and ignores it.
            if !src.contains("pixel") {
                log::warn!("Final shader must define a function named \"pixel\"");
                fs_notes.push("final shader ignored: it must define a function named \"pixel\"".into());
                final_src = None;
            }
        }
        let fs_on = match final_src {
            Some(src) => {
                if let Some((bad, msg)) = &self.final_shader_failed
                    && bad == src
                {
                    // Known-bad source: do not recompile it every frame.
                    return Err(RenderError::Unsupported(msg.clone()));
                }
                if self.final_shader.as_ref().map(|f| f.source()) != Some(src) {
                    match FinalShaderGpu::new(&self.device, src) {
                        Ok(f) => {
                            self.final_shader = Some(f);
                            self.final_shader_failed = None;
                        }
                        Err(e) => {
                            self.final_shader_failed = Some((src.to_string(), e.clone()));
                            return Err(RenderError::Unsupported(e));
                        }
                    }
                }
                let stale = self.final_tex.as_ref().is_none_or(|t| t.3 != w || t.4 != h || t.5 != format);
                if stale {
                    let raw = match format {
                        F::Rgba8UnormSrgb => F::Rgba8Unorm,
                        F::Bgra8UnormSrgb => F::Bgra8Unorm,
                        other => other,
                    };
                    let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("final shader source"),
                        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[raw],
                    });
                    let rv = tex.create_view(&wgpu::TextureViewDescriptor::default());
                    let sv = tex.create_view(&wgpu::TextureViewDescriptor { format: Some(raw), ..Default::default() });
                    self.final_tex = Some((tex, rv, sv, w, h, format));
                }
                true
            }
            None => {
                self.final_tex = None;
                false
            }
        };
        let t0 = Instant::now();
        let mut approx: Vec<String> = fs_notes;

        // Resolution and anti-aliasing.
        let want_ssaa = options.anti_aliasing == AntiAliasing::Ssaa;
        let ss: u32 = if want_ssaa && w * 2 <= self.max_texture_dim && h * 2 <= self.max_texture_dim { 2 } else { 1 };
        if want_ssaa && ss == 1 {
            approx.push("SSAA unavailable at this size (texture limit); FXAA used instead".into());
        }
        let (iw, ih) = (w * ss, h * ss);
        let ps = ss as f32;
        let use_taa = options.anti_aliasing == AntiAliasing::Taa && self.mirror.is_none();
        let use_fxaa = options.anti_aliasing == AntiAliasing::Fxaa || (want_ssaa && ss == 1);
        let taa_frame = if use_taa {
            let key = taa_key(scene, camera, options, w, h);
            let rt = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
            if self.taa.as_ref().is_none_or(|t| t.w != w || t.h != h) {
                self.taa = Some(TaaState {
                    prev: make_tex(&self.device, "taa prev", w, h, LDR_FORMAT, rt),
                    curr: make_tex(&self.device, "taa curr", w, h, LDR_FORMAT, rt),
                    w,
                    h,
                    frame: 0,
                    key,
                    bgs: None,
                });
            }
            let t = self.taa.as_mut().expect("taa");
            if t.key != key {
                t.key = key;
                t.frame = 0;
            }
            t.frame
        } else {
            if self.mirror.is_none() {
                self.taa = None;
            }
            0
        };
        match (ss, use_fxaa, use_taa) {
            (2, _, _) => approx.push("SSAA 2x2 box downsample".into()),
            (_, true, _) => approx.push("FXAA post-process".into()),
            (_, _, true) => approx.push(format!(
                "TAA temporal anti-aliasing (Halton(2,3) jitter, sample {}/{TAA_WINDOW_SAMPLES})",
                (taa_frame + 1).min(TAA_WINDOW_SAMPLES)
            )),
            _ => {}
        }

        // Scene, scalars, environment.
        self.ensure_scene(scene)?;
        tm("scene resident", t0);
        self.ensure_override_textures(options, &mut approx);
        let resolved = self.prepare_scalars(scene, options, &mut approx)?;
        let scalar_range = resolved.as_ref().map(|(r, _)| *r);
        let uncertified_field = resolved.as_ref().and_then(|(_, name)| {
            let status = scene.metadata.get(&format!("field.{name}.status"))?;
            (!status.eq_ignore_ascii_case("certified")).then_some((name.as_str(), status.as_str()))
        });
        if let Some((name, status)) = uncertified_field {
            approx.push(format!("scalar field '{name}' has status '{status}' (hatched and dimmed)"));
        }
        let volume_frame = self.prepare_volume(scene, options, resolved.as_ref(), &mut approx);
        let (default_env, hdri_env) = self.get_env(options)?;
        tm("environment", t0);
        let use_hdri_light = hdri_env.is_some() && options.hdri_ambient;
        let ambient_env = if use_hdri_light { hdri_env.clone().expect("hdri") } else { default_env.clone() };
        // F3D `--hdri-ambient=false` removes image-based lighting altogether (only the light kit remains).
        // `--light-intensity` scales the light kit and the ambient light alike (igv also scales the HDRI ambient).
        let light_scale = options.light_intensity.max(0.0);
        let ambient_intensity = light_scale
            * if use_hdri_light {
                1.0
            } else if options.hdri_ambient {
                DEFAULT_ENV_INTENSITY
            } else {
                0.0
            };
        if use_hdri_light {
            approx
                .push("image-based lighting: GGX prefiltered cubemap 256 (SH9 irradiance, split-sum BRDF LUT)".into());
        } else {
            approx.push("default studio environment for ambient lighting (SH9 irradiance, prefiltered cubemap)".into());
        }
        let display_depth = options.display_depth;
        if display_depth && options.scalar_coloring.is_some() {
            self.ensure_cmap(options, &mut approx);
        }
        let sky_env = if options.hdri_skybox && !display_depth { hdri_env.clone() } else { None };
        let blur_coc = if options.blur_coc.is_finite() { options.blur_coc.abs() } else { 20.0 };
        let blur_sky = options.blur_background && sky_env.is_some() && blur_coc > 0.0;
        if blur_sky {
            approx.push(format!("background hexagonal bokeh blur (coc {blur_coc:.1} px)"));
        }
        if display_depth {
            approx.push("depth buffer display (opaque geometry only)".into());
        }

        // Camera (all matrices in f64; only camera-relative products are cast).
        let view_m = camera.view();
        let eye = camera.eye();
        let mut bounds = self.scene_bounds(scene);
        if let Some(vf) = &volume_frame {
            bounds.union(&vf.bounds);
        }
        let diag = if bounds.is_empty() { 1.0 } else { bounds.diagonal().max(1e-9) };
        // Point sprites (F3D `--point-sprites`): any non-`none` type implies drawing mesh vertices as points. Sprite
        // radius follows vtkF3DRenderer::ConfigurePointSprites: size * diagonal * 0.001, or `size` if absolute.
        // Rendering precedence (F3D): ray tracing overrides volume, which overrides point sprites.
        let volume_overrides_sprites = volume_frame.is_some() && options.point_sprites != PointSprites::None;
        let sprites = if volume_overrides_sprites { PointSprites::None } else { options.point_sprites };
        if volume_overrides_sprites {
            approx.push(
                "volume rendering overrides point sprites (--volume takes precedence over --point-sprites)".into(),
            );
        }
        let points_mode = options.points_mode || sprites != PointSprites::None;
        let point_variant = match sprites {
            PointSprites::Sphere => PointVariant::Sphere,
            PointSprites::Gaussian => PointVariant::Gaussian,
            _ => PointVariant::Flat,
        };
        let cloud_key = if sprites == PointSprites::None {
            PipeKey::PointCloud
        } else {
            PipeKey::Points { compact: true, variant: point_variant }
        };
        // Hiding points pays off once discs are big enough to cover each other many times over.
        let cloud_depth = cloud_key == PipeKey::PointCloud && options.point_size >= CLOUD_DEPTH_SIZE;
        let sprite_params = if sprites == PointSprites::None {
            [0.0f32; 4]
        } else {
            let size = f64::from(options.point_sprites_size.max(0.0));
            let radius = if options.point_sprites_absolute_size { size } else { size * diag * 0.001 };
            [
                match sprites {
                    PointSprites::None => 0.0,
                    PointSprites::Sphere => 1.0,
                    PointSprites::Gaussian => 2.0,
                    PointSprites::Circle => 3.0,
                    PointSprites::Stddev => 4.0,
                    PointSprites::Bound => 5.0,
                    PointSprites::Cross => 6.0,
                },
                radius as f32,
                0.0,
                0.0,
            ]
        };
        let (near, mut far) = camera.clip_planes(&bounds);
        if (options.grid || self.mirror.is_some()) && !bounds.is_empty() {
            far = far.max((bounds.center() - eye).length() + diag * 8.0);
        }
        let aspect = f64::from(w) / f64::from(h);
        let mut proj = camera.proj(aspect, near, far);
        if use_taa && taa_frame > 0 && taa_frame < TAA_WINDOW_SAMPLES {
            let ox = halton(taa_frame, 2) - 0.5;
            let oy = halton(taa_frame, 3) - 0.5;
            let jx = ox * 2.0 / f64::from(w);
            let jy = -oy * 2.0 / f64::from(h);
            proj = DMat4::from_translation(DVec3::new(jx, jy, 0.0)) * proj;
        }
        let ortho = matches!(camera.projection, igv_scene::Projection::Orthographic { .. });
        let view_rot3 = DMat3::from_mat4(view_m);
        let view_rot = DMat4::from_mat3(view_rot3);
        let inv_view = view_m.inverse();
        let up_world = DVec3::from(options.up.vector()).normalize();
        let mut env_from_world = DMat3::from_quat(DQuat::from_rotation_arc(up_world, DVec3::Y));
        if options.hdri_rotation.is_finite() && options.hdri_rotation != 0.0 {
            env_from_world = DMat3::from_rotation_y(f64::from(options.hdri_rotation).to_radians()) * env_from_world;
        }
        let env_from_view = DMat4::from_mat3(env_from_world * view_rot3.transpose());

        // Lights (fixed stack array; zero per-frame allocation).
        let mut light_arr = [GpuLight::default(); MAX_LIGHTS];
        let mut num_lights = 0usize;
        // Track world-space directional light directly so world-fixed lights produce bit-identical shadow matrices
        // across camera orbit frames (avoiding round-trip view_rot3^T * view_rot3 float noise).
        let mut shadow_dir_world: Option<DVec3> = None;
        let kit = |az: f64, el: f64| -> DVec3 {
            let (a, e) = (az.to_radians(), el.to_radians());
            DVec3::new(a.sin() * e.cos(), e.sin(), a.cos() * e.cos())
        };
        if scene.lights.is_empty() {
            let mut push = |dir: DVec3, k: f32, casts: bool| {
                if num_lights < MAX_LIGHTS {
                    light_arr[num_lights] = GpuLight {
                        pos_kind: [dir.x as f32, dir.y as f32, dir.z as f32, 0.0],
                        color: [k * std::f32::consts::PI, k * std::f32::consts::PI, k * std::f32::consts::PI, 0.0],
                        spot: [0.0; 4],
                        extra: [if casts { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
                    };
                    num_lights += 1;
                }
            };
            if use_hdri_light {
                // The HDRI lights the scene; keep a dim key light only when shadows need a caster.
                if options.shadows {
                    let d = kit(10.0, 50.0);
                    push(d, 0.5 * light_scale, true);
                    shadow_dir_world = Some((view_rot3.transpose() * d).normalize());
                }
            } else {
                // vtkLightKit defaults (F3D adds one when the scene has no lights): key 0.75, fill key/3, back lights
                // key/3.5 each, head light key/3.
                let ls = KIT_KEY_INTENSITY * light_scale;
                let key = kit(10.0, 50.0);
                push(key, ls, true);
                shadow_dir_world = Some((view_rot3.transpose() * key).normalize());
                push(kit(-10.0, -75.0), ls / 3.0, false);
                push(kit(110.0, 0.0), ls / 3.5, false);
                push(kit(-110.0, 0.0), ls / 3.5, false);
                push(DVec3::Z, ls * KIT_HEAD_RATIO, false);
            }
        } else {
            for l in scene.lights.iter().take(MAX_LIGHTS) {
                let li = l.intensity * light_scale;
                let color = [l.color[0] * li, l.color[1] * li, l.color[2] * li, 0.0];
                match l.kind {
                    LightKind::Directional => {
                        let to_light = -DVec3::from(l.direction).try_normalize().unwrap_or(DVec3::NEG_Z);
                        let v = view_rot3 * to_light;
                        let casts = shadow_dir_world.is_none();
                        if casts {
                            shadow_dir_world = Some(to_light);
                        }
                        light_arr[num_lights] = GpuLight {
                            pos_kind: [v.x as f32, v.y as f32, v.z as f32, 0.0],
                            color,
                            spot: [0.0; 4],
                            extra: [f32::from(u8::from(casts)), 0.0, 0.0, 0.0],
                        };
                        num_lights += 1;
                    }
                    LightKind::Point | LightKind::Spot => {
                        let p = view_m.transform_point3(DVec3::from(l.position));
                        let axis = (view_rot3 * DVec3::from(l.direction)).try_normalize().unwrap_or(DVec3::NEG_Z);
                        let spot = l.kind == LightKind::Spot;
                        let outer = l.cone.clamp(0.01, 1.55);
                        light_arr[num_lights] = GpuLight {
                            pos_kind: [p.x as f32, p.y as f32, p.z as f32, if spot { 2.0 } else { 1.0 }],
                            color,
                            spot: [axis.x as f32, axis.y as f32, axis.z as f32, outer.cos()],
                            extra: [0.0, (outer * 0.8).cos(), 0.0, 0.0],
                        };
                        num_lights += 1;
                    }
                }
            }
        }

        // Shadow matrices: fit an orthographic frustum around the scene bounding sphere.
        let mut shadow_lv = DMat4::IDENTITY;
        let mut shadow_proj = DMat4::IDENTITY;
        let mut shadow_active = false;
        let mut shadow_texel = 0.0f32;
        if options.shadows {
            if let (Some(dir_world), false) = (shadow_dir_world, bounds.is_empty()) {
                let centre = bounds.center();
                let r = diag * 0.5 * 1.01;
                let up = if dir_world.dot(up_world).abs() > 0.99 { DVec3::X } else { up_world };
                shadow_lv = DMat4::look_at_rh(centre + dir_world * (2.0 * r), centre, up);
                shadow_proj = DMat4::orthographic_rh(-r, r, -r, r, 4.0 * r, 0.0);
                shadow_texel = (2.0 * r / f64::from(SHADOW_SIZE)) as f32;
                shadow_active = true;
                approx.push(format!(
                    "shadow map {SHADOW_SIZE}, PCF 3x3, single {} light",
                    if scene.lights.is_empty() { "key" } else { "directional" }
                ));
            } else if num_lights > 0 || bounds.is_empty() {
                // nothing to shadow
            } else {
                approx.push("shadows requested but no directional light is available".into());
            }
        }
        let shadow_from_view = shadow_proj * shadow_lv * inv_view;

        // Per-frame draw lists.
        let default_color = [1.0f32, 1.0, 1.0, 1.0];
        let opacity_override = options.opacity.filter(|o| *o < 0.9999);
        let sg = self.scene_gpu.as_mut().expect("scene uploaded");
        let ctx = UploadCtx {
            device: &self.device,
            queue: &self.queue,
            layouts: &self.layouts,
            defaults: &self.defaults,
            mipgen: &mut self.mipgen,
            pipeline_cache: self.pipes.cache(),
            max_buffer: self.max_buffer,
            max_storage_binding: self.max_storage_binding,
            max_texture: self.max_texture_dim,
        };
        let default_mat = sg.materials.len() - 1;
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.clear();
        let entries = &mut scratch.entries;
        let uniforms = &mut scratch.uniforms;
        let aux = &mut scratch.aux;
        let stride = align_up(std::mem::size_of::<DrawUniform>() as u64, self.uniform_align);
        let mut any_transmission = false;
        let splat_pending = &mut scratch.splat_pending;
        self.splats.sync_scene(scene);
        self.fields.sync_scene();
        let mut field_draws = Vec::new();
        let splat_limit = self.max_storage_binding.min(self.max_buffer);
        let scalar_on = scalar_range.is_some();
        let scalar_direct =
            scalar_on && ColorComponent::from_option(options.scalar_component) == ColorComponent::Direct;
        let scalar_bar = scalar_bar_visible(options, scalar_on);
        let mirror = self.mirror;
        let flow_prefs: Option<Vec<&str>> = options.flow_animation.then(|| options.flow_arrays());
        let frustum = Frustum::from_proj(&proj);
        let sprite_pad = if sprites != PointSprites::None { f64::from(sprite_params[1]).max(0.0) } else { diag * 0.02 };
        let mut culled_instances = 0u32;
        for inst in scene.instances.iter().filter(|i| i.visible) {
            let m_world = mirror.map_or_else(|| inst.matrix(), |r| r * inst.matrix());
            let mat_idx = inst.material.filter(|&i| i < scene.materials.len()).unwrap_or(default_mat);
            let src_mat = scene.materials.get(mat_idx);
            any_transmission |= src_mat.is_some_and(|m| m.transmission > 0.0);
            let mut color = src_mat.map_or(default_color, |m| m.base_color);
            if let Some(c) = options.override_color {
                color = [c[0], c[1], c[2], 1.0];
            }
            match inst.geometry {
                Geometry::Mesh(mi) => {
                    // Auto-hide the synthetic outer boundary shell of a regular image volume while direct volume
                    // ray marching is active so the interior is visible (user meshes and derived slices stay visible).
                    if volume_frame.is_some() && scene.image_volumes.iter().any(|v| v.shell_mesh == Some(mi)) {
                        continue;
                    }
                    let (Some(mesh), Some(Some(g))) = (scene.meshes.get(mi), sg.meshes.get_mut(mi)) else { continue };
                    let model = m_world * DMat4::from_translation(DVec3::from(mesh.origin));
                    let mv = view_m * model;
                    let pad = if points_mode { sprite_pad } else { 0.0 };
                    let in_frustum = frustum.intersects_local_aabb(&g.local_bounds, &mv, pad);
                    if !in_frustum {
                        culled_instances += 1;
                        if !shadow_active || points_mode || g.icount == 0 {
                            continue;
                        }
                    }
                    let uniform_base = DrawUniform { mv: mat4_to_f32(&mv), color, params: [0.0; 4], misc: [0; 4] };
                    let point_scalars = scalar_on && g.scalar.as_ref().is_some_and(|s| s.expanded.is_none());
                    if points_mode {
                        ensure_mesh_bg(&ctx, g);
                        aux.push(Aux {
                            kind: AuxKind::MeshPoints { mesh: mi },
                            offset: (uniforms.len() as u64 * stride) as u32,
                            scalar: point_scalars,
                        });
                        uniforms.push(DrawUniform {
                            params: sprite_params,
                            misc: [if point_scalars { INST_FLAG_SCALAR } else { 0 }, 0, 0, 0],
                            ..uniform_base
                        });
                        continue;
                    }
                    if g.icount > 0 {
                        ensure_mesh_bg(&ctx, g);
                        let mat = &sg.materials[mat_idx];
                        let translucent = mat.translucent || opacity_override.is_some();
                        if !in_frustum && translucent {
                            continue;
                        }
                        let mut flags = if g.has_normals { INST_FLAG_HAS_NORMALS } else { 0 };
                        if scalar_on && g.scalar.is_some() {
                            flags |= INST_FLAG_SCALAR;
                        }
                        let n3 = {
                            let m3 = DMat3::from_mat4(mv);
                            if m3.determinant().abs() > 1e-30 { m3.inverse().transpose() } else { DMat3::IDENTITY }
                        };
                        let c = n3.to_cols_array();
                        let nrm = [
                            [c[0] as f32, c[1] as f32, c[2] as f32, 0.0],
                            [c[3] as f32, c[4] as f32, c[5] as f32, 0.0],
                            [c[6] as f32, c[7] as f32, c[8] as f32, 0.0],
                        ];
                        let shadow_mv = if shadow_active && !translucent {
                            mat4_to_f32(&(shadow_lv * model))
                        } else {
                            [[0.0; 4]; 4]
                        };
                        entries.push(MeshEntry {
                            geom: mi,
                            mat: mat_idx,
                            translucent,
                            double_sided: match options.backface_type {
                                Some(BackfaceType::Visible) => true,
                                Some(BackfaceType::Hidden) => mirror.is_some(),
                                None => mat.double_sided || mirror.is_some(),
                            },
                            in_frustum,
                            view_z: mv.w_axis.z as f32,
                            data: InstanceData { mv: mat4_to_f32(&mv), nrm, misc: [flags, 0, 0, 0] },
                            shadow_mv,
                        });
                    }
                    if !in_frustum {
                        continue;
                    }
                    if g.lines.is_some() && ensure_pos_buffer(&ctx, g, mesh) {
                        ensure_mesh_bg(&ctx, g);
                        let flow = flow_prefs.as_ref().is_some_and(|names| ensure_flow(&ctx, g, mesh, names));
                        let spacing = if flow {
                            g.flow.as_ref().map_or(1.0, |f| f.spacing(options.flow_spacing, diag))
                        } else {
                            0.0
                        };
                        let flags =
                            if point_scalars { INST_FLAG_SCALAR } else { 0 } | if flow { INST_FLAG_FLOW } else { 0 };
                        aux.push(Aux {
                            kind: AuxKind::Segments { mesh: mi, edges: false, flow },
                            offset: (uniforms.len() as u64 * stride) as u32,
                            scalar: point_scalars,
                        });
                        let line_color = match (mesh.line_color, options.override_color) {
                            (Some(c), None) => [c[0], c[1], c[2], 1.0],
                            _ => uniform_base.color,
                        };
                        uniforms.push(DrawUniform {
                            color: line_color,
                            params: [options.line_width.max(0.5) * ps, 0.0, 0.0, spacing],
                            misc: [flags, 0, 0, 0],
                            ..uniform_base
                        });
                    }
                    if options.edges && g.icount > 0 && ensure_pos_buffer(&ctx, g, mesh) && ensure_edges(&ctx, g, mesh)
                    {
                        ensure_mesh_bg(&ctx, g);
                        aux.push(Aux {
                            kind: AuxKind::Segments { mesh: mi, edges: true, flow: false },
                            offset: (uniforms.len() as u64 * stride) as u32,
                            scalar: false,
                        });
                        uniforms.push(DrawUniform {
                            color: [options.edge_color[0], options.edge_color[1], options.edge_color[2], 1.0],
                            params: [options.line_width.max(0.5) * ps, 3e-4, 2e-6, 0.0],
                            ..uniform_base
                        });
                    }
                }
                Geometry::Field(fi) => {
                    let Some(f) = scene.fields.get(fi) else { continue };
                    match self.fields.prepare(&self.device, &self.layouts, f, &(view_m * m_world), splat_limit) {
                        Ok(draw) => field_draws.push(draw),
                        Err(e) => approx.push(e),
                    }
                }
                Geometry::Splats(si) => {
                    let Some(sd) = scene.splats.get(si) else { continue };
                    let Some((_, degree, sh_stride)) =
                        self.splats.ensure_set(&self.device, sd, splat_limit, &mut approx)
                    else {
                        continue;
                    };
                    let model = m_world * DMat4::from_translation(DVec3::from(sd.origin));
                    let mv = view_m * model;
                    // Camera position and forward direction in splat-local space, for the SH view direction.
                    let inv_model = model.inverse();
                    let cam_local = inv_model.transform_point3(eye);
                    let fwd_local =
                        inv_model.transform_vector3(inv_view.transform_vector3(DVec3::NEG_Z)).normalize_or_zero();
                    splat_pending.push(splats::Pending {
                        set: splats::set_key(sd),
                        index: si,
                        zrow: splats::z_row(&mv),
                        cull: if ortho {
                            Default::default()
                        } else {
                            crate::gpu_sort::Cull::new(&mv, &proj, [iw as f32, ih as f32])
                        },
                        ortho,
                        uniform_offset: (uniforms.len() as u64 * stride) as u32,
                    });
                    uniforms.push(DrawUniform {
                        mv: mat4_to_f32(&mv),
                        color: [cam_local.x as f32, cam_local.y as f32, cam_local.z as f32, degree as f32],
                        params: [sh_stride as f32, fwd_local.x as f32, fwd_local.y as f32, fwd_local.z as f32],
                        misc: [0; 4],
                    });
                }
                Geometry::Points(pi) => {
                    let (Some(pd), Some(Some(g))) = (scene.points.get(pi), sg.points.get(pi)) else { continue };
                    let model = m_world * DMat4::from_translation(DVec3::from(pd.origin));
                    let mv = view_m * model;
                    if !frustum.intersects_local_aabb(&g.local_bounds, &mv, sprite_pad) {
                        culled_instances += 1;
                        continue;
                    }
                    let shown = scene.shown_points(pi, options.point_history);
                    let mut start = 0;
                    for (ci, c) in g.chunks.iter().enumerate() {
                        let within = |i: usize| i.saturating_sub(start).min(c.count as usize) as u32;
                        let (first, end) = (within(shown.start), within(shown.end));
                        start += c.count as usize;
                        if first >= end {
                            continue;
                        }
                        let scalar_ok = scalar_on && c.scalar.is_some();
                        aux.push(Aux {
                            kind: AuxKind::PointChunk { set: pi, chunk: ci, first, end },
                            offset: (uniforms.len() as u64 * stride) as u32,
                            scalar: scalar_ok,
                        });
                        uniforms.push(DrawUniform {
                            mv: mat4_to_f32(&mv),
                            color: [color[0], color[1], color[2], 1.0],
                            params: sprite_params,
                            misc: [if scalar_ok { INST_FLAG_SCALAR } else { 0 }, 0, 0, 0],
                        });
                    }
                }
            }
        }
        if any_transmission {
            approx.push("KHR_materials_transmission is not rendered (surface drawn with its base alpha mode)".into());
        }
        // Skeleton bone overlay (`--armature`, F3D Shift+A): drawn unoccluded on top of geometry before tone mapping.
        let armature_offset: Option<u32> = if options.armature && !display_depth && mirror.is_none() {
            ensure_armature(&ctx, sg, scene).map(|arm| {
                let offset = (uniforms.len() as u64 * stride) as u32;
                let mv = view_m * DMat4::from_translation(DVec3::from(arm.origin));
                uniforms.push(DrawUniform {
                    mv: mat4_to_f32(&mv),
                    color: [1.0, 1.0, 1.0, 1.0],
                    params: [(options.line_width.max(0.5) * 1.5) * ps, 0.0, 0.0, 0.0],
                    misc: [0; 4],
                });
                offset
            })
        } else {
            None
        };
        // Splats are display-referred (3DGS colours are what the camera saw). When nothing else is drawn into the HDR
        // target the tone-mapping pass is switched to a plain clamp (exposure 1); otherwise they are tone mapped like
        // the rest of the frame.
        let mut splat_sort_note: Option<usize> = None;
        let splats_display = (!splat_pending.is_empty() || !field_draws.is_empty())
            && entries.is_empty()
            && aux.is_empty()
            && armature_offset.is_none()
            && sky_env.is_none()
            && !((options.grid || options.axes_grid) && !bounds.is_empty());
        if !splat_pending.is_empty() {
            // Replaced by the path that actually ran once the splats are planned.
            splat_sort_note = Some(approx.len());
            approx.push(String::new());
            approx.push("SH evaluated per splat (not per pixel)".into());
            approx.push(
                "gaussian splats: EWA with the affine projection Jacobian, 0.3 px low-pass, quads at 3 sigma".into(),
            );
            approx.push(if splats_display {
                "gaussian splat colours are display-referred: tone mapping and exposure are bypassed for this splat-only frame; they blend in sRGB values, as in training".into()
            } else {
                "gaussian splats are tone mapped like other geometry; they are drawn after opaque geometry and before translucent meshes".into()
            });
            if splat_pending.len() > 1 {
                approx
                    .push("multiple splat instances are sorted per instance, instances ordered by centre depth".into());
            }
        }
        let sort_translucent = matches!(options.blending, BlendingMode::Sort | BlendingMode::SortCpu);
        if sort_translucent {
            // Opaque entries sorted by state; translucent entries sorted back-to-front by view-space Z (most negative first).
            entries.sort_by(|a, b| {
                a.translucent.cmp(&b.translucent).then_with(|| {
                    if a.translucent {
                        a.view_z.total_cmp(&b.view_z)
                    } else {
                        (a.double_sided, a.mat, a.geom).cmp(&(b.double_sided, b.mat, b.geom))
                    }
                })
            });
        } else {
            entries.sort_by_key(|e| (e.translucent, e.double_sided, e.mat, e.geom));
        }
        self.last_culled_instances = culled_instances;
        let insts = &mut scratch.insts;
        let shadow_insts = &mut scratch.shadow_insts;
        let opaque_runs = &mut scratch.opaque_runs;
        let trans_runs = &mut scratch.trans_runs;
        let shadow_runs = &mut scratch.shadow_runs;
        for e in entries.iter() {
            if shadow_active && !e.translucent {
                let si = shadow_insts.len() as u32;
                shadow_insts.push(InstanceData { mv: e.shadow_mv, ..e.data });
                match shadow_runs.last_mut() {
                    Some(r) if r.geom == e.geom && r.mat == e.mat && r.first + r.count == si => r.count += 1,
                    _ => shadow_runs.push(Run {
                        geom: e.geom,
                        mat: e.mat,
                        first: si,
                        count: 1,
                        double_sided: e.double_sided,
                    }),
                }
            }
            if !e.in_frustum {
                continue;
            }
            let vi = insts.len() as u32;
            insts.push(e.data);
            let runs = if e.translucent { &mut *trans_runs } else { &mut *opaque_runs };
            match runs.last_mut() {
                Some(r)
                    if r.geom == e.geom
                        && r.mat == e.mat
                        && r.double_sided == e.double_sided
                        && r.first + r.count == vi =>
                {
                    r.count += 1;
                }
                _ => runs.push(Run { geom: e.geom, mat: e.mat, first: vi, count: 1, double_sided: e.double_sided }),
            }
        }
        let has_trans = !trans_runs.is_empty() && !display_depth;
        let has_oit = has_trans && options.blending == BlendingMode::Ddp;
        let has_alpha =
            has_trans && matches!(options.blending, BlendingMode::None | BlendingMode::Sort | BlendingMode::SortCpu);
        let has_stochastic = has_trans && options.blending == BlendingMode::Stochastic;
        if has_oit {
            approx.push("weighted blended OIT".into());
            if volume_frame.is_some() {
                approx.push(
                    "the volume joins the translucent meshes in the weighted blended OIT as one layer per pixel at its mean depth"
                        .into(),
                );
            }
        } else if has_alpha {
            approx.push(match options.blending {
                BlendingMode::None => "unsorted alpha blending (--blending=none)".into(),
                BlendingMode::SortCpu => "back-to-front sorted alpha blending (CPU sort)".into(),
                _ => "back-to-front sorted alpha blending".into(),
            });
        } else if has_stochastic {
            approx.push("stochastic screen-door transparency (--blending=stochastic)".into());
        }
        let ao_on = options.ambient_occlusion && !opaque_runs.is_empty();
        if ao_on {
            approx
                .push("screen-space ambient occlusion (16 samples, normals reconstructed from depth, 4x4 blur)".into());
        }
        if options.edges {
            approx.push("edges drawn as screen-space lines with a depth bias".into());
        }
        if points_mode || !scene.points.is_empty() {
            approx.push(match sprites {
                PointSprites::None => "points drawn as unlit round sprites".to_string(),
                PointSprites::Sphere => "point sprites: sphere shaded like F3D (colour scaled by 1 - r), spherical depth impostor, no scene lighting".to_string(),
                PointSprites::Gaussian => "point sprites: gaussian drawn with premultiplied alpha blending in draw order (F3D sorts or peels), depth tested, not depth writing".to_string(),
                PointSprites::Circle => "point sprites: circle outline (as F3D), edges thresholded at 50% opacity (no partial coverage)".to_string(),
                PointSprites::Stddev => "point sprites: stddev rings (1, 2, 3 sigma) as F3D, edges thresholded at 50% opacity".to_string(),
                PointSprites::Bound => "point sprites: bound box outline as F3D, edges thresholded at 50% opacity".to_string(),
                PointSprites::Cross => "point sprites: cross as F3D, edges thresholded at 50% opacity".to_string(),
            });
        }
        if scene.materials.iter().any(|m| m.unlit) {
            approx.push("KHR_materials_unlit surfaces output their plain colour (no lighting, IBL, shadows or AO); exposure and tone mapping still apply".into());
        }
        approx.push(match options.tone_mapping {
            _ if splats_display => "no tone mapping (clamp)".to_string(),
            ToneMapping::Aces => "ACES fitted (Hill) tone mapping".to_string(),
            ToneMapping::Khronos => "Khronos PBR Neutral tone mapping".to_string(),
            ToneMapping::None => "no tone mapping (clamp)".to_string(),
        });

        let has_oit = has_oit && !display_depth;
        let ao_on = ao_on && !display_depth;
        let shadow_active = shadow_active && !display_depth;
        let shadow_proj_f32 = mat4_to_f32(&shadow_proj);
        let shadow_key = if shadow_active {
            let sg_fp = self.scene_gpu.as_ref().expect("scene").fingerprint;
            let mut h = sg_fp ^ scene.revision.rotate_left(32) ^ 0xcbf2_9ce4_8422_2325;
            let mut mix = |v: u64| {
                h ^= v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                h = h.rotate_left(27).wrapping_mul(0x0000_0100_0000_01b3);
            };
            for col in shadow_proj_f32 {
                for v in col {
                    mix(u64::from(v.to_bits()));
                }
            }
            mix(shadow_runs.len() as u64);
            for r in shadow_runs.iter() {
                mix((r.geom as u64) ^ ((r.mat as u64) << 32));
                mix((u64::from(r.first)) ^ (u64::from(r.count) << 32));
            }
            for inst in shadow_insts.iter() {
                for col in inst.mv {
                    for v in col {
                        mix(u64::from(v.to_bits()));
                    }
                }
            }
            Some(h)
        } else {
            None
        };
        let shadow_dirty = shadow_active && (self.shadow.is_none() || self.shadow_cache_key != shadow_key);
        self.last_shadow_cached = shadow_active && !shadow_dirty;

        // Buffers.
        let device_arc = self.device.clone();
        let device = &*device_arc;
        Self::grow(
            device,
            &mut self.inst_buf,
            (insts.len() * std::mem::size_of::<InstanceData>()) as u64,
            wgpu::BufferUsages::VERTEX,
            "instances",
        );
        if shadow_dirty {
            Self::grow(
                device,
                &mut self.shadow_inst_buf,
                (shadow_insts.len() * std::mem::size_of::<InstanceData>()) as u64,
                wgpu::BufferUsages::VERTEX,
                "shadow instances",
            );
        }
        Self::grow(
            device,
            &mut self.draw_buf,
            (uniforms.len() as u64).max(1) * stride,
            wgpu::BufferUsages::UNIFORM,
            "draw uniforms",
        );
        if !insts.is_empty() {
            self.queue.write_buffer(&self.inst_buf.as_ref().expect("inst").buf, 0, bytemuck::cast_slice(insts));
        }
        if shadow_dirty && !shadow_insts.is_empty() {
            self.queue.write_buffer(
                &self.shadow_inst_buf.as_ref().expect("shadow inst").buf,
                0,
                bytemuck::cast_slice(shadow_insts),
            );
        }
        if !uniforms.is_empty() {
            let total = uniforms.len() * stride as usize;
            let bytes = &mut scratch.draw_staging;
            if bytes.len() < total {
                bytes.resize(total, 0);
            }
            for (i, u) in uniforms.iter().enumerate() {
                let off = i * stride as usize;
                bytes[off..off + std::mem::size_of::<DrawUniform>()].copy_from_slice(bytemuck::bytes_of(u));
            }
            self.queue.write_buffer(&self.draw_buf.as_ref().expect("draw").buf, 0, &bytes[..total]);
        }
        let splat_draws = if splat_pending.is_empty() {
            Vec::new()
        } else {
            self.splats.set_gpu_sort(self.splat_gpu_default && options.blending != BlendingMode::SortCpu);
            self.splats.plan_frame(&self.device, &self.queue, scene, splat_pending)
        };
        if let Some(i) = splat_sort_note {
            approx[i] = match self.splats.sort_path() {
                "GPU" => "gaussian splats sorted per frame on GPU (4-pass 8-bit LSD radix sort of view-space depth, stable by index, indirect draw)",
                _ => "gaussian splats sorted per frame on CPU (view-space depth, stable by index)",
            }
            .into();
        }
        self.ensure_targets(iw, ih, has_oit, ao_on, blur_sky);
        if shadow_active && self.shadow.is_none() {
            self.shadow_cache_key = None;
            self.shadow = Some((
                next_res_id(),
                make_tex(
                    &self.device,
                    "shadow map",
                    SHADOW_SIZE,
                    SHADOW_SIZE,
                    DEPTH_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                ),
            ));
        }
        let bar_on = scalar_bar;
        let lens_on = !display_depth && crate::lens::wanted(options);
        let fuse_tonemap =
            ss == 1 && !use_fxaa && !use_taa && !display_depth && !options.axes && !bar_on && !fs_on && !lens_on;
        let ds_split = opaque_runs.partition_point(|r| !r.double_sided);
        let has_ds_opaque = ds_split < opaque_runs.len();
        let has_cull_opaque = ds_split > 0;
        let early_z = ao_on
            && Self::override_view(&self.override_tex, &options.texture_base_color, true).is_none()
            && options.textures_transform.is_none();

        // Pipelines.
        {
            let l = &self.layouts;
            let p = &mut self.pipes;
            let d = &self.device;
            if fuse_tonemap {
                p.ensure(d, l, PipeKey::TonemapDirect { format });
            } else {
                p.ensure(d, l, if display_depth { PipeKey::DisplayDepth } else { PipeKey::Tonemap });
                p.ensure(
                    d,
                    l,
                    PipeKey::Final {
                        mode: if ss == 2 {
                            FinalMode::Downsample
                        } else if use_fxaa {
                            FinalMode::Fxaa
                        } else {
                            FinalMode::Copy
                        },
                        format,
                    },
                );
            }
            if has_ds_opaque {
                p.ensure(d, l, PipeKey::Mesh { cull_back: false, prepass: early_z });
            }
            if has_cull_opaque {
                p.ensure(d, l, PipeKey::Mesh { cull_back: true, prepass: early_z });
            }
            if has_oit {
                p.ensure(d, l, PipeKey::MeshOit);
                p.ensure(d, l, PipeKey::OitComposite);
            }
            if has_alpha {
                p.ensure(d, l, PipeKey::MeshAlpha);
            }
            if has_stochastic {
                p.ensure(d, l, PipeKey::MeshStochastic);
            }
            if shadow_dirty || (ao_on && has_ds_opaque) {
                p.ensure(d, l, PipeKey::Depth { cull_back: false });
            }
            if ao_on && has_cull_opaque {
                p.ensure(d, l, PipeKey::Depth { cull_back: true });
            }
            if ao_on {
                p.ensure(d, l, PipeKey::Ssao);
                p.ensure(d, l, PipeKey::Blur);
            }
            for a in aux.iter() {
                p.ensure(
                    d,
                    l,
                    match a.kind {
                        AuxKind::PointChunk { .. } => cloud_key,
                        AuxKind::MeshPoints { .. } => PipeKey::Points { compact: false, variant: point_variant },
                        AuxKind::Segments { .. } => PipeKey::Lines,
                    },
                );
            }
            if cloud_depth && aux.iter().any(|a| matches!(a.kind, AuxKind::PointChunk { .. })) {
                p.ensure(d, l, PipeKey::PointCloudDepth);
            }
            if options.grid && !bounds.is_empty() {
                p.ensure(d, l, PipeKey::Grid);
            }
            if options.axes_grid && !bounds.is_empty() {
                p.ensure(d, l, PipeKey::AxesGrid);
            }
            if armature_offset.is_some() {
                p.ensure(d, l, PipeKey::LinesOverlay);
            }
            if !splat_pending.is_empty() {
                self.splats.ensure_pipeline(d, l);
                self.splats.set_variant(d, l, !options.burns.is_empty(), lens_on && crate::lens::moving(options));
            }
            if sky_env.is_some() {
                p.ensure(d, l, PipeKey::Sky { depth: !blur_sky });
                if blur_sky {
                    p.ensure(d, l, PipeKey::BokehDir);
                    p.ensure(d, l, PipeKey::BokehRhomboid);
                }
            }
            if use_taa {
                p.ensure(d, l, PipeKey::Taa);
            }
            if options.axes {
                p.ensure(d, l, PipeKey::Axes);
            }
            if scalar_bar {
                p.ensure(d, l, PipeKey::Bar);
            }
        }

        if volume_frame.is_some() {
            self.volumes.ensure_pipeline(&self.device, &self.layouts, has_oit);
        }
        tm("pipelines ready", t0);
        // Frame uniform.
        let mut flags = 0u32;
        if ortho {
            flags |= FLAG_ORTHO;
        }
        if shadow_active {
            flags |= FLAG_SHADOWS;
        }
        if ao_on {
            flags |= FLAG_AO;
        }
        if scalar_on || (display_depth && options.scalar_coloring.is_some()) {
            flags |= FLAG_SCALAR;
        }
        if scalar_direct {
            flags |= FLAG_SCALAR_DIRECT;
        }
        if uncertified_field.is_some() {
            flags |= FLAG_SCALAR_UNCERTIFIED;
        }
        if target_srgb {
            flags |= FLAG_TARGET_SRGB;
        }
        if opaque_alpha {
            flags |= FLAG_OPAQUE_ALPHA;
        }
        if options.override_color.is_some() {
            flags |= FLAG_OVERRIDE_COLOR;
        }
        if options.override_metallic.is_some() {
            flags |= FLAG_OVERRIDE_METALLIC;
        }
        if options.override_roughness.is_some() {
            flags |= FLAG_OVERRIDE_ROUGHNESS;
        }
        if opacity_override.is_some() {
            flags |= FLAG_OPACITY;
        }
        if self.mirror.is_some() {
            flags |= FLAG_MIRROR;
        }
        let ov_base = Self::override_view(&self.override_tex, &options.texture_base_color, true);
        let ov_mr = Self::override_view(&self.override_tex, &options.texture_material, false);
        let ov_normal = Self::override_view(&self.override_tex, &options.texture_normal, false);
        let ov_emis = Self::override_view(&self.override_tex, &options.texture_emissive, true);
        let ov_matcap = Self::override_view(&self.override_tex, &options.texture_matcap, true);
        for (view, flag) in [
            (ov_base, FLAG_OV_BASE_TEX),
            (ov_mr, FLAG_OV_MR_TEX),
            (ov_normal, FLAG_OV_NORMAL_TEX),
            (ov_emis, FLAG_OV_EMIS_TEX),
            (ov_matcap, FLAG_MATCAP),
        ] {
            if view.is_some() {
                flags |= flag;
            }
        }
        if options.checkerboard {
            flags |= FLAG_CHECKER;
        }
        if options.emissive_factor.is_some() {
            flags |= FLAG_OV_EMIS_FACTOR;
        }
        if options.normal_scale.is_some() {
            flags |= FLAG_OV_NORMAL_SCALE;
        }
        if options.base_ior.is_some() {
            flags |= FLAG_OV_IOR;
        }
        match options.unlit {
            Some(true) => flags |= FLAG_FORCE_UNLIT,
            Some(false) => flags |= FLAG_FORCE_LIT,
            None => {}
        }
        let (tex_xf0, tex_xf1) = match options.textures_transform {
            Some(m) => ([m[0][0], m[0][1], m[0][2], 0.0], [m[1][0], m[1][1], m[1][2], 0.0]),
            None => ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
        };
        let ef = options.emissive_factor.unwrap_or([0.0; 3]);
        let oc = options.override_color.unwrap_or([1.0; 3]);
        let (slo, shi) = scalar_range.unwrap_or((0.0, 1.0));
        let frame = FrameUniform {
            proj: mat4_to_f32(&proj),
            inv_proj: mat4_to_f32(&proj.inverse()),
            shadow_from_view: mat4_to_f32(&shadow_from_view),
            env_from_view: mat4_to_f32(&env_from_view),
            view_rot: mat4_to_f32(&view_rot),
            sh: ambient_env.sh,
            lights: light_arr,
            viewport: [iw as f32, ih as f32, 1.0 / iw as f32, 1.0 / ih as f32],
            bg: options.background,
            misc0: [near as f32, far as f32, if splats_display { 1.0 } else { 2.0f32.powf(options.exposure) }, ps],
            misc1: [ambient_intensity, ambient_env.max_lod, slo, shi],
            misc2: [
                num_lights as u32,
                flags,
                match options.tone_mapping {
                    _ if splats_display => 0,
                    ToneMapping::None => 0,
                    ToneMapping::Aces => 1,
                    ToneMapping::Khronos => 2,
                },
                (if use_taa { options.seed.wrapping_add(u64::from(taa_frame)) } else { options.seed } & 0x3ff) as u32,
            ],
            override_color: [oc[0], oc[1], oc[2], opacity_override.unwrap_or(1.0)],
            override_mr: [
                options.override_metallic.unwrap_or(0.0),
                options.override_roughness.unwrap_or(0.5),
                options.point_size.max(1.0),
                options.line_width.max(0.5),
            ],
            edge_color: [options.edge_color[0], options.edge_color[1], options.edge_color[2], 1.0],
            ov0: [ef[0], ef[1], ef[2], options.normal_scale.unwrap_or(1.0)],
            ov1: [options.base_ior.unwrap_or(1.5), 0.0, 0.0, 0.0],
            flow: [
                options.flow_phase(),
                if options.flow_dash.is_finite() { options.flow_dash.clamp(0.01, 1.0) } else { 0.35 },
                0.0,
                0.0,
            ],
            burns: {
                let mut out = [[0.0, 0.0, 0.0, -1.0]; 4];
                for (b, to) in options.burns.iter().rev().zip(out.as_chunks_mut::<2>().0) {
                    let at = view_m.transform_point3(DVec3::from(b.at)).as_vec3();
                    let up = view_m.transform_vector3(DVec3::from(b.up)).normalize_or_zero().as_vec3();
                    to[0] = at.extend(b.age.max(0.0)).to_array();
                    to[1] = up.extend(b.reach).to_array();
                }
                out
            },
            axis_colors: {
                let enc = |c: f32| {
                    let x = c.clamp(0.0, 1.0);
                    if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
                };
                let to_srgb = |opt: Option<[f32; 3]>, def: [f32; 3]| -> [f32; 4] {
                    match opt {
                        Some(l) => [enc(l[0]), enc(l[1]), enc(l[2]), 1.0],
                        None => [def[0], def[1], def[2], 1.0],
                    }
                };
                [
                    to_srgb(options.x_color, [0.9, 0.25, 0.25]),
                    to_srgb(options.y_color, [0.3, 0.8, 0.3]),
                    to_srgb(options.z_color, [0.3, 0.45, 0.95]),
                ]
            },
            tex_xf0,
            tex_xf1,
            misc3: [shadow_texel, 0.0008, (diag * 0.05) as f32, 1.5],
            misc4: if scalar_bar { scalar_bar::bar_rect(w, h, options.font_scale).map(|v| v * ps) } else { [0.0; 4] },
        };
        self.queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame));
        if let Some(vf) = &volume_frame {
            self.volumes.write_uniform(&self.queue, &view_m, vf.color_range, &vf.opacity, options.volume_unit_distance);
        }
        if shadow_dirty {
            let sf = FrameUniform { proj: shadow_proj_f32, ..frame };
            self.queue.write_buffer(&self.shadow_frame_buf, 0, bytemuck::bytes_of(&sf));
        }
        if !fuse_tonemap || has_oit || ao_on {
            let post = PostParams {
                target_srgb: u32::from(target_srgb),
                mode: 0,
                a: u32::from(opaque_alpha),
                b: 0,
                texel: [1.0 / iw as f32, 1.0 / ih as f32, 0.0, 0.0],
            };
            self.queue.write_buffer(&self.post_buf, 0, bytemuck::bytes_of(&post));
        }
        if use_taa {
            let weight = if taa_frame == 0 {
                1.0
            } else if taa_frame < TAA_WINDOW_SAMPLES {
                1.0 / (taa_frame + 1) as f32
            } else {
                0.0
            };
            let tp = PostParams { target_srgb: 0, mode: 0, a: 0, b: 0, texel: [weight, 0.0, 0.0, 0.0] };
            self.queue.write_buffer(&self.taa_buf, 0, bytemuck::bytes_of(&tp));
        }
        if blur_sky {
            let scaled_coc = blur_coc * ps;
            let step = 2.0 / scaled_coc.max(8.0);
            let bp = PostParams {
                target_srgb: 0,
                mode: 0,
                a: 0,
                b: 0,
                texel: [1.0 / iw as f32, 1.0 / ih as f32, scaled_coc, step],
            };
            self.queue.write_buffer(&self.bokeh_buf, 0, bytemuck::bytes_of(&bp));
        }

        // Grid uniform.
        let grid_on = options.grid && !bounds.is_empty() && !display_depth;
        if grid_on {
            let reference = if up_world.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
            let u = up_world.cross(reference).normalize();
            let v = up_world.cross(u).normalize();
            let h_min = grid_plane_height(&bounds, up_world, options.grid_absolute);
            let centre = bounds.center();
            let plane_c = centre - up_world * (centre.dot(up_world) - h_min);
            let (major, subdiv) = grid_spacing(options, diag);
            let spacing = major / subdiv;
            let (cu, cv) = (plane_c.dot(u), plane_c.dot(v));
            let lum = 0.2126 * options.background[0] + 0.7152 * options.background[1] + 0.0722 * options.background[2];
            let gc = match options.grid_color {
                Some(c) => [c[0], c[1], c[2], 1.0],
                None if lum > 0.35 => [0.12, 0.12, 0.12, 1.0],
                None => [0.8, 0.8, 0.8, 1.0],
            };
            let cv3 = view_m.transform_point3(plane_c);
            let uv3 = view_m.transform_vector3(u);
            let vv3 = view_m.transform_vector3(v);
            let any_axis_color = options.x_color.is_some() || options.y_color.is_some() || options.z_color.is_some();
            let (axis_u_color, axis_v_color) = if any_axis_color {
                let srgb = |r: f64, g: f64, b: f64| {
                    [
                        igv_scene::srgb_to_linear(r) as f32,
                        igv_scene::srgb_to_linear(g) as f32,
                        igv_scene::srgb_to_linear(b) as f32,
                    ]
                };
                let cx = options.x_color.unwrap_or_else(|| srgb(249.0 / 255.0, 67.0 / 255.0, 6.0 / 255.0));
                let cy = options.y_color.unwrap_or_else(|| srgb(122.0 / 255.0, 1.0, 122.0 / 255.0));
                let cz = options.z_color.unwrap_or_else(|| srgb(120.0 / 255.0, 139.0 / 255.0, 1.0));
                let blend = |d: DVec3| {
                    let (fx, fy, fz) = (d.x.abs() as f32, d.y.abs() as f32, d.z.abs() as f32);
                    let sum = (fx + fy + fz).max(1e-6);
                    [
                        (cx[0] * fx + cy[0] * fy + cz[0] * fz) / sum,
                        (cx[1] * fx + cy[1] * fy + cz[1] * fz) / sum,
                        (cx[2] * fx + cy[2] * fy + cz[2] * fz) / sum,
                        1.0,
                    ]
                };
                (blend(u), blend(v))
            } else {
                ([0.0; 4], [0.0; 4])
            };
            let g = GridUniform {
                center_view: [cv3.x as f32, cv3.y as f32, cv3.z as f32, 0.0],
                u_view: [uv3.x as f32, uv3.y as f32, uv3.z as f32, 0.0],
                v_view: [vv3.x as f32, vv3.y as f32, vv3.z as f32, 0.0],
                dims: [(diag * 3.0) as f32, spacing as f32, (diag * 2.5) as f32, subdiv as f32],
                phase: [
                    (cu / spacing).rem_euclid(1.0) as f32,
                    (cv / spacing).rem_euclid(1.0) as f32,
                    (cu / major).rem_euclid(1.0) as f32,
                    (cv / major).rem_euclid(1.0) as f32,
                ],
                color: gc,
                axis_u_color,
                axis_v_color,
                origin_uv: [cu as f32, cv as f32, 0.0, 0.0],
            };
            self.queue.write_buffer(&self.grid_buf, 0, bytemuck::bytes_of(&g));
        }

        // Axes grid uniform: gridlines on the back faces of the bounding box.
        let axes_grid_on = options.axes_grid && !bounds.is_empty() && !display_depth;
        let mut axes_grid_count = 0u32;
        if axes_grid_on {
            let lum = 0.2126 * options.background[0] + 0.7152 * options.background[1] + 0.0722 * options.background[2];
            let c = match options.grid_color {
                Some(c) => [c[0], c[1], c[2]],
                None if lum > 0.35 => [0.12, 0.12, 0.12],
                None => [0.8, 0.8, 0.8],
            };
            let forward = inv_view.transform_vector3(DVec3::NEG_Z);
            let mut u = AxesGridUniform { color: [c[0], c[1], c[2], 0.75], ..Default::default() };
            let mut n = 0usize;
            for (p0, p1) in axes_grid_segments(&bounds, eye, forward, ortho) {
                if n >= AXES_GRID_MAX_SEGS {
                    break;
                }
                let a = view_m.transform_point3(p0);
                let b = view_m.transform_point3(p1);
                u.segs[n * 2] = [a.x as f32, a.y as f32, a.z as f32, 1.0];
                u.segs[n * 2 + 1] = [b.x as f32, b.y as f32, b.z as f32, 1.0];
                n += 1;
            }
            axes_grid_count = n as u32;
            self.queue.write_buffer(&self.axes_grid_buf, 0, bytemuck::bytes_of(&u));
        }

        // ---- Bind groups (cached across frames; zero allocations on steady-state orbits) ---------------------
        let d = &self.defaults;
        let draw_slot = self.draw_buf.as_ref().expect("draw");
        let draw_gen = draw_slot.id;
        if self.frame_bgs.as_ref().is_none_or(|(g, _, _)| *g != draw_gen) {
            let draw_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &draw_slot.buf,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniform>() as u64),
            });
            let fbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("frame bg"),
                layout: &self.layouts.frame,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: draw_binding.clone() },
                ],
            });
            let sbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow frame bg"),
                layout: &self.layouts.frame,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.shadow_frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: draw_binding },
                ],
            });
            self.frame_bgs = Some((draw_gen, fbg, sbg));
        }
        let (cmap_id, cmap_view) = if scalar_on || (display_depth && options.scalar_coloring.is_some()) {
            self.cmaps.get(&self.cmap_key).map_or((0, &d.dummy_lut), |c| (c.0, &c.2))
        } else {
            (0, &d.dummy_lut)
        };
        let targets = self.targets.as_ref().expect("targets");
        let (ao_gen, ao_view) = if ao_on {
            let ao = targets.ao.as_ref().expect("ao");
            (ao.id, &ao.blur.view)
        } else {
            (0, &d.white_r8)
        };
        let (shadow_gen, shadow_view) = if shadow_active {
            let (sg_id, sh) = self.shadow.as_ref().expect("shadow");
            (*sg_id, &sh.view)
        } else {
            (0, &d.dummy_depth)
        };
        let brdf_view = self.ibl.brdf_view.as_ref().expect("brdf lut");
        let env_key = EnvBgKey {
            env_id: ambient_env.id,
            shadow_gen,
            ao_gen,
            cmap_id,
            ov_ids: [
                ov_base.map_or(0, |v| v.0),
                ov_mr.map_or(0, |v| v.0),
                ov_normal.map_or(0, |v| v.0),
                ov_emis.map_or(0, |v| v.0),
                ov_matcap.map_or(0, |v| v.0),
            ],
        };
        if self.env_bg_cache.as_ref().is_none_or(|(k, _)| *k != env_key) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("env bg"),
                layout: &self.layouts.env_res,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&ambient_env.cube_view),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&d.clamp_sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(brdf_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(shadow_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&d.shadow_sampler) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(ao_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(cmap_view) },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(ov_base.map_or(&d.white, |v| v.1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(ov_mr.map_or(&d.white, |v| v.1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(ov_normal.map_or(&d.flat_normal, |v| v.1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(ov_emis.map_or(&d.white, |v| v.1)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(ov_matcap.map_or(&d.white, |v| v.1)),
                    },
                ],
            });
            self.env_bg_cache = Some((env_key, bg));
        }
        if self.cmap_bg_cache.as_ref().is_none_or(|(id, _)| *id != cmap_id) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cmap bg"),
                layout: &self.layouts.cmap,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(cmap_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&d.clamp_sampler) },
                ],
            });
            self.cmap_bg_cache = Some((cmap_id, bg));
        }
        if let Some(e) = &sky_env
            && let Some(equi_view) = e.equi_view.as_ref()
            && self.sky_bg_cache.as_ref().is_none_or(|(id, _)| *id != e.id)
        {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky bg"),
                layout: &self.layouts.skybox,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(equi_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.ibl.sampler) },
                ],
            });
            self.sky_bg_cache = Some((e.id, bg));
        }
        if use_taa {
            let t = self.taa.as_mut().expect("taa");
            if t.bgs.as_ref().is_none_or(|b| b.ldr_gen != targets.id) {
                let prev_taa = Self::make_post_bg(
                    device,
                    &self.layouts.post,
                    &self.taa_buf,
                    &d.clamp_sampler,
                    "taa bg (prev)",
                    &targets.ldr.view,
                    &t.prev.view,
                );
                let curr_taa = Self::make_post_bg(
                    device,
                    &self.layouts.post,
                    &self.taa_buf,
                    &d.clamp_sampler,
                    "taa bg (curr)",
                    &targets.ldr.view,
                    &t.curr.view,
                );
                let prev_final = Self::make_post_bg(
                    device,
                    &self.layouts.post,
                    &self.post_buf,
                    &d.clamp_sampler,
                    "final taa bg (prev)",
                    &t.prev.view,
                    &t.prev.view,
                );
                let curr_final = Self::make_post_bg(
                    device,
                    &self.layouts.post,
                    &self.post_buf,
                    &d.clamp_sampler,
                    "final taa bg (curr)",
                    &t.curr.view,
                    &t.curr.view,
                );
                t.bgs = Some(TaaBgs { ldr_gen: targets.id, prev_taa, curr_taa, prev_final, curr_final });
            }
        }
        let vol_bg = volume_frame.as_ref().and_then(|_| {
            let lut = self.cmaps.get(&self.cmap_key).map_or(&d.dummy_lut, |c| &c.2);
            self.volumes.bind_group(device, &targets.depth.view, lut)
        });
        let (_, frame_bg, shadow_frame_bg) = self.frame_bgs.as_ref().expect("frame bgs");
        let env_bg = &self.env_bg_cache.as_ref().expect("env bg").1;
        let cmap_bg = &self.cmap_bg_cache.as_ref().expect("cmap bg").1;
        let sky_bg = sky_env.as_ref().map(|_| &self.sky_bg_cache.as_ref().expect("sky bg").1);
        let grid_bg = &self.grid_bg;
        let axes_grid_bg = &self.axes_grid_bg;
        let hdr_bg = &targets.hdr_bg;
        let (taa_bg, final_bg) = if use_taa {
            let bgs = self.taa.as_ref().expect("taa").bgs.as_ref().expect("taa bgs");
            (Some(&bgs.prev_taa), &bgs.curr_final)
        } else {
            (None, &targets.final_ldr_bg)
        };
        let oit_bg = targets.oit.as_ref().map(|(_, _, bg)| bg);
        let blur_bg = targets.ao.as_ref().map(|a| &a.blur_bg);
        let depth_display_bg = display_depth.then_some(&targets.depth_tex_bg);
        let bokeh_bgs = blur_sky.then(|| {
            let b = targets.blur.as_ref().expect("blur");
            (&b.dir_bg, &b.rhomboid_bg)
        });
        let ssao_depth_bg = ao_on.then_some(&targets.depth_tex_bg);

        // ---- Encode ------------------------------------------------------------------------------------------
        let sg = self.scene_gpu.as_ref().expect("scene");
        let pipes = &self.pipes;
        let inst_buf = &self.inst_buf.as_ref().expect("inst").buf;
        self.splats.record_sort(device, &self.queue, enc);

        // Meshes without a base bind group (no lines/edges/points yet) still need one for group 3.
        // `ensure_mesh_bg` is cheap; make sure every drawn mesh has it before the pass borrows `sg`.

        // 1. Shadow map (cached across camera orbits when light, geometry, and casters are unchanged).
        if shadow_dirty {
            let (_, sh) = self.shadow.as_ref().expect("shadow");
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &sh.view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipes.get(PipeKey::Depth { cull_back: false }));
            pass.set_bind_group(0, shadow_frame_bg, &[0]);
            draw_mesh_runs(
                &mut pass,
                sg,
                shadow_runs,
                &self.shadow_inst_buf.as_ref().expect("shadow inst").buf,
                1,
                false,
            );
        }

        // 2. SSAO: shared Early-Z depth prepass into `targets.depth`, occlusion, blur.
        if ao_on {
            let ao = targets.ao.as_ref().expect("ao");
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ao prepass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                for (slice, cull_back) in [(&opaque_runs[ds_split..], false), (&opaque_runs[..ds_split], true)] {
                    if slice.is_empty() {
                        continue;
                    }
                    pass.set_pipeline(pipes.get(PipeKey::Depth { cull_back }));
                    pass.set_bind_group(0, frame_bg, &[0]);
                    draw_mesh_runs(&mut pass, sg, slice, inst_buf, 1, false);
                }
            }
            for (label, key, view, bg0, bg1) in [
                ("ssao", PipeKey::Ssao, &ao.raw.view, ssao_depth_bg, None),
                ("ao blur", PipeKey::Blur, &ao.blur.view, None, blur_bg),
            ] {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(key));
                if let Some(bg) = bg0 {
                    pass.set_bind_group(0, frame_bg, &[0]);
                    pass.set_bind_group(1, bg, &[]);
                }
                if let Some(bg) = bg1 {
                    pass.set_bind_group(0, bg, &[]);
                }
                pass.draw(0..3, 0..1);
            }
        }

        // 2b. Blurred HDRI skybox background (F3D hexagonal bokeh blur into HDR before opaque geometry).
        if let (Some(bg), Some((dir_bg, rh_bg))) = (sky_bg, bokeh_bgs) {
            let b = targets.blur.as_ref().expect("blur");
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sky for blur"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &b.bg.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(PipeKey::Sky { depth: false }));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, bg, &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bokeh dir"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &b.vert.view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &b.diag.view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(PipeKey::BokehDir));
                pass.set_bind_group(0, dir_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bokeh rhomboid"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(PipeKey::BokehRhomboid));
                pass.set_bind_group(0, rh_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // 3. Main HDR pass.
        {
            let hdr_load =
                if bokeh_bgs.is_some() { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) };
            let depth_load = if early_z { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(0.0) };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr.view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: hdr_load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth.view,
                    depth_ops: Some(wgpu::Operations { load: depth_load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if bokeh_bgs.is_none()
                && let Some(bg) = sky_bg
            {
                pass.set_pipeline(pipes.get(PipeKey::Sky { depth: true }));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, bg, &[]);
                pass.draw(0..3, 0..1);
            }
            // Opaque meshes, grouped by culling mode (sorted false before true, drawn double-sided first).
            for (slice, cull_back) in [(&opaque_runs[ds_split..], false), (&opaque_runs[..ds_split], true)] {
                if slice.is_empty() {
                    continue;
                }
                pass.set_pipeline(pipes.get(PipeKey::Mesh { cull_back, prepass: early_z }));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, env_bg, &[]);
                draw_mesh_runs(&mut pass, sg, slice, inst_buf, 2, true);
            }
            // Stochastic translucent meshes: alpha-hashed screen-door discard, depth-writing.
            if has_stochastic {
                pass.set_pipeline(pipes.get(PipeKey::MeshStochastic));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, env_bg, &[]);
                draw_mesh_runs(&mut pass, sg, trans_runs, inst_buf, 2, true);
            }
            // Points, segments and edges.
            let mut current: Option<PipeKey> = None;
            for a in aux.iter() {
                let key = match a.kind {
                    AuxKind::PointChunk { .. } => cloud_key,
                    AuxKind::MeshPoints { .. } => PipeKey::Points { compact: false, variant: point_variant },
                    AuxKind::Segments { .. } => PipeKey::Lines,
                };
                if current != Some(key) {
                    pass.set_pipeline(pipes.get(key));
                    pass.set_bind_group(2, cmap_bg, &[]);
                    current = Some(key);
                }
                pass.set_bind_group(0, frame_bg, &[a.offset]);
                match a.kind {
                    AuxKind::PointChunk { set, chunk, first, end } => {
                        let Some(Some(g)) = sg.points.get(set) else { continue };
                        let c = &g.chunks[chunk];
                        let bg = if a.scalar { c.scalar.as_ref().map_or(&c.base_bg, |s| &s.1) } else { &c.base_bg };
                        pass.set_bind_group(1, bg, &[]);
                        if cloud_key == PipeKey::PointCloud {
                            if cloud_depth && end - first >= CLOUD_DEPTH_COUNT {
                                // Only points that are shown may hide others.
                                let sample = first.div_ceil(CLOUD_SAMPLE) * 3..end.div_ceil(CLOUD_SAMPLE) * 3;
                                pass.set_pipeline(pipes.get(PipeKey::PointCloudDepth));
                                pass.draw(sample, 0..1);
                                pass.set_pipeline(pipes.get(cloud_key));
                            }
                            pass.draw(first * 3..end * 3, 0..1);
                        } else {
                            pass.set_vertex_buffer(0, c.buf.slice(..));
                            pass.draw(0..4, first..end);
                        }
                    }
                    AuxKind::MeshPoints { mesh } => {
                        let Some(Some(g)) = sg.meshes.get(mesh) else { continue };
                        let bg = if a.scalar { g.scalar.as_ref().map(|s| &s.bg) } else { g.base_bg.as_ref() };
                        let Some(bg) = bg else { continue };
                        pass.set_bind_group(1, bg, &[]);
                        pass.set_vertex_buffer(0, g.vbuf.slice(..));
                        pass.draw(0..4, 0..g.vcount);
                    }
                    AuxKind::Segments { mesh, edges, flow } => {
                        let Some(Some(g)) = sg.meshes.get(mesh) else { continue };
                        let seg = if edges { g.edges.as_ref() } else { g.lines.as_ref() };
                        let bg = if a.scalar { g.scalar.as_ref().map(|s| &s.bg) } else { g.base_bg.as_ref() };
                        let (Some((buf, n)), Some(bg)) = (seg, bg) else { continue };
                        pass.set_bind_group(1, bg, &[]);
                        let flow_bg = if flow { g.flow.as_ref().map(|f| &f.bg) } else { None };
                        pass.set_bind_group(3, flow_bg.unwrap_or(&self.flow_dummy_bg), &[]);
                        pass.set_vertex_buffer(0, buf.slice(..));
                        pass.draw(0..6, 0..*n);
                    }
                }
            }
            if grid_on {
                pass.set_pipeline(pipes.get(PipeKey::Grid));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, grid_bg, &[]);
                pass.draw(0..6, 0..1);
            }
            if axes_grid_on && axes_grid_count > 0 {
                pass.set_pipeline(pipes.get(PipeKey::AxesGrid));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, axes_grid_bg, &[]);
                pass.draw(0..6, 0..axes_grid_count);
            }
            if !(splat_draws.is_empty() && field_draws.is_empty()) && !display_depth {
                // Radiance fields, then the splats.
                // Gaussian splats: depth-tested against the opaque depth, sorted front to back, not depth-writing. They
                // blend in their own layer, so what follows them needs a new pass.
                drop(pass);
                let t = targets;
                if !field_draws.is_empty() {
                    let hdr = (&t.hdr.tex, &t.hdr.view);
                    self.fields.encode(device, enc, frame_bg, &mut field_draws, hdr, &t.depth.view);
                }
                if !splat_draws.is_empty() {
                    self.splats.encode(device, enc, frame_bg, &splat_draws, &t.hdr.tex, &t.hdr.view, &t.depth.tex);
                }
                pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("after splats"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr.view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth.view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            // Alpha-blended translucent meshes (`none`, `sort`, `sort_cpu`), depth-tested, not depth-writing.
            if has_alpha {
                pass.set_pipeline(pipes.get(PipeKey::MeshAlpha));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, env_bg, &[]);
                draw_mesh_runs(&mut pass, sg, trans_runs, inst_buf, 2, true);
            }
        }

        // 3b. Volume rendering over the opaque frame, stopping at its depth (into the OIT targets when translucent meshes
        // are drawn, below).
        if let (Some(bg), false, false) = (&vol_bg, has_oit, display_depth) {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr.view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.volumes.encode(&mut pass, frame_bg, bg, false);
        }

        // 4. Translucent meshes: weighted blended OIT, then composite onto the HDR target.
        if has_oit {
            let (accum, reveal, _) = targets.oit.as_ref().expect("oit");
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("oit"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &accum.view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &reveal.view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth.view,
                        depth_ops: None,
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(PipeKey::MeshOit));
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, env_bg, &[]);
                draw_mesh_runs(&mut pass, sg, trans_runs, inst_buf, 2, true);
            }
            if let Some(bg) = &vol_bg {
                let load = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("volume oit"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment { view: &accum.view, resolve_target: None, ops: load }),
                        Some(wgpu::RenderPassColorAttachment { view: &reveal.view, resolve_target: None, ops: load }),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                self.volumes.encode(&mut pass, frame_bg, bg, true);
            }
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("oit composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr.view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipes.get(PipeKey::OitComposite));
            pass.set_bind_group(0, oit_bg.expect("oit bg"), &[]);
            pass.draw(0..3, 0..1);
        }

        // 4b. Skeleton armature overlay (`--armature`): crisp white bone lines drawn over opaque & translucent surfaces.
        if let (Some(offset), Some(Some(arm))) = (armature_offset, sg.armature.as_ref()) {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("armature"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr.view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipes.get(PipeKey::LinesOverlay));
            pass.set_bind_group(0, frame_bg, &[offset]);
            pass.set_bind_group(1, &arm.bg, &[]);
            pass.set_bind_group(2, cmap_bg, &[]);
            pass.set_bind_group(3, &self.flow_dummy_bg, &[]);
            pass.set_vertex_buffer(0, arm.segs.slice(..));
            pass.draw(0..6, 0..arm.count);
        }

        // The finished picture goes to the lens first, if there is one, then to the user's shader, then to `target`.
        let finished = target;
        let before_shader = if fs_on { self.final_tex.as_ref().expect("final tex").1.clone() } else { target.clone() };
        let before_lens = lens_on.then(|| {
            let lens = self.lens.get_or_insert_with(|| crate::lens::Lens::new(&self.device));
            lens.target(&self.device, (w, h), format)
        });
        let target = before_lens.as_ref().unwrap_or(&before_shader);

        // 5. Tone mapping (fused straight into `target` when no AA / overlay / final-shader follows, else via LDR).
        if fuse_tonemap {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap direct"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipes.get(PipeKey::TonemapDirect { format }));
            pass.set_bind_group(0, frame_bg, &[0]);
            pass.set_bind_group(1, hdr_bg, &[]);
            pass.draw(0..3, 0..1);
        } else {
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(if display_depth { "display depth" } else { "tonemap" }),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.ldr.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if let Some(dbg) = depth_display_bg {
                    pass.set_pipeline(pipes.get(PipeKey::DisplayDepth));
                    pass.set_bind_group(0, frame_bg, &[0]);
                    pass.set_bind_group(1, dbg, &[]);
                    pass.set_bind_group(2, cmap_bg, &[]);
                } else {
                    pass.set_pipeline(pipes.get(PipeKey::Tonemap));
                    pass.set_bind_group(0, frame_bg, &[0]);
                    pass.set_bind_group(1, hdr_bg, &[]);
                }
                pass.draw(0..3, 0..1);
            }
            if options.axes || bar_on {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("overlay"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.ldr.view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if options.axes {
                    let size = ((iw.min(ih) as f32) * 0.18).max(64.0 * ps).min(iw.min(ih) as f32);
                    let margin = 8.0 * ps;
                    pass.set_viewport(margin, ih as f32 - margin - size, size, size, 0.0, 1.0);
                    pass.set_pipeline(pipes.get(PipeKey::Axes));
                    pass.set_bind_group(0, frame_bg, &[0]);
                    pass.set_bind_group(1, cmap_bg, &[]);
                    pass.draw(0..84, 0..1);
                    pass.set_viewport(0.0, 0.0, iw as f32, ih as f32, 0.0, 1.0);
                }
                if bar_on {
                    pass.set_pipeline(pipes.get(PipeKey::Bar));
                    pass.set_bind_group(0, frame_bg, &[0]);
                    pass.set_bind_group(1, cmap_bg, &[]);
                    pass.draw(0..12, 0..1);
                }
            }
            if let Some(bg) = taa_bg {
                let t = self.taa.as_ref().expect("taa");
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("taa resolve"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.curr.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(PipeKey::Taa));
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let mode = if ss == 2 {
                    FinalMode::Downsample
                } else if use_fxaa {
                    FinalMode::Fxaa
                } else {
                    FinalMode::Copy
                };
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("final"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipes.get(PipeKey::Final { mode, format }));
                pass.set_bind_group(0, final_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            if let Some(lens) = self.lens.as_mut().filter(|_| lens_on) {
                let far = if splat_draws.is_empty() { None } else { self.splats.distances() };
                let depth = &targets.depth.view;
                let (device, queue) = (&self.device, &self.queue);
                lens.encode(device, queue, enc, camera, options, &proj, depth, far, &before_shader, opaque_alpha);
            }
            if fs_on {
                // User final shader: reads the finished image as display-referred values, writes the real target.
                let src_view = &self.final_tex.as_ref().expect("final tex").2;
                let fsg = self.final_shader.as_mut().expect("final shader");
                let params = FinalParams {
                    resolution: [w as i32, h as i32],
                    time: options.final_shader_time,
                    srgb_out: u32::from(target_srgb),
                    opaque: u32::from(opaque_alpha),
                    _pad: [0; 3],
                };
                self.queue.write_buffer(&fsg.params, 0, bytemuck::bytes_of(&params));
                let bg = fsg.bind_group(&self.device, src_view);
                let pipe = fsg.pipeline(&self.device, format);
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("user final shader"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: finished,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        if let Some((tex, buf, bpr)) = readback {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        if shadow_dirty {
            self.shadow_cache_key = shadow_key;
        }
        self.scratch = scratch;
        let samples_out = if use_taa {
            let t = self.taa.as_mut().expect("taa");
            std::mem::swap(&mut t.prev, &mut t.curr);
            if let Some(bgs) = &mut t.bgs {
                std::mem::swap(&mut bgs.prev_taa, &mut bgs.curr_taa);
                std::mem::swap(&mut bgs.prev_final, &mut bgs.curr_final);
            }
            if t.frame < TAA_WINDOW_SAMPLES {
                t.frame += 1;
            }
            t.frame
        } else {
            ss * ss
        };
        tm("encoded", t0);

        Ok(FrameMeta {
            backend: self.backend_name(),
            samples: samples_out,
            denoised: false,
            frame_ms: t0.elapsed().as_secs_f64() * 1000.0,
            approximations: approx,
            adapter: self.adapter_info.name.clone(),
        })
    }
}

/// Whether a frame with these options shows the scalar bar, given that scalar colouring is active. F3D draws no
/// scalar bar for direct scalars (the values are colours, not a scale).
fn scalar_bar_visible(options: &RenderOptions, scalar_on: bool) -> bool {
    options.scalar_bar && scalar_on && ColorComponent::from_option(options.scalar_component) != ColorComponent::Direct
}

/// The effective colouring range and the resolved array name of a frame with scalar colouring.
type ResolvedScalars = ((f32, f32), String);

/// Whether the frame draws volumes: `--volume` and a scene with volume cells.
fn volume_on(scene: &Scene, options: &RenderOptions) -> bool {
    options.volume && scene.has_volumes()
}

/// F3D: volume rendering forces colouring, with the first array when none is chosen.
fn volume_forced<'a>(scene: &Scene, options: &'a RenderOptions) -> std::borrow::Cow<'a, RenderOptions> {
    if volume_on(scene, options) && options.scalar_coloring.is_none() {
        std::borrow::Cow::Owned(RenderOptions { scalar_coloring: Some(String::new()), ..options.clone() })
    } else {
        std::borrow::Cow::Borrowed(options)
    }
}

/// What the volume pass of a frame needs once the grid is resident.
struct VolumeFrame {
    bounds: Aabb,
    color_range: (f32, f32),
    opacity: Vec<f32>,
}

/// Draw runs of instanced meshes. `mat_group` is the bind group index of the material; `full` also binds the
/// geometry group (3) and honours scalar-expanded vertex data.
fn draw_mesh_runs(
    pass: &mut wgpu::RenderPass<'_>,
    sg: &SceneGpu,
    runs: &[Run],
    inst: &wgpu::Buffer,
    mat_group: u32,
    full: bool,
) {
    if runs.is_empty() {
        return;
    }
    pass.set_vertex_buffer(1, inst.slice(..));
    let mut last_mat: Option<usize> = None;
    let mut last_geom: Option<usize> = None;
    for r in runs {
        let Some(Some(g)) = sg.meshes.get(r.geom) else { continue };
        let scalar = if full { g.scalar.as_ref() } else { None };
        let geom_changed = last_geom != Some(r.geom);
        if geom_changed {
            if full {
                let bg = scalar.map(|s| &s.bg).or(g.base_bg.as_ref());
                if let Some(bg) = bg {
                    pass.set_bind_group(3, bg, &[]);
                } else {
                    continue;
                }
            }
            if let Some(ex) = scalar.and_then(|s| s.expanded.as_ref()) {
                pass.set_vertex_buffer(0, ex.vbuf.slice(..));
            } else {
                pass.set_vertex_buffer(0, g.vbuf.slice(..));
                pass.set_index_buffer(g.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            }
            last_geom = Some(r.geom);
        }
        if last_mat != Some(r.mat) {
            let mat = &sg.materials[r.mat];
            pass.set_bind_group(mat_group, &mat.bg, &[]);
            last_mat = Some(r.mat);
        }
        if let Some(ex) = scalar.and_then(|s| s.expanded.as_ref()) {
            pass.draw(0..ex.count, r.first..r.first + r.count);
        } else {
            pass.draw_indexed(0..g.icount, 0, r.first..r.first + r.count);
        }
    }
}

/// Height (along `up`) of the grid plane: the model's lowest point, or the world origin with `--grid-absolute`.
fn grid_plane_height(bounds: &igv_scene::Aabb, up: DVec3, absolute: bool) -> f64 {
    if absolute {
        return 0.0;
    }
    let mut h_min = f64::INFINITY;
    for i in 0..8 {
        let c = DVec3::new(
            if i & 1 == 0 { bounds.min[0] } else { bounds.max[0] },
            if i & 2 == 0 { bounds.min[1] } else { bounds.max[1] },
            if i & 4 == 0 { bounds.min[2] } else { bounds.max[2] },
        );
        h_min = h_min.min(c.dot(up));
    }
    h_min
}

/// Major grid square size and subdivisions per square: `--grid-unit` (else a size picked from the scene diagonal, ten
/// times the old minor spacing) and `--grid-subdivisions` (default 10, at least 2).
fn grid_spacing(options: &RenderOptions, diag: f64) -> (f64, f64) {
    let major = options
        .grid_unit
        .map(f64::from)
        .filter(|u| u.is_finite() && *u > 0.0)
        .unwrap_or_else(|| 10.0 * nice_number(diag / 10.0));
    (major, f64::from(options.grid_subdivisions.clamp(2, 1000)))
}

/// 1, 2, 5 times a power of ten, nearest to `x`.
fn nice_number(x: f64) -> f64 {
    let x = x.max(1e-12);
    let p = 10f64.powf(x.log10().floor());
    let m = x / p;
    let n = if m < 1.5 {
        1.0
    } else if m < 3.5 {
        2.0
    } else if m < 7.5 {
        5.0
    } else {
        10.0
    };
    n * p
}

impl WgpuRenderer {
    /// Run the user final shader `source` over a finished display-referred RGBA8 image (for example ray-traced
    /// output, whose backend has no wgpu) and read the result back. The image is sampled as raw sRGB values and the
    /// result is written to an `Rgba8Unorm` target with the same `srgb_out` and `opaque` settings as the headless
    /// raster path, so an identity shader returns the input.
    pub fn apply_final_shader(&mut self, image: &Image, source: &str, time: f32) -> Result<Image, RenderError> {
        let (w, h) = (image.width, image.height);
        if w == 0 || h == 0 || image.rgba8.len() != w as usize * h as usize * 4 {
            return Err(RenderError::Unsupported("final shader: image is empty or has a wrong pixel count".into()));
        }
        if w > self.max_texture_dim || h > self.max_texture_dim {
            return Err(RenderError::Unsupported(format!(
                "final shader: size {w}x{h} exceeds the device texture limit"
            )));
        }
        if self.final_shader.as_ref().map(|f| f.source()) != Some(source) {
            self.final_shader = Some(FinalShaderGpu::new(&self.device, source).map_err(RenderError::Unsupported)?);
        }
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let src_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("final shader input"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &image.rgba8,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
            size,
        );
        let src_view = src_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("final shader output"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bpr = align_up(u64::from(w) * 4, 256) as u32;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("final shader readback"),
            size: u64::from(bpr) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let fsg = self.final_shader.as_mut().expect("final shader");
        // Rgba8Unorm target: no sRGB encode on write; opaque off, as in the headless raster path.
        let params = FinalParams { resolution: [w as i32, h as i32], time, srgb_out: 0, opaque: 0, _pad: [0; 3] };
        self.queue.write_buffer(&fsg.params, 0, bytemuck::bytes_of(&params));
        let bg = fsg.bind_group(&self.device, &src_view);
        let pipe = fsg.pipeline(&self.device, format);
        let mut enc =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("final shader") });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("user final shader"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
            },
            size,
        );
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        if let Some(e) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(RenderError::Gpu(format!("wgpu validation error: {e}")));
        }
        rx.recv()
            .map_err(|e| RenderError::Gpu(format!("readback channel closed: {e}")))?
            .map_err(|e| RenderError::Gpu(format!("readback map failed: {e}")))?;
        let mut out = Image::new(w, h);
        {
            let data = buf.slice(..).get_mapped_range();
            let row = w as usize * 4;
            for y in 0..h as usize {
                out.rgba8[y * row..(y + 1) * row].copy_from_slice(&data[y * bpr as usize..y * bpr as usize + row]);
            }
        }
        buf.unmap();
        Ok(out)
    }
}

impl RenderBackend for WgpuRenderer {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn apply_final_shader(&mut self, image: &Image, source: &str, time: f32) -> Option<Result<Image, RenderError>> {
        Some(WgpuRenderer::apply_final_shader(self, image, source, time))
    }

    fn save_caches(&mut self) {
        self.flush_pipeline_cache();
    }

    fn render(&mut self, scene: &Scene, camera: &Camera, options: &RenderOptions) -> Result<RenderOutput, RenderError> {
        let mut out = self.render_once(scene, camera, options)?;
        if let Some((refl, cover, strength)) = self.reflection_images(scene, camera, options)? {
            for ((px, r), c) in out
                .image
                .rgba8
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(refl.rgba8.as_chunks::<4>().0)
                .zip(cover.rgba8.as_chunks::<4>().0)
            {
                let w = strength * (1.0 - f32::from(c[3]) / 255.0);
                let ra = f32::from(r[3]) / 255.0;
                let aa = f32::from(px[3]) / 255.0;
                if w <= 0.0 || ra <= 0.0 {
                    continue;
                }
                // Premultiplied: the reflection goes under the frame, scaled by strength and by "no model here".
                let keep = 1.0 - w * ra;
                let oa = aa * keep + w * ra;
                for k in 0..3 {
                    let ap = f32::from(px[k]) / 255.0 * aa;
                    let rp = f32::from(r[k]) / 255.0 * ra;
                    let op = ap * keep + rp * w;
                    px[k] = if oa > 0.0 { (op / oa * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 };
                }
                px[3] = (oa * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            out.meta.approximations.push(
                "grid reflection: model re-rendered mirrored about the grid plane and blended under the frame (mirrored surfaces are drawn double sided)".into(),
            );
        }
        // Offscreen frames carry the scalar bar text too (the window draws it with egui instead): burnt into the
        // read-back image with the built-in bitmap font, after any final shader.
        if let Some(bar) = self.scalar_bar_layout(scene, options, out.image.width, out.image.height) {
            bar.stamp(&mut out.image, options.font_color);
        }
        // And the `--axes-grid` tick values and axis names, from the same anchors as the window's.
        if options.axes_grid {
            let labels = axes_grid::axes_grid_screen_labels(
                &self.scene_bounds(scene),
                camera,
                out.image.width,
                out.image.height,
            );
            axes_grid::stamp_labels(&mut out.image, &labels, options);
        }
        if !scene.banners.is_empty() || !scene.annotations.is_empty() {
            igv_scene::text::stamp_scene_overlays(&mut out.image, scene, camera, options);
        }
        Ok(out)
    }
}

impl WgpuRenderer {
    fn render_once(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        options: &RenderOptions,
    ) -> Result<RenderOutput, RenderError> {
        let t0 = Instant::now();
        let (w, h) = (options.width, options.height);
        if w == 0 || h == 0 {
            return Err(RenderError::Unsupported("render size must be non-zero".into()));
        }
        if self.offscreen.as_ref().is_none_or(|(_, ow, oh)| *ow != w || *oh != h) {
            let t = make_tex(
                &self.device,
                "offscreen",
                w,
                h,
                wgpu::TextureFormat::Rgba8Unorm,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            self.offscreen = Some((t, w, h));
        }
        let bpr = align_up(u64::from(w) * 4, 256) as u32;
        Self::grow(
            &self.device,
            &mut self.readback,
            u64::from(bpr) * u64::from(h),
            wgpu::BufferUsages::MAP_READ,
            "readback",
        );
        let (tex, view) = {
            let (t, _, _) = self.offscreen.as_ref().expect("offscreen");
            (t.tex.clone(), t.view.clone())
        };
        let buf = self.readback.as_ref().expect("readback").buf.clone();
        let mut meta = if options.anti_aliasing == AntiAliasing::Taa && self.mirror.is_none() {
            if let Some(t) = &mut self.taa {
                t.frame = 0;
            }
            let mut last = None;
            for i in 0..TAA_OFFSCREEN_SAMPLES {
                let rb = if i + 1 == TAA_OFFSCREEN_SAMPLES { Some((&tex, &buf, bpr)) } else { None };
                last = Some(self.render_checked(
                    scene,
                    camera,
                    options,
                    &view,
                    wgpu::TextureFormat::Rgba8Unorm,
                    w,
                    h,
                    false,
                    rb,
                    true,
                )?);
            }
            last.expect("taa samples > 0")
        } else {
            self.render_checked(
                scene,
                camera,
                options,
                &view,
                wgpu::TextureFormat::Rgba8Unorm,
                w,
                h,
                false,
                Some((&tex, &buf, bpr)),
                true,
            )?
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let size = u64::from(bpr) * u64::from(h);
        buf.slice(..size).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        tm("frame complete", t0);
        if let Some(t) = &mut self.splats.timer {
            t.report(&self.device);
        }
        rx.recv()
            .map_err(|e| RenderError::Gpu(format!("readback channel closed: {e}")))?
            .map_err(|e| RenderError::Gpu(format!("readback map failed: {e}")))?;
        let mut image = Image::new(w, h);
        {
            let data = buf.slice(..size).get_mapped_range();
            for y in 0..h as usize {
                let src = &data[y * bpr as usize..y * bpr as usize + w as usize * 4];
                image.rgba8[y * w as usize * 4..(y + 1) * w as usize * 4].copy_from_slice(src);
            }
        }
        buf.unmap();
        tm("readback copied", t0);
        meta.frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderOutput { image, meta })
    }
}
