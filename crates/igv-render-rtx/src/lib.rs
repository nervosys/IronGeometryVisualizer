//! NVIDIA RTX hardware path-tracing backend for IronGeometryVisualizer.
//!
//! Built on `ash` (dynamic Vulkan loading), `VK_KHR_acceleration_structure` and `VK_KHR_ray_tracing_pipeline`.
//! See `README` notes in the crate docs of [`RtxRenderer`] for the rendering model and its approximations.
//!
//! Design summary:
//! - One compacted BLAS per mesh (triangles) and per point set (AABB primitives intersected as spheres); the TLAS is
//!   rebuilt every frame because instance transforms are made camera-relative in `f64` before being cast to `f32`.
//! - Geometry/texture/BLAS caches are keyed on `Scene::revision` (plus a cheap content checksum and counts).
//! - A unidirectional path tracer with next-event estimation and multiple importance sampling runs in the ray
//!   generation shader; one dispatch adds one sample per pixel to an RGBA32F accumulation image.
//! - An optional spatial edge-avoiding a-trous denoiser and a tone-mapping pass run as compute shaders.

mod accel;
pub mod denoise;
mod env;
mod gpuscene;
mod lut;
mod pipelines;
mod splats;
mod vkctx;

pub use denoise::ExternalDenoiser;
pub use vkctx::{clear_validation_errors, validation_errors};

use accel::Tlas;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use env::EnvMap;
use glam::{DMat4, DVec3};
use gpu_allocator::MemoryLocation;
use gpuscene::{GeomKey, GpuGeometry, MF_HAS_COLORS};
use igv_scene::{
    AlphaMode, Camera, FrameMeta, Geometry, Image as SceneImage, LightKind, PbrMaterial, Projection, RenderBackend,
    RenderError, RenderOptions, RenderOutput, Scene, ToneMapping,
};
use pipelines::Pipelines;
use std::sync::Arc;
use std::time::Instant;
use vkctx::{Buffer, DevShared, DynBuffer, Image, transition, vk_err};

/// Maximum number of emissive triangles that are importance sampled.
const MAX_EMISSIVE_TRIS: usize = 1 << 18;
/// Punctual lights supported by the shader.
const MAX_PUNCTUAL: usize = 8;
/// Indirect radiance clamp (luminance) per sample.
const INDIRECT_CLAMP: f32 = 100.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuInstInfo {
    vertex_base: u32,
    index_base: u32,
    material: u32,
    flags: u32,
    light_base: u32,
    point_base: u32,
    /// Points drawn, counted from `point_base`.
    shown: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMaterial {
    base: [f32; 4],
    emissive: [f32; 4],
    mr_ior_tr: [f32; 4],
    cc_alpha_ns: [f32; 4],
    tex: [i32; 4],
    misc: [u32; 4],
    /// Beer-Lambert volume absorption coefficient `sigma_a` (`-ln(attenuation_color) / attenuation_distance`) + thickness.
    vol_atten: [f32; 4],
    /// `KHR_texture_transform` rows per slot (base, mr, normal, occlusion, emissive): `[a, b, tx, 0]`, `[c, d, ty, 0]`.
    uv_xf: [[f32; 4]; 10],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuEmTri {
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    em: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    cam_fwd: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    background: [f32; 4],
    cfg: [u32; 4],
    cfg2: [u32; 4],
    sel: [f32; 4],
    env_dims: [f32; 4],
    rot_x: [f32; 4],
    rot_y: [f32; 4],
    rot_z: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    sky_ground: [f32; 4],
    sky_up: [f32; 4],
    key_dir: [f32; 4],
    key_color: [f32; 4],
    lights: [[f32; 4]; MAX_PUNCTUAL * 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComputePush {
    a: [u32; 4],
    b: [f32; 4],
}

/// Timing breakdown of the last frame.
#[derive(Debug, Clone, Default)]
pub struct RenderStats {
    /// Time spent uploading geometry and building BLAS (0 when the cache was valid).
    pub geometry_build_ms: f64,
    /// Time from the first to the last ray tracing dispatch, including TLAS build.
    pub trace_ms: f64,
    /// Denoise, tone map and readback.
    pub post_ms: f64,
    pub total_ms: f64,
    pub samples: u32,
    pub dispatches: u32,
    pub triangles: u64,
    pub instances: u32,
    pub rebuilt_geometry: bool,
    /// True when mesh BLASes were refit in place (`UPDATE` mode) instead of rebuilt from scratch.
    pub refit_blas: bool,
    /// Splats drawn by the compositing pass (after culling).
    pub splats: u64,
}

struct Targets {
    width: u32,
    height: u32,
    accum: Image,
    albedo: Image,
    normal: Image,
    denoise: Option<(Image, Image)>,
    out: Buffer,
    readback: Buffer,
}

/// Cached accumulation state of `Targets::{accum, albedo, normal}` so progressive sample increases
/// (`2 -> 4 -> 8 -> ...`) trace only the delta samples and post-process toggles (denoise, tone mapping,
/// exposure) trace zero rays.
#[derive(Clone, Copy)]
struct AccumState {
    key: u64,
    spp: u32,
    seed: u64,
}

fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct AccumKeyInput<'a> {
    gkey: &'a GeomKey,
    env_key: Option<&'a (String, u64, u64)>,
    params_no_seed: &'a GpuParams,
    deterministic: bool,
    det_seed: u64,
    gmats: &'a [GpuMaterial],
    infos: &'a [GpuInstInfo],
    tl_insts: &'a [vk::AccelerationStructureInstanceKHR],
    em: &'a [GpuEmTri],
}

fn compute_accum_key(input: &AccumKeyInput<'_>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix_u64 = |h: u64, v: u64| fnv1a_update(h, &v.to_le_bytes());
    let gkey = input.gkey;
    h = mix_u64(h, gkey.revision);
    h = mix_u64(h, gkey.meshes as u64);
    h = mix_u64(h, gkey.points as u64);
    h = mix_u64(h, gkey.splats as u64);
    h = mix_u64(h, gkey.textures as u64);
    h = mix_u64(h, gkey.vertices as u64);
    h = mix_u64(h, gkey.indices as u64);
    h = mix_u64(h, gkey.point_count as u64);
    h = mix_u64(h, gkey.splat_count as u64);
    h = mix_u64(h, gkey.checksum);
    h = mix_u64(h, u64::from(gkey.point_size_bits));
    match input.env_key {
        Some((path, len, mtime)) => {
            h = mix_u64(h, 1);
            h = fnv1a_update(h, path.as_bytes());
            h = mix_u64(h, *len);
            h = mix_u64(h, *mtime);
        }
        None => h = mix_u64(h, 0),
    }
    h = fnv1a_update(h, bytemuck::bytes_of(input.params_no_seed));
    h = mix_u64(h, u64::from(input.deterministic));
    h = mix_u64(h, input.det_seed);
    h = mix_u64(h, input.gmats.len() as u64);
    h = fnv1a_update(h, bytemuck::cast_slice(input.gmats));
    h = mix_u64(h, input.infos.len() as u64);
    h = fnv1a_update(h, bytemuck::cast_slice(input.infos));
    h = mix_u64(h, input.tl_insts.len() as u64);
    if !input.tl_insts.is_empty() {
        // SAFETY: `vk::AccelerationStructureInstanceKHR` is a packed 64-byte C struct (48B matrix + 4B + 4B + 8B handle)
        // with no padding bytes; `accel::Tlas::record_build` uploads the same byte slice directly to the GPU.
        let bytes = unsafe {
            std::slice::from_raw_parts(input.tl_insts.as_ptr() as *const u8, std::mem::size_of_val(input.tl_insts))
        };
        h = fnv1a_update(h, bytes);
    }
    h = mix_u64(h, input.em.len() as u64);
    h = fnv1a_update(h, bytemuck::cast_slice(input.em));
    h
}

/// The RTX path-tracing renderer.
///
/// Approximations (all reported in `FrameMeta::approximations` when they apply): energy-conserving single-lobe rough
/// dielectric transmission with single-medium Beer-Lambert absorption, single-sided materials rendered double-sided,
/// texture level 0 only, indirect radiance clamp,
/// table-based multiple-scattering compensation, point sets as sphere primitives, gaussian splats composited after the
/// trace instead of path traced (`splats.rs`), and the spatial denoiser.
pub struct RtxRenderer {
    dev: Arc<DevShared>,
    pipes: Pipelines,
    geom: Option<GpuGeometry>,
    tlas: Option<Tlas>,
    env: Option<EnvMap>,
    dummy_env: EnvMap,
    dfg_lut: Image,
    targets: Option<Targets>,
    accum: Option<AccumState>,
    last_ms_per_spp: Option<f64>,
    insts_buf: DynBuffer,
    mats_buf: DynBuffer,
    em_buf: DynBuffer,
    ubo_buf: DynBuffer,
    external: Option<Box<dyn ExternalDenoiser>>,
    stats: RenderStats,
    name: String,
}

impl Drop for RtxRenderer {
    fn drop(&mut self) {
        let _g = self.dev.exclusive.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = self.dev.device.device_wait_idle();
        }
    }
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

impl RtxRenderer {
    /// Create the renderer. Errors with `RenderError::Unavailable("<precise reason>")` when Vulkan, the required
    /// extensions or a ray-tracing capable GPU are missing. Never panics.
    pub fn new() -> Result<Self, RenderError> {
        match std::panic::catch_unwind(Self::new_inner) {
            Ok(r) => r,
            Err(p) => Err(RenderError::Unavailable(format!("panic while initialising Vulkan: {}", panic_text(p)))),
        }
    }

    fn new_inner() -> Result<Self, RenderError> {
        let dev = DevShared::shared()?;
        let lock_dev = dev.clone();
        let _g = lock_dev.exclusive.lock().unwrap_or_else(|e| e.into_inner());
        let pipes = Pipelines::new(&dev)?;
        let dummy_env = EnvMap::dummy(&dev)?;
        let dfg_lut =
            env::upload_rgba32f(&dev, lut::LUT_SIZE, lut::LUT_SIZE, bytemuck::cast_slice(&lut::build_dfg_lut()))?;
        Ok(Self {
            pipes,
            geom: None,
            tlas: None,
            env: None,
            dummy_env,
            dfg_lut,
            targets: None,
            accum: None,
            last_ms_per_spp: None,
            insts_buf: DynBuffer::new(vk::BufferUsageFlags::STORAGE_BUFFER, "instance info"),
            mats_buf: DynBuffer::new(vk::BufferUsageFlags::STORAGE_BUFFER, "materials"),
            em_buf: DynBuffer::new(vk::BufferUsageFlags::STORAGE_BUFFER, "emissive triangles"),
            ubo_buf: DynBuffer::new(vk::BufferUsageFlags::UNIFORM_BUFFER, "params"),
            external: None,
            stats: RenderStats::default(),
            name: "rtx".into(),
            dev,
        })
    }

    /// Name of the GPU in use.
    pub fn device_name(&self) -> &str {
        &self.dev.info.name
    }

    /// True when the Vulkan validation layer is active for this renderer.
    pub fn validation_enabled(&self) -> bool {
        self.dev.info.validation
    }

    /// Timing breakdown of the most recent `render` call.
    pub fn last_stats(&self) -> &RenderStats {
        &self.stats
    }

    /// Register a plug-in denoiser (for example Intel OIDN) that replaces the built-in a-trous filter.
    pub fn set_external_denoiser(&mut self, d: Option<Box<dyn ExternalDenoiser>>) {
        self.external = d;
        self.accum = None;
    }

    fn ensure_targets(&mut self, w: u32, h: u32, denoise_images: bool) -> Result<(), RenderError> {
        let rebuild = self.targets.as_ref().map(|t| t.width != w || t.height != h).unwrap_or(true);
        if rebuild {
            self.targets = None;
            self.accum = None;
            self.last_ms_per_spp = None;
            let usage =
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
            let f = vk::Format::R32G32B32A32_SFLOAT;
            let accum = Image::new(&self.dev, w, h, f, usage, "accumulation")?;
            let albedo = Image::new(&self.dev, w, h, f, usage, "albedo aov")?;
            let normal = Image::new(&self.dev, w, h, f, usage, "normal aov")?;
            // RGBA8 pixels followed by one f32 first-hit depth per pixel.
            let bytes = u64::from(w) * u64::from(h) * 8;
            let out = Buffer::new(
                &self.dev,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::GpuOnly,
                "output pixels",
                16,
            )?;
            let readback = Buffer::new(
                &self.dev,
                bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                MemoryLocation::GpuToCpu,
                "readback",
                16,
            )?;
            self.dev.one_shot(|cb| {
                for i in [&accum, &albedo, &normal] {
                    transition(&self.dev, cb, i.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                }
                Ok(())
            })?;
            self.targets = Some(Targets { width: w, height: h, accum, albedo, normal, denoise: None, out, readback });
        }
        if denoise_images {
            let t = self.targets.as_mut().unwrap();
            if t.denoise.is_none() {
                let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
                let a = Image::new(&self.dev, w, h, vk::Format::R32G32B32A32_SFLOAT, usage, "denoise ping")?;
                let b = Image::new(&self.dev, w, h, vk::Format::R32G32B32A32_SFLOAT, usage, "denoise pong")?;
                self.dev.one_shot(|cb| {
                    transition(&self.dev, cb, a.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                    transition(&self.dev, cb, b.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
                    Ok(())
                })?;
                t.denoise = Some((a, b));
            }
        }
        Ok(())
    }
}

fn gpu_material(m: &PbrMaterial, opts: &RenderOptions, ntex: usize) -> GpuMaterial {
    let tex = |t: Option<usize>| t.filter(|i| *i < ntex).map(|i| i as i32 + 1).unwrap_or(-1);
    let mut base = m.base_color;
    let mut t_base = tex(m.base_color_texture);
    let mut t_mr = tex(m.metallic_roughness_texture);
    let mut metallic = m.metallic;
    let mut roughness = m.roughness;
    let mut mode = match m.alpha_mode {
        AlphaMode::Opaque => 0u32,
        AlphaMode::Mask => 1,
        AlphaMode::Blend => 2,
    };
    if let Some(c) = opts.override_color {
        base[0] = c[0];
        base[1] = c[1];
        base[2] = c[2];
        t_base = -1;
    }
    if let Some(v) = opts.override_metallic {
        metallic = v;
        t_mr = -1;
    }
    if let Some(v) = opts.override_roughness {
        roughness = v;
        t_mr = -1;
    }
    if let Some(o) = opts.opacity
        && o < 1.0
    {
        base[3] *= o.clamp(0.0, 1.0);
        mode = 2;
    }
    let ior = if m.ior.is_finite() { m.ior.clamp(1.0, 3.0) } else { 1.5 };
    GpuMaterial {
        base,
        emissive: [m.emissive[0].max(0.0), m.emissive[1].max(0.0), m.emissive[2].max(0.0), 0.0],
        mr_ior_tr: [metallic.clamp(0.0, 1.0), roughness.clamp(0.0, 1.0), ior, m.transmission.clamp(0.0, 1.0)],
        cc_alpha_ns: [
            m.clearcoat.clamp(0.0, 1.0),
            m.clearcoat_roughness.clamp(0.0, 1.0),
            m.alpha_cutoff,
            m.normal_scale,
        ],
        tex: [t_base, t_mr, tex(m.normal_texture), tex(m.emissive_texture)],
        misc: [mode, u32::from(opts.unlit.unwrap_or(m.unlit)), 0, 0],
        vol_atten: {
            let d = m.attenuation_distance;
            let sa = if d.is_finite() && d > 0.0 {
                m.attenuation_color.map(|c| -(c.clamp(1e-6, 1.0)).ln() / d)
            } else {
                [0.0; 3]
            };
            [sa[0], sa[1], sa[2], if m.thickness.is_finite() { m.thickness.max(0.0) } else { 0.0 }]
        },
        uv_xf: {
            let mut out = [[0.0; 4]; 10];
            for (i, mat) in m.uv_transforms.matrices().iter().enumerate() {
                let mat = match opts.textures_transform {
                    Some(g) => igv_scene::mul_affine2(*mat, g),
                    None => *mat,
                };
                out[2 * i] = [mat[0][0], mat[0][1], mat[0][2], 0.0];
                out[2 * i + 1] = [mat[1][0], mat[1][1], mat[1][2], 0.0];
            }
            out
        },
    }
}

fn v4(v: [f32; 3], w: f32) -> [f32; 4] {
    [v[0], v[1], v[2], w]
}

fn to_f32(v: DVec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

fn lum3(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Orthonormal rows (R, U, F) mapping a world direction into the environment frame where +Y is up,
/// optionally rotated horizontally by `rot_deg` degrees about `up`.
fn env_rotation(up: [f64; 3], rot_deg: f32) -> [[f32; 3]; 3] {
    let u = DVec3::from(up).try_normalize().unwrap_or(DVec3::Y);
    let h = if u.x.abs() < 0.9 { DVec3::X } else { DVec3::Z };
    let r0 = (h - u * h.dot(u)).normalize();
    let f0 = r0.cross(u);
    let (s, c) =
        if rot_deg.is_finite() && rot_deg != 0.0 { f64::from(rot_deg).to_radians().sin_cos() } else { (0.0, 1.0) };
    let r = r0 * c + f0 * s;
    let f = -r0 * s + f0 * c;
    [to_f32(r), to_f32(u), to_f32(f)]
}

impl RenderBackend for RtxRenderer {
    fn name(&self) -> &str {
        &self.name
    }

    fn render(&mut self, scene: &Scene, camera: &Camera, options: &RenderOptions) -> Result<RenderOutput, RenderError> {
        let dev = self.dev.clone();
        let _g = dev.exclusive.lock().unwrap_or_else(|e| e.into_inner());
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.render_inner(scene, camera, options))) {
            Ok(r) => r,
            Err(p) => Err(RenderError::Gpu(format!("internal panic in RTX renderer: {}", panic_text(p)))),
        }
    }
}

impl RtxRenderer {
    fn render_inner(
        &mut self,
        scene: &Scene,
        camera: &Camera,
        opts: &RenderOptions,
    ) -> Result<RenderOutput, RenderError> {
        let t_total = Instant::now();
        let (w, h) = (opts.width, opts.height);
        let lim = self.dev.info.max_image_dim;
        if w == 0 || h == 0 || w > lim || h > lim || u64::from(w) * u64::from(h) > (1 << 27) {
            return Err(RenderError::Unsupported(format!("image size {w}x{h} is outside 1..={lim} per side")));
        }
        let spp = opts.raytracing_samples.max(1);
        let mut approx: Vec<String> = vec![
            "indirect radiance clamped to a luminance of 100 per sample (firefly suppression)".into(),
            "GGX multiple scattering approximated: the single-scatter lobe is rescaled using a directional-albedo table".into(),
        ];
        let mut stats = RenderStats { samples: spp, ..Default::default() };

        // ---- camera ----
        let eye = camera.eye();
        let fwd = (camera.target() - eye).try_normalize();
        let right = fwd.and_then(|f| f.cross(camera.up()).try_normalize());
        let (fwd, right) = match (fwd, right) {
            (Some(f), Some(r)) if eye.is_finite() => (f, r),
            _ => {
                return Err(RenderError::Unsupported(
                    "degenerate camera (eye == target, or up parallel to the view direction)".into(),
                ));
            }
        };
        let up = right.cross(fwd);
        let (tan_or_h, ortho) = match camera.projection {
            Projection::Perspective { fov_y_deg } => ((fov_y_deg.to_radians() * 0.5).tan(), 0.0f32),
            Projection::Orthographic { height } => (height * 0.5, 1.0f32),
        };
        if !tan_or_h.is_finite() || tan_or_h <= 0.0 {
            return Err(RenderError::Unsupported(
                "camera projection has a non-positive field of view or height".into(),
            ));
        }

        // ---- geometry cache (full build or fast in-place BLAS refit when only mesh vertices deformed) ----
        let key = GeomKey::of(scene, opts.point_size);
        if self.geom.as_ref().map(|g| g.key != key).unwrap_or(true) {
            let t = Instant::now();
            let same_topo = self.geom.as_ref().is_some_and(|g| g.matches_mesh_topology(scene, opts.point_size));
            if same_topo && self.geom.as_ref().is_some_and(|g| g.updatable) {
                self.accum = None;
                self.geom.as_mut().unwrap().refit_meshes(&self.dev, scene, key)?;
                stats.geometry_build_ms = t.elapsed().as_secs_f64() * 1e3;
                stats.refit_blas = true;
            } else {
                self.geom = None;
                self.tlas = None;
                self.accum = None;
                self.last_ms_per_spp = None;
                let allow_update =
                    same_topo || (scene.has_animations() && (scene.has_skinning() || scene.has_morphs()));
                self.geom = Some(GpuGeometry::build_with_update(&self.dev, scene, opts.point_size, allow_update)?);
                stats.geometry_build_ms = t.elapsed().as_secs_f64() * 1e3;
                stats.rebuilt_geometry = true;
            }
        }
        let geom = self.geom.as_ref().unwrap();
        approx.extend(geom.notes.iter().cloned());
        if opts.armature && scene.has_skinning() {
            approx.push("armature overlay is not drawn by the ray-tracing backend".into());
        }
        let ntex = scene.textures.len();

        // ---- materials ----
        let mut gmats: Vec<GpuMaterial> = Vec::with_capacity(scene.materials.len() + 1);
        gmats.push(gpu_material(&PbrMaterial::unassigned(), opts, ntex));
        for m in &scene.materials {
            gmats.push(gpu_material(m, opts, ntex));
        }
        let mat_of = |inst_mat: Option<usize>| -> usize {
            inst_mat.filter(|i| *i < scene.materials.len()).map(|i| i + 1).unwrap_or(0)
        };
        let src_mat = |gi: usize| -> PbrMaterial {
            if gi == 0 { PbrMaterial::unassigned() } else { scene.materials[gi - 1].clone() }
        };

        // ---- instances, TLAS input, emissive triangles ----
        let mut infos: Vec<GpuInstInfo> = Vec::new();
        let mut tl_insts: Vec<vk::AccelerationStructureInstanceKHR> = Vec::new();
        let mut em: Vec<GpuEmTri> = Vec::new();
        let mut em_w: Vec<f64> = Vec::new();
        let mut skipped_nonfinite = 0usize;
        let mut unsampled_emissive = false;
        let mut any_emissive = false;
        let mut used_single_sided = false;
        let mut used_transmission = false;
        let mut used_blend = false;
        let mut used_unlit = false;
        let mut used_textures = false;
        let mut used_occlusion = false;
        let mut used_points = false;
        let mut has_splats = false;
        let mut triangles = 0u64;
        let eye_v = eye;
        for inst in scene.instances.iter().filter(|i| i.visible) {
            if infos.len() >= (1 << 24) - 1 {
                approx.push("more than 16M visible instances: the rest were skipped".into());
                break;
            }
            let (blas_addr, vertex_base, index_base, flags, point_base, origin, sbt_off, tris, is_mesh, mask, is_splat) =
                match inst.geometry {
                    Geometry::Mesh(mi) => {
                        let (Some(g), Some(m)) = (geom.meshes.get(mi), scene.meshes.get(mi)) else { continue };
                        let Some(b) = &g.blas else { continue };
                        (
                            b.addr,
                            g.vertex_base,
                            g.index_base,
                            g.flags,
                            0u32,
                            m.origin,
                            0u32,
                            g.tris,
                            true,
                            0xFFu8,
                            false,
                        )
                    }
                    // Splats are composited analytically for primary rays (mask 0x01 skips them) and ray-traced via
                    // ellipsoid BLAS (mask 0x02) for secondary rays (reflections, refractions, GI) and shadow rays.
                    Geometry::Splats(si) => {
                        let (Some(g), Some(sp)) = (geom.splats.get(si), scene.splats.get(si)) else { continue };
                        has_splats |= !sp.is_empty();
                        let Some(b) = &g.blas else { continue };
                        (b.addr, 0, 0, 0, g.base, sp.origin, 2u32, 0, false, 0x02u8, true)
                    }
                    Geometry::Field(_) => {
                        approx.push("radiance fields are not ray traced: use the wgpu backend".into());
                        continue;
                    }
                    Geometry::Points(pi) => {
                        let (Some(g), Some(p)) = (geom.points.get(pi), scene.points.get(pi)) else { continue };
                        let Some(b) = &g.blas else { continue };
                        used_points = true;
                        (
                            b.addr,
                            0,
                            0,
                            if g.has_colors { MF_HAS_COLORS } else { 0 },
                            g.aabb_base,
                            p.origin,
                            1u32,
                            0,
                            false,
                            0xFFu8,
                            false,
                        )
                    }
                };
            let m = inst.matrix() * DMat4::from_translation(DVec3::from(origin));
            let mut cols = m.to_cols_array();
            if cols.iter().any(|c| !c.is_finite()) {
                skipped_nonfinite += 1;
                continue;
            }
            cols[12] -= eye_v.x;
            cols[13] -= eye_v.y;
            cols[14] -= eye_v.z;
            let mut tm = [0.0f32; 12];
            for r in 0..3 {
                for c in 0..4 {
                    tm[r * 4 + c] = cols[c * 4 + r] as f32;
                }
            }
            let shown = match inst.geometry {
                Geometry::Points(pi) => scene.shown_points(pi, opts.point_history),
                _ => 0..0,
            };
            let shown = [shown.start as u32, shown.end as u32];
            let gm = mat_of(inst.material);
            let sm = src_mat(gm);
            let mut iflags = flags;
            if opts.override_color.is_some() {
                iflags &= !MF_HAS_COLORS;
            }
            if !is_splat {
                used_single_sided |= !sm.double_sided;
                used_transmission |= sm.transmission > 0.0 && sm.metallic < 1.0;
                used_blend |= gmats[gm].misc[0] == 2;
                used_unlit |= opts.unlit.unwrap_or(sm.unlit);
                used_textures |=
                    [sm.base_color_texture, sm.metallic_roughness_texture, sm.normal_texture, sm.emissive_texture]
                        .iter()
                        .any(|t| t.is_some());
                used_occlusion |= sm.occlusion_texture.is_some();
            }

            let mut light_base = u32::MAX;
            let emv = gmats[gm].emissive;
            let emissive = emv[0].max(emv[1]).max(emv[2]) > 0.0;
            if emissive {
                any_emissive = true;
                if is_mesh && gmats[gm].tex[3] < 0 {
                    if let Geometry::Mesh(mi) = inst.geometry {
                        let mesh = &scene.meshes[mi];
                        if em.len() + tris as usize <= MAX_EMISSIVE_TRIS {
                            light_base = em.len() as u32;
                            let nv = mesh.positions.len() as u32;
                            let l = lum3([emv[0], emv[1], emv[2]]) as f64;
                            let xf = |i: u32| -> DVec3 {
                                let p = mesh.positions[if i < nv { i as usize } else { 0 }];
                                m.transform_point3(DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                                    - eye_v
                            };
                            for t in mesh.indices.as_chunks::<3>().0.iter().take(tris as usize) {
                                let (a, b, c) = (xf(t[0]), xf(t[1]), xf(t[2]));
                                let area = 0.5 * (b - a).cross(c - a).length();
                                let (a32, b32, c32) = (to_f32(a), to_f32(b), to_f32(c));
                                em.push(GpuEmTri {
                                    p0: v4(a32, 0.0),
                                    p1: v4(b32, 0.0),
                                    p2: v4(c32, area as f32),
                                    em: v4([emv[0], emv[1], emv[2]], 0.0),
                                });
                                em_w.push(if area.is_finite() { area * l } else { 0.0 });
                            }
                        } else {
                            unsampled_emissive = true;
                        }
                    }
                } else {
                    unsampled_emissive = true;
                }
            }
            let custom = infos.len() as u32;
            infos.push(GpuInstInfo {
                vertex_base,
                index_base,
                material: gm as u32,
                flags: iflags,
                light_base,
                point_base,
                shown,
            });
            let opaque_mat = !is_splat && gmats[gm].misc[0] == 0;
            let iflag_bits = if opaque_mat { vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE.as_raw() as u8 } else { 0 };
            tl_insts.push(vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: tm },
                instance_custom_index_and_mask: vk::Packed24_8::new(custom, mask),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(sbt_off, iflag_bits),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas_addr },
            });
            triangles += u64::from(tris);
        }
        stats.instances = tl_insts.len() as u32;
        stats.triangles = triangles;
        if skipped_nonfinite > 0 {
            approx.push(format!("{skipped_nonfinite} instances with non-finite transforms were skipped"));
        }
        // Normalise the emissive CDF.
        let total_w: f64 = em_w.iter().sum();
        if total_w > 0.0 && total_w.is_finite() {
            let mut acc = 0.0f64;
            for (t, wgt) in em.iter_mut().zip(&em_w) {
                acc += wgt;
                t.p0[3] = (wgt / total_w) as f32;
                t.p1[3] = (acc / total_w) as f32;
            }
            for t in em.iter_mut().rev() {
                if t.p0[3] > 0.0 {
                    t.p1[3] = 1.0;
                    break;
                }
            }
            for t in em.iter_mut().rev() {
                if t.p0[3] > 0.0 {
                    break;
                }
                t.p1[3] = 1.0;
            }
        } else {
            em.clear();
        }
        if unsampled_emissive {
            approx.push(format!(
                "emissive geometry that is textured, not a triangle mesh, or beyond {MAX_EMISSIVE_TRIS} triangles is not light-sampled (only hit by BSDF rays)"
            ));
        }
        if used_single_sided {
            approx.push("single-sided materials are rendered double-sided (no back-face culling)".into());
        }
        if used_transmission {
            approx.push("transmission uses GGX VNDF microfacet refraction/reflection with single-medium Beer-Lambert volume absorption (no nested medium stack)".into());
        }
        if used_unlit {
            approx.push("unlit (KHR_materials_unlit) surfaces act as emitters of their plain colour that absorb incoming light; exposure and tone mapping still apply".into());
        }
        if used_blend {
            approx.push("alpha blending is stochastic transparency".into());
        }
        if used_textures {
            approx.push("textures are sampled at mip level 0 with bilinear filtering (no mipmaps)".into());
        }
        if used_occlusion {
            approx.push("occlusion textures are ignored (global illumination is computed)".into());
        }
        if used_points {
            approx.push(
                "point sets are rendered as spheres whose radius is derived from the point count and point_size".into(),
            );
        }
        if used_points && opts.point_sprites != igv_scene::PointSprites::None {
            approx.push(format!(
                "point sprite type '{}' is not supported by the RTX backend: points stay spheres (point_sprites_size ignored)",
                opts.point_sprites.name()
            ));
        }
        if opts.scalar_coloring.is_some() {
            approx.push("scalar colouring is not supported by the RTX backend and was ignored".into());
        }
        for (on, what) in [
            (opts.grid, "grid"),
            (opts.axes, "axes"),
            (opts.edges, "edges"),
            (opts.points_mode || opts.point_sprites != igv_scene::PointSprites::None, "points_mode"),
            (opts.scalar_bar, "scalar_bar"),
        ] {
            if on {
                approx.push(format!("{what} overlay is not supported by the RTX backend and was ignored"));
            }
        }
        if opts.ambient_occlusion || opts.shadows {
            approx.push("ambient_occlusion/shadows flags have no effect: the path tracer always computes them".into());
        }
        if opts.volume && scene.has_volumes() {
            // F3D gives ray tracing precedence over volume rendering: the volume is not drawn.
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                log::warn!("volume rendering is not implemented by the RTX backend; volumes are not drawn")
            });
            approx.push("volume rendering is not supported by the RTX backend (ray tracing takes precedence, as in F3D); volumes were not drawn".into());
        }

        // ---- environment ----
        let want_hdri = opts.hdri_file.as_deref().filter(|s| !s.is_empty());
        if let Some(path) = want_hdri {
            if !self.env.as_ref().map(|e| e.is_current(path)).unwrap_or(false) {
                self.env = None;
                self.accum = None;
                self.env = Some(EnvMap::load(&self.dev, path)?);
            }
        } else if self.env.is_some() {
            self.env = None;
            self.accum = None;
        }
        let hdri = want_hdri.is_some();
        let env_ref = self.env.as_ref().unwrap_or(&self.dummy_env);
        let default_lighting = !hdri && scene.lights.is_empty() && !any_emissive;
        let env_light_on = if hdri { opts.hdri_ambient && env_ref.sampleable } else { default_lighting };
        let skybox = hdri && opts.hdri_skybox;
        let em_count = em.len() as u32;
        let (p_env, p_emis) = match (env_light_on, em_count > 0) {
            (true, true) => (0.5, 0.5),
            (true, false) => (1.0, 0.0),
            (false, true) => (0.0, 1.0),
            (false, false) => (0.0, 0.0),
        };
        if default_lighting {
            approx.push("default lighting: soft key light plus gradient sky (the scene has no lights)".into());
        }
        if scene.lights.len() > MAX_PUNCTUAL {
            approx.push(format!("only the first {MAX_PUNCTUAL} scene lights are used"));
        }
        let rot = env_rotation(opts.up.vector(), opts.hdri_rotation);

        // ---- lights ----
        // `--light-intensity` scales the punctual lights, the default key light and the environment light.
        let light_scale = opts.light_intensity.max(0.0);
        let mut lights = [[0.0f32; 4]; MAX_PUNCTUAL * 3];
        let mut nl = 0usize;
        for l in scene.lights.iter().take(MAX_PUNCTUAL) {
            let li = l.intensity * light_scale;
            let color = [l.color[0] * li, l.color[1] * li, l.color[2] * li];
            let dirv = DVec3::from(l.direction).try_normalize().unwrap_or(DVec3::NEG_Y);
            let (ty, pos) = match l.kind {
                LightKind::Directional => (0.0f32, to_f32(-dirv)),
                LightKind::Point | LightKind::Spot => {
                    (if l.kind == LightKind::Point { 1.0 } else { 2.0 }, to_f32(DVec3::from(l.position) - eye))
                }
            };
            let outer = l.cone.clamp(0.01, 1.55);
            lights[nl * 3] = v4(pos, ty);
            lights[nl * 3 + 1] = v4(color, outer.cos());
            lights[nl * 3 + 2] = v4(to_f32(dirv), (outer * 0.8).cos());
            nl += 1;
        }

        // ---- parameters ----
        // Reuse cached per-geometry AABBs from `GpuGeometry` so cached frames avoid scanning millions of vertices.
        let mut scene_bounds = igv_scene::Aabb::EMPTY;
        for inst in scene.instances.iter().filter(|i| i.visible) {
            let local = match inst.geometry {
                Geometry::Mesh(i) => geom.meshes.get(i).map(|g| g.bounds),
                Geometry::Points(i) => geom.points.get(i).map(|g| g.bounds),
                Geometry::Splats(i) => geom.splats.get(i).map(|g| g.bounds),
                Geometry::Field(_) => None,
            };
            if let Some(b) = local {
                scene_bounds.union(&b.transformed(&inst.matrix()));
            }
        }
        let diag = scene_bounds.diagonal();
        let diag = if diag.is_finite() && diag > 0.0 { diag } else { 1.0 };
        let key_dir = (-fwd + up * 0.8 - right * 0.6).normalize();
        let mut params = GpuParams {
            cam_fwd: [fwd.x as f32, fwd.y as f32, fwd.z as f32, tan_or_h as f32],
            cam_right: [right.x as f32, right.y as f32, right.z as f32, w as f32 / h as f32],
            cam_up: [up.x as f32, up.y as f32, up.z as f32, ortho],
            background: opts.background,
            cfg: [
                w,
                h,
                opts.max_bounces.min(64),
                u32::from(skybox) | u32::from(env_light_on) << 1 | u32::from(hdri) << 2,
            ],
            cfg2: [0, 0, em_count, nl as u32],
            sel: [p_env, p_emis, diag as f32, INDIRECT_CLAMP],
            env_dims: [env_ref.width as f32, env_ref.height as f32, light_scale, 0.0],
            rot_x: v4(rot[0], 0.0),
            rot_y: v4(rot[1], 0.0),
            rot_z: v4(rot[2], 0.0),
            sky_zenith: [0.30, 0.36, 0.46, 0.0],
            sky_horizon: [0.42, 0.42, 0.42, 0.0],
            sky_ground: [0.12, 0.11, 0.10, 0.0],
            sky_up: v4(to_f32(DVec3::from(opts.up.vector())), 0.0),
            key_dir: v4(to_f32(key_dir), (4.0f64.to_radians()).cos() as f32),
            key_color: [
                2.2 * light_scale,
                2.2 * light_scale,
                2.2 * light_scale,
                if default_lighting { 1.0 } else { 0.0 },
            ],
            lights,
        };
        let det_seed = if opts.deterministic { opts.seed } else { 0 };
        let accum_key = compute_accum_key(&AccumKeyInput {
            gkey: &self.geom.as_ref().unwrap().key,
            env_key: self.env.as_ref().and_then(|e| e.key.as_ref()),
            params_no_seed: &params,
            deterministic: opts.deterministic,
            det_seed,
            gmats: &gmats,
            infos: &infos,
            tl_insts: &tl_insts,
            em: &em,
        });

        // ---- TLAS & targets ----
        let need = tl_insts.len() as u32;
        if self.tlas.as_ref().map(|t| t.capacity() < need).unwrap_or(true) {
            self.tlas = None;
            self.accum = None;
            self.tlas = Some(Tlas::new(&self.dev, need.max(16))?);
        }
        let use_external_denoiser = opts.raytracing_denoise && self.external.is_some();
        let use_builtin_denoise = opts.raytracing_denoise && !use_external_denoiser;
        self.ensure_targets(w, h, use_builtin_denoise)?;

        let accum_hit =
            self.accum.filter(|a| a.key == accum_key && spp >= a.spp && self.tlas.is_some() && self.targets.is_some());
        let (mut done, seed, need_clear_and_tlas) = match accum_hit {
            Some(prev) => (prev.spp, prev.seed, false),
            None => {
                let seed = if opts.deterministic {
                    opts.seed
                } else {
                    let t = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0);
                    opts.seed ^ t.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                };
                (0, seed, true)
            }
        };
        params.cfg2[0] = seed as u32;
        params.cfg2[1] = (seed >> 32) as u32;

        // If we are about to trace new samples, clear `self.accum` first so an error mid-trace never leaves stale state.
        if done < spp {
            self.accum = None;
        }
        let geom = self.geom.as_ref().unwrap();
        if geom.textures.len() as u32 > self.pipes.max_textures() {
            return Err(RenderError::Unsupported(format!(
                "scene has {} textures; the device supports at most {} in one descriptor array",
                geom.textures.len(),
                self.pipes.max_textures()
            )));
        }

        // ---- upload per-frame buffers & RT descriptors (skipped when 0 new rays are needed) ----
        let dev = &self.dev;
        let d = &dev.device;
        let rt_set = if done < spp {
            let info_bytes: &[u8] = bytemuck::cast_slice(&infos);
            let insts_b = self.insts_buf.set(dev, info_bytes, 16)?.descriptor();
            let mats_b = self.mats_buf.set(dev, bytemuck::cast_slice(&gmats), 16)?.descriptor();
            let em_dummy = [GpuEmTri::zeroed()];
            let em_slice: &[GpuEmTri] = if em.is_empty() { &em_dummy } else { &em };
            let em_b = self.em_buf.set(dev, bytemuck::cast_slice(em_slice), 16)?.descriptor();
            let ubo_b = {
                let b = self.ubo_buf.set(dev, bytemuck::bytes_of(&params), 16)?;
                vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: std::mem::size_of::<GpuParams>() as u64 }
            };
            let geom = self.geom.as_ref().unwrap();
            let tg = self.targets.as_ref().unwrap();
            let env_ref = self.env.as_ref().unwrap_or(&self.dummy_env);
            let set = unsafe {
                d.reset_descriptor_pool(self.pipes.rt_pool, vk::DescriptorPoolResetFlags::empty())
                    .map_err(|e| vk_err("vkResetDescriptorPool", e))?;
                let counts = [geom.textures.len() as u32];
                let mut var =
                    vk::DescriptorSetVariableDescriptorCountAllocateInfo::default().descriptor_counts(&counts);
                let layouts = [self.pipes.rt_set_layout];
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pipes.rt_pool)
                        .set_layouts(&layouts)
                        .push_next(&mut var),
                )
                .map_err(|e| vk_err("vkAllocateDescriptorSets (rt)", e))?[0]
            };
            let tlas_h = [self.tlas.as_ref().unwrap().accel.handle];
            let mut as_write =
                vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlas_h);
            let img = |i: &Image| {
                [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: i.view,
                    image_layout: vk::ImageLayout::GENERAL,
                }]
            };
            let (i_acc, i_alb, i_nrm) = (img(&tg.accum), img(&tg.albedo), img(&tg.normal));
            let sb = |b: &Buffer| [b.descriptor()];
            let (b_v, b_i, b_p, b_a, b_env, b_sp) = (
                sb(&geom.verts),
                sb(&geom.indices),
                sb(&geom.pcolors),
                sb(&geom.aabbs),
                sb(&env_ref.data),
                sb(&geom.splat_data),
            );
            let (b_inst, b_mat, b_em, b_ubo) = ([insts_b], [mats_b], [em_b], [ubo_b]);
            let env_img = [vk::DescriptorImageInfo {
                sampler: self.pipes.sampler_env,
                image_view: env_ref.tex.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let lut_img = [vk::DescriptorImageInfo {
                sampler: self.pipes.sampler_lut,
                image_view: self.dfg_lut.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let tex_infos: Vec<vk::DescriptorImageInfo> = geom
                .textures
                .iter()
                .map(|t| vk::DescriptorImageInfo {
                    sampler: self.pipes.sampler_tex,
                    image_view: t.view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                })
                .collect();
            use vk::DescriptorType as DT;
            let wr = |b: u32, ty: DT| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b).descriptor_type(ty);
            let mut as_w = wr(0, DT::ACCELERATION_STRUCTURE_KHR).push_next(&mut as_write);
            as_w.descriptor_count = 1;
            let writes = [
                as_w,
                wr(1, DT::STORAGE_IMAGE).image_info(&i_acc),
                wr(2, DT::STORAGE_IMAGE).image_info(&i_alb),
                wr(3, DT::STORAGE_IMAGE).image_info(&i_nrm),
                wr(4, DT::STORAGE_BUFFER).buffer_info(&b_v),
                wr(5, DT::STORAGE_BUFFER).buffer_info(&b_i),
                wr(6, DT::STORAGE_BUFFER).buffer_info(&b_inst),
                wr(7, DT::STORAGE_BUFFER).buffer_info(&b_mat),
                wr(8, DT::STORAGE_BUFFER).buffer_info(&b_em),
                wr(9, DT::STORAGE_BUFFER).buffer_info(&b_p),
                wr(10, DT::STORAGE_BUFFER).buffer_info(&b_a),
                wr(11, DT::COMBINED_IMAGE_SAMPLER).image_info(&env_img),
                wr(12, DT::STORAGE_BUFFER).buffer_info(&b_env),
                wr(13, DT::UNIFORM_BUFFER).buffer_info(&b_ubo),
                wr(pipelines::RT_BINDING_LUT, DT::COMBINED_IMAGE_SAMPLER).image_info(&lut_img),
                wr(pipelines::RT_BINDING_SPLATS, DT::STORAGE_BUFFER).buffer_info(&b_sp),
                wr(pipelines::RT_BINDING_TEXTURES, DT::COMBINED_IMAGE_SAMPLER).image_info(&tex_infos),
            ];
            unsafe { d.update_descriptor_sets(&writes, &[]) };
            Some(set)
        } else {
            None
        };

        // ---- post-processing descriptors (prepared up front so the final trace submit can fuse post + copy) ----
        let tg = self.targets.as_ref().unwrap();
        let (img_a, img_b) = match &tg.denoise {
            Some((a, b)) if use_builtin_denoise => (a, b),
            _ => (&tg.accum, &tg.accum),
        };
        let cs_sets = unsafe {
            d.reset_descriptor_pool(self.pipes.cs_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| vk_err("vkResetDescriptorPool", e))?;
            let layouts = [self.pipes.cs_set_layout; 2];
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pipes.cs_pool).set_layouts(&layouts),
            )
            .map_err(|e| vk_err("vkAllocateDescriptorSets (cs)", e))?
        };
        {
            let img = |i: &Image| {
                [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: i.view,
                    image_layout: vk::ImageLayout::GENERAL,
                }]
            };
            let (i_acc, i_alb, i_nrm, i_a, i_b) =
                (img(&tg.accum), img(&tg.albedo), img(&tg.normal), img(img_a), img(img_b));
            let out_info = [tg.out.descriptor()];
            use vk::DescriptorType as DT;
            let mut writes = Vec::new();
            for (si, (src, dst)) in [(&i_a, &i_b), (&i_b, &i_a)].into_iter().enumerate() {
                let set = cs_sets[si];
                let wr =
                    |b: u32, ty: DT| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b).descriptor_type(ty);
                writes.push(wr(0, DT::STORAGE_IMAGE).image_info(&i_acc));
                writes.push(wr(1, DT::STORAGE_IMAGE).image_info(&i_alb));
                writes.push(wr(2, DT::STORAGE_IMAGE).image_info(&i_nrm));
                writes.push(wr(3, DT::STORAGE_IMAGE).image_info(src));
                writes.push(wr(4, DT::STORAGE_IMAGE).image_info(dst));
                writes.push(wr(5, DT::STORAGE_BUFFER).buffer_info(&out_info));
            }
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }
        let group_x = w.div_ceil(8);
        let group_y = h.div_ceil(8);
        let tone_mode = match opts.tone_mapping {
            ToneMapping::None => 0u32,
            ToneMapping::Aces => 1,
            ToneMapping::Khronos => 2,
        };
        const ATROUS_ITERATIONS: u32 = 5;
        let record_post = |cb: vk::CommandBuffer, src_stage: vk::PipelineStageFlags, src_access: vk::AccessFlags| {
            let sync = |cb: vk::CommandBuffer, from: vk::PipelineStageFlags, from_access: vk::AccessFlags| unsafe {
                d.cmd_pipeline_barrier(
                    cb,
                    from,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(from_access)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
                    &[],
                    &[],
                );
            };
            let push = |cb: vk::CommandBuffer, step: u32, flags: u32, sigma: f32| {
                let pc = ComputePush { a: [w, h, step, flags], b: [1.0 / spp as f32, opts.exposure, sigma, 0.0] };
                unsafe {
                    d.cmd_push_constants(
                        cb,
                        self.pipes.cs_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc),
                    )
                };
            };
            let bind = |cb: vk::CommandBuffer, pipe: vk::Pipeline, set: vk::DescriptorSet| unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.cs_layout, 0, &[set], &[]);
            };
            let dispatch = |cb: vk::CommandBuffer| unsafe { d.cmd_dispatch(cb, group_x, group_y, 1) };
            sync(cb, src_stage, src_access);
            let mut final_set = cs_sets[0];
            let mut denoise_flag = 0u32;
            if use_builtin_denoise {
                // Prefilter writes A through S1 (src B, dst A).
                bind(cb, self.pipes.pre_pipe, cs_sets[1]);
                push(cb, 0, 0, 0.0);
                dispatch(cb);
                for it in 0..ATROUS_ITERATIONS {
                    sync(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE);
                    let set = if it % 2 == 0 { cs_sets[0] } else { cs_sets[1] };
                    bind(cb, self.pipes.atrous_pipe, set);
                    push(cb, 1 << it, 0, 3.0);
                    dispatch(cb);
                }
                final_set = if ATROUS_ITERATIONS % 2 == 1 { cs_sets[1] } else { cs_sets[0] };
                denoise_flag = 1;
                sync(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE);
            }
            bind(cb, self.pipes.tone_pipe, final_set);
            push(cb, 0, denoise_flag | (tone_mode << 8), 0.0);
            dispatch(cb);
            unsafe {
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                    &[],
                    &[],
                );
                d.cmd_copy_buffer(
                    cb,
                    tg.out.buf,
                    tg.readback.buf,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: u64::from(w) * u64::from(h) * 8 }],
                );
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ)],
                    &[],
                    &[],
                );
            }
        };

        // ---- trace (with fused post-processing + readback copy on the final batch when no external denoiser runs) ----
        let t_trace = Instant::now();
        let mut next_ms_per_spp = self.last_ms_per_spp;
        let mut batch = next_ms_per_spp.map(|per| ((150.0 / per.max(0.05)) as u32).clamp(1, 256)).unwrap_or(1);
        let mut dispatches = 0u32;
        let mut first_fresh = need_clear_and_tlas;
        let mut post_ran = false;
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        let callable = vk::StridedDeviceAddressRegionKHR::default();
        while done < spp {
            let n = batch.min(spp - done);
            let fuse_post = done + n == spp && !use_external_denoiser;
            let rt_set = rt_set.expect("rt_set allocated when done < spp");
            let t_batch = Instant::now();
            let tlas = self.tlas.as_mut().unwrap();
            dev.one_shot(|cb| {
                unsafe {
                    if first_fresh {
                        let clear = vk::ClearColorValue { float32: [0.0; 4] };
                        let range = [vkctx::color_range()];
                        for i in [&tg.accum, &tg.albedo, &tg.normal] {
                            d.cmd_clear_color_image(cb, i.image, vk::ImageLayout::GENERAL, &clear, &range);
                        }
                        d.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR,
                            vk::DependencyFlags::empty(),
                            &[vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)],
                            &[],
                            &[],
                        );
                        tlas.record_build(dev, cb, &tl_insts)?;
                    }
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::RAY_TRACING_KHR, self.pipes.rt_pipeline);
                    d.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::RAY_TRACING_KHR,
                        self.pipes.rt_layout,
                        0,
                        &[rt_set],
                        &[],
                    );
                    for s in 0..n {
                        let idx = (done + s).to_le_bytes();
                        d.cmd_push_constants(cb, self.pipes.rt_layout, vk::ShaderStageFlags::RAYGEN_KHR, 0, &idx);
                        dev.rt_fn.cmd_trace_rays(
                            cb,
                            &self.pipes.raygen,
                            &self.pipes.miss,
                            &self.pipes.hit,
                            &callable,
                            w,
                            h,
                            1,
                        );
                        if s + 1 < n {
                            d.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR,
                                vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR,
                                vk::DependencyFlags::empty(),
                                &[barrier],
                                &[],
                                &[],
                            );
                        }
                    }
                }
                if fuse_post {
                    record_post(cb, vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR, vk::AccessFlags::SHADER_WRITE);
                }
                Ok(())
            })?;
            first_fresh = false;
            dispatches += n;
            let per = t_batch.elapsed().as_secs_f64() * 1e3 / f64::from(n);
            next_ms_per_spp = Some(per);
            batch = ((150.0 / per.max(0.05)) as u32).clamp(1, 256);
            done += n;
            if fuse_post {
                post_ran = true;
            }
        }
        stats.trace_ms = if dispatches > 0 { t_trace.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        stats.dispatches = dispatches;

        // ---- post: external denoiser (if any), unfused compute post-pass, CPU readback ----
        let t_post = Instant::now();
        let mut denoised = false;
        let mut external_name: Option<String> = None;
        if use_external_denoiser && let Some(ext) = self.external.as_mut() {
            external_name = Some(ext.name().to_string());
            run_external_denoiser(dev, tg, ext.as_mut(), w, h, spp)?;
            denoised = true;
        }
        if !post_ran {
            dev.one_shot(|cb| {
                record_post(
                    cb,
                    vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                );
                Ok(())
            })?;
        }
        if use_builtin_denoise {
            denoised = true;
            approx.push("edge-avoiding à-trous denoiser (spatial)".into());
        }
        if let Some(n) = external_name {
            approx.push(format!("external denoiser: {n}"));
        }
        let bytes = (w as usize) * (h as usize) * 4;
        let mut image = SceneImage::new(w, h);
        {
            let mapped = tg.readback.mapped()?;
            image.rgba8.copy_from_slice(&mapped[..bytes]);
            if has_splats {
                let depth: Vec<f32> = mapped[bytes..bytes * 2]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let cam = splats::Cam { eye, right, up, fwd, tan_or_h, ortho: ortho > 0.5, w, h };
                let rep = splats::composite(scene, &cam, opts, &depth, &mut image.rgba8);
                stats.splats = rep.drawn;
                approx.push(
                    "gaussian splats are composited analytically for primary rays (EWA projection, SH colour, depth-tested against the primary hit) and ray-traced via ellipsoid BLAS (DC colour, stochastic Gaussian alpha) for secondary rays (reflections, refractions, GI) and shadow rays".into(),
                );
                if rep.sh_reduced {
                    approx.push("gaussian splats with missing SH coefficients use degree 0".into());
                }
            }
        }
        if !scene.banners.is_empty() || !scene.annotations.is_empty() {
            igv_scene::text::stamp_scene_overlays(&mut image, scene, camera, opts);
        }
        stats.post_ms = t_post.elapsed().as_secs_f64() * 1e3;
        stats.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        self.last_ms_per_spp = next_ms_per_spp;
        // `run_external_denoiser` overwrites `tg.accum` in-place, so invalidate the raw accumulation cache when it ran.
        self.accum = if use_external_denoiser { None } else { Some(AccumState { key: accum_key, spp, seed }) };
        let meta = FrameMeta {
            backend: "rtx-pathtracer".into(),
            samples: spp,
            denoised,
            frame_ms: stats.total_ms,
            approximations: approx,
            adapter: self.dev.info.name.clone(),
        };
        self.stats = stats;
        Ok(RenderOutput { image, meta })
    }
}

/// Read back the accumulated image and guides, run the plug-in denoiser, and write the result into the accumulation image.
fn run_external_denoiser(
    dev: &Arc<DevShared>,
    tg: &Targets,
    ext: &mut dyn ExternalDenoiser,
    w: u32,
    h: u32,
    spp: u32,
) -> Result<(), RenderError> {
    let n = (w as usize) * (h as usize);
    let sz = (n * 16) as u64;
    let mut rb =
        Buffer::new(dev, sz * 3, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "denoise readback", 16)?;
    dev.one_shot(|cb| {
        unsafe {
            dev.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                &[],
                &[],
            );
            for (k, img) in [&tg.accum, &tg.albedo, &tg.normal].into_iter().enumerate() {
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(sz * k as u64)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
                dev.device.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, rb.buf, &[region]);
            }
        }
        Ok(())
    })?;
    let all: Vec<f32> = bytemuck::pod_collect_to_vec(rb.mapped()?);
    let (acc, alb, nrm) = (&all[..n * 4], &all[n * 4..n * 8], &all[n * 8..n * 12]);
    let inv = 1.0 / spp as f32;
    let mut color = vec![0.0f32; n * 3];
    let mut albedo = vec![0.0f32; n * 3];
    let mut normal = vec![0.0f32; n * 3];
    for i in 0..n {
        let cnt = nrm[i * 4 + 3].max(1.0);
        for c in 0..3 {
            color[i * 3 + c] = acc[i * 4 + c] * inv;
            albedo[i * 3 + c] = alb[i * 4 + c] / cnt;
            normal[i * 3 + c] = nrm[i * 4 + c] / cnt;
        }
        let l = (normal[i * 3] * normal[i * 3]
            + normal[i * 3 + 1] * normal[i * 3 + 1]
            + normal[i * 3 + 2] * normal[i * 3 + 2])
            .sqrt();
        if l > 1e-3 {
            for c in 0..3 {
                normal[i * 3 + c] /= l;
            }
        } else {
            for c in 0..3 {
                normal[i * 3 + c] = 0.0;
            }
        }
    }
    let out = ext
        .denoise(w, h, &color, &albedo, &normal)
        .map_err(|e| RenderError::Gpu(format!("external denoiser '{}' failed: {e}", ext.name())))?;
    if out.len() != n * 3 {
        return Err(RenderError::Gpu(format!(
            "external denoiser '{}' returned {} floats, expected {}",
            ext.name(),
            out.len(),
            n * 3
        )));
    }
    // Write back as accumulated sums so the tone-mapping pass is unchanged. Alpha is preserved.
    let mut up = vec![0.0f32; n * 4];
    for i in 0..n {
        for c in 0..3 {
            up[i * 4 + c] = if out[i * 3 + c].is_finite() { out[i * 3 + c].max(0.0) * spp as f32 } else { 0.0 };
        }
        up[i * 4 + 3] = acc[i * 4 + 3];
    }
    let mut staging =
        Buffer::new(dev, sz, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "denoise upload", 16)?;
    staging.write(0, bytemuck::cast_slice(&up))?;
    let _ = &mut rb;
    dev.one_shot(|cb| {
        unsafe {
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            dev.device.cmd_copy_buffer_to_image(cb, staging.buf, tg.accum.image, vk::ImageLayout::GENERAL, &[region]);
        }
        Ok(())
    })
}
