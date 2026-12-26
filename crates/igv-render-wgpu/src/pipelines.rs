//! Bind group layouts, default resources and the lazily built render pipeline cache.

use crate::env::cache_root;
use crate::gpu_types::{
    AxesGridUniform, DrawUniform, FrameUniform, GridUniform, MaterialUniform, PostParams, instance_layout,
    vertex_layout,
};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const OIT_ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const OIT_REVEAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
pub const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FinalMode {
    Copy,
    Fxaa,
    Downsample,
}

/// Fragment stage / blend flavour of the point pipelines.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PointVariant {
    /// Opaque, depth at the quad centre (legacy disc and the flat F3D shapes).
    Flat,
    /// Opaque with a spherical depth impostor.
    Sphere,
    /// Premultiplied alpha blending, depth tested, not depth writing.
    Gaussian,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PipeKey {
    Mesh {
        cull_back: bool,
        prepass: bool,
    },
    MeshOit,
    MeshAlpha,
    MeshStochastic,
    Depth {
        cull_back: bool,
    },
    /// Point sprites. `compact` = point-set vertex layout, otherwise mesh vertices.
    Points {
        compact: bool,
        variant: PointVariant,
    },
    /// A point set as plain discs, without instances.
    PointCloud,
    /// Depth of a sample of a point set's discs, drawn first to hide the discs behind them.
    PointCloudDepth,
    Lines,
    /// Unoccluded X-ray thick lines (F3D `--armature` skeleton overlay, drawn after geometry without depth testing).
    LinesOverlay,
    Grid,
    AxesGrid,
    Sky {
        depth: bool,
    },
    BokehDir,
    BokehRhomboid,
    Taa,
    Tonemap,
    /// Fused tonemap + display target output (skips LDR intermediate when no post-AA/overlay follows).
    TonemapDirect {
        format: wgpu::TextureFormat,
    },
    DisplayDepth,
    OitComposite,
    Ssao,
    Blur,
    Axes,
    Bar,
    Final {
        mode: FinalMode,
        format: wgpu::TextureFormat,
    },
    /// Straight-alpha blend of a post-bind-group texture over the existing target (grid reflection in the window).
    Over {
        format: wgpu::TextureFormat,
    },
}

pub struct Layouts {
    pub frame: wgpu::BindGroupLayout,
    pub env_res: wgpu::BindGroupLayout,
    pub material: wgpu::BindGroupLayout,
    pub geom: wgpu::BindGroupLayout,
    /// Per-vertex flow parameter of a line mesh (animated flow dashes).
    pub flow: wgpu::BindGroupLayout,
    pub cmap: wgpu::BindGroupLayout,
    pub grid: wgpu::BindGroupLayout,
    pub axes_grid: wgpu::BindGroupLayout,
    pub post: wgpu::BindGroupLayout,
    pub skybox: wgpu::BindGroupLayout,
    pub hdr: wgpu::BindGroupLayout,
    pub depth_tex: wgpu::BindGroupLayout,
}

fn entry(binding: u32, visibility: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

fn tex2d(filterable: bool) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

fn uniform(min: usize, dynamic: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: dynamic,
        min_binding_size: wgpu::BufferSize::new(min as u64),
    }
}

fn storage_ro() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

impl Layouts {
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::ShaderStages as S;
        let vf = S::VERTEX | S::FRAGMENT;
        let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        Self {
            frame: bgl(
                "frame",
                &[
                    entry(0, vf, uniform(size_of::<FrameUniform>(), false)),
                    entry(1, vf, uniform(size_of::<DrawUniform>(), true)),
                ],
            ),
            env_res: bgl(
                "env resources",
                &[
                    entry(
                        0,
                        S::FRAGMENT,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::Cube,
                            multisampled: false,
                        },
                    ),
                    entry(1, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                    entry(2, S::FRAGMENT, tex2d(true)),
                    entry(
                        3,
                        S::FRAGMENT,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                    ),
                    entry(4, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
                    entry(5, S::FRAGMENT, tex2d(true)),
                    entry(6, S::FRAGMENT, tex2d(true)),
                    // Override textures: base colour, ORM, normal, emissive, matcap.
                    entry(7, S::FRAGMENT, tex2d(true)),
                    entry(8, S::FRAGMENT, tex2d(true)),
                    entry(9, S::FRAGMENT, tex2d(true)),
                    entry(10, S::FRAGMENT, tex2d(true)),
                    entry(11, S::FRAGMENT, tex2d(true)),
                ],
            ),
            material: bgl(
                "material",
                &[
                    entry(0, S::FRAGMENT, uniform(size_of::<MaterialUniform>(), false)),
                    entry(1, S::FRAGMENT, tex2d(true)),
                    entry(2, S::FRAGMENT, tex2d(true)),
                    entry(3, S::FRAGMENT, tex2d(true)),
                    entry(4, S::FRAGMENT, tex2d(true)),
                    entry(5, S::FRAGMENT, tex2d(true)),
                    entry(6, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                ],
            ),
            geom: bgl("geometry", &[entry(0, S::VERTEX, storage_ro()), entry(1, S::VERTEX, storage_ro())]),
            flow: bgl("flow", &[entry(0, S::VERTEX, storage_ro())]),
            cmap: bgl(
                "colormap",
                &[
                    entry(0, vf, tex2d(true)),
                    entry(1, vf, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                ],
            ),
            grid: bgl("grid", &[entry(0, vf, uniform(size_of::<GridUniform>(), false))]),
            axes_grid: bgl("axes grid", &[entry(0, vf, uniform(size_of::<AxesGridUniform>(), false))]),
            post: bgl(
                "post",
                &[
                    entry(0, S::FRAGMENT, uniform(size_of::<PostParams>(), false)),
                    entry(1, S::FRAGMENT, tex2d(true)),
                    entry(2, S::FRAGMENT, tex2d(true)),
                    entry(3, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                ],
            ),
            skybox: bgl(
                "skybox",
                &[
                    entry(0, S::FRAGMENT, tex2d(true)),
                    entry(1, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                ],
            ),
            hdr: bgl("hdr", &[entry(0, S::FRAGMENT, tex2d(false))]),
            depth_tex: bgl(
                "depth",
                &[entry(
                    0,
                    S::FRAGMENT,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                )],
            ),
        }
    }
}

/// Small shared resources: default textures, samplers, a dummy storage buffer.
pub struct Defaults {
    pub white: wgpu::TextureView,
    pub flat_normal: wgpu::TextureView,
    pub white_r8: wgpu::TextureView,
    pub dummy_depth: wgpu::TextureView,
    pub dummy_lut: wgpu::TextureView,
    pub tex_sampler: wgpu::Sampler,
    pub clamp_sampler: wgpu::Sampler,
    pub shadow_sampler: wgpu::Sampler,
    pub dummy_storage: wgpu::Buffer,
    pub _textures: Vec<wgpu::Texture>,
}

impl Defaults {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let mut keep = Vec::new();
        let mk = |label: &str, format: wgpu::TextureFormat, texel: &[u8], layers: u32, usage: wgpu::TextureUsages| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            if !texel.is_empty() {
                let mut data = Vec::new();
                for _ in 0..layers {
                    data.extend_from_slice(texel);
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(texel.len() as u32),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
                );
            }
            tex
        };
        let white_t =
            mk("white", wgpu::TextureFormat::Rgba8Unorm, &[255, 255, 255, 255], 1, wgpu::TextureUsages::empty());
        let normal_t =
            mk("flat normal", wgpu::TextureFormat::Rgba8Unorm, &[128, 128, 255, 255], 1, wgpu::TextureUsages::empty());
        let r8_t = mk("white r8", wgpu::TextureFormat::R8Unorm, &[255], 1, wgpu::TextureUsages::empty());
        let cube_t =
            mk("dummy cube", wgpu::TextureFormat::Rgba8Unorm, &[40, 40, 40, 255], 6, wgpu::TextureUsages::empty());
        let lut_t =
            mk("dummy lut", wgpu::TextureFormat::Rgba8Unorm, &[128, 128, 128, 255], 1, wgpu::TextureUsages::empty());
        let depth_t = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dummy depth"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("clamp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });
        let dummy_storage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dummy storage"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let view = |t: &wgpu::Texture, cube: bool| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: if cube { Some(wgpu::TextureViewDimension::Cube) } else { None },
                ..Default::default()
            })
        };
        let out = Self {
            white: view(&white_t, false),
            flat_normal: view(&normal_t, false),
            white_r8: view(&r8_t, false),
            dummy_depth: view(&depth_t, false),
            dummy_lut: view(&lut_t, false),
            tex_sampler,
            clamp_sampler,
            shadow_sampler,
            dummy_storage,
            _textures: Vec::new(),
        };
        keep.extend([white_t, normal_t, r8_t, cube_t, lut_t, depth_t]);
        Self { _textures: keep, ..out }
    }
}

const PCACHE_MAGIC: &[u8; 8] = b"IGVPC001";

struct FnvHasher(u64);

impl Default for FnvHasher {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn shader_version_hash() -> u64 {
    static HASH: OnceLock<u64> = OnceLock::new();
    *HASH.get_or_init(|| {
        let mut h = FnvHasher::default();
        for src in [
            include_str!("shaders/common.wgsl"),
            include_str!("shaders/mesh.wgsl"),
            include_str!("shaders/depth.wgsl"),
            include_str!("shaders/points.wgsl"),
            include_str!("shaders/lines.wgsl"),
            include_str!("shaders/grid.wgsl"),
            include_str!("shaders/axesgrid.wgsl"),
            include_str!("shaders/skybox.wgsl"),
            include_str!("shaders/tonemap.wgsl"),
            include_str!("shaders/display_depth.wgsl"),
            include_str!("shaders/ssao.wgsl"),
            include_str!("shaders/overlay.wgsl"),
            include_str!("shaders/post.wgsl"),
            include_str!("shaders/mipmap.wgsl"),
            include_str!("shaders/ibl.wgsl"),
        ] {
            h.write(src.as_bytes());
            h.write(&[0xff]);
        }
        h.finish()
    })
}

fn pipe_key_hash(key: PipeKey) -> u64 {
    let mut h = FnvHasher::default();
    shader_version_hash().hash(&mut h);
    key.hash(&mut h);
    h.finish()
}

fn pipeline_cache_path(info: &wgpu::AdapterInfo) -> Option<PathBuf> {
    if std::env::var_os("IGV_NO_PIPELINE_CACHE").is_some() {
        return None;
    }
    let backend = format!("{:?}", info.backend).to_lowercase();
    cache_root().map(|d| d.join(format!("pipeline_cache_{backend}_{:04x}_{:04x}_v1.bin", info.vendor, info.device)))
}

fn decode_pipeline_cache(data: &[u8]) -> Option<(HashSet<u64>, Vec<u8>)> {
    if data.len() < 16 || &data[0..8] != PCACHE_MAGIC {
        return None;
    }
    let key_count = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
    let keys_end = 12usize.checked_add(key_count.checked_mul(8)?)?;
    if data.len() < keys_end + 4 {
        return None;
    }
    let mut keys = HashSet::with_capacity(key_count);
    for chunk in data[12..keys_end].as_chunks::<8>().0 {
        keys.insert(u64::from_le_bytes(*chunk));
    }
    let raw_len = u32::from_le_bytes(data[keys_end..keys_end + 4].try_into().ok()?) as usize;
    let raw_end = (keys_end + 4).checked_add(raw_len)?;
    if data.len() != raw_end || raw_len == 0 {
        return None;
    }
    Some((keys, data[keys_end + 4..raw_end].to_vec()))
}

fn encode_pipeline_cache(keys: &HashSet<u64>, raw: &[u8]) -> Vec<u8> {
    let mut sorted: Vec<u64> = keys.iter().copied().collect();
    sorted.sort_unstable();
    let mut out = Vec::with_capacity(16 + sorted.len() * 8 + raw.len());
    out.extend_from_slice(PCACHE_MAGIC);
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    for k in sorted {
        out.extend_from_slice(&k.to_le_bytes());
    }
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(raw);
    out
}

fn load_pipeline_cache_file(path: &Path) -> Option<(HashSet<u64>, Vec<u8>)> {
    let data = std::fs::read(path).ok()?;
    decode_pipeline_cache(&data)
}

fn save_pipeline_cache_file(path: &Path, keys: &HashSet<u64>, raw: &[u8]) {
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let out = encode_pipeline_cache(keys, raw);
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&tmp, &out).is_ok() && std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(path);
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

pub struct Pipelines {
    modules: HashMap<&'static str, wgpu::ShaderModule>,
    map: HashMap<PipeKey, wgpu::RenderPipeline>,
    cache: Option<wgpu::PipelineCache>,
    cache_path: Option<PathBuf>,
    cached_keys: HashSet<u64>,
    cache_dirty: bool,
}

fn source(name: &'static str) -> String {
    let common = include_str!("shaders/common.wgsl");
    match name {
        "mesh" => [common, include_str!("shaders/mesh.wgsl")].join("\n"),
        "depth" => [common, include_str!("shaders/depth.wgsl")].join("\n"),
        "points" => [common, include_str!("shaders/points.wgsl")].join("\n"),
        "lines" => [common, include_str!("shaders/lines.wgsl")].join("\n"),
        "grid" => [common, include_str!("shaders/grid.wgsl")].join("\n"),
        "axesgrid" => [common, include_str!("shaders/axesgrid.wgsl")].join(
            "
",
        ),
        "sky" => [common, include_str!("shaders/skybox.wgsl")].join("\n"),
        "tonemap" => [common, include_str!("shaders/tonemap.wgsl")].join("\n"),
        "display_depth" => [common, include_str!("shaders/display_depth.wgsl")].join("\n"),
        "ssao" => [common, include_str!("shaders/ssao.wgsl")].join("\n"),
        "overlay" => [common, include_str!("shaders/overlay.wgsl")].join("\n"),
        "post" => include_str!("shaders/post.wgsl").to_string(),
        _ => unreachable!("unknown shader {name}"),
    }
}

impl Pipelines {
    pub fn new(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Self {
        let mut cache = None;
        let mut cache_path = None;
        let mut cached_keys = HashSet::new();
        if device.features().contains(wgpu::Features::PIPELINE_CACHE)
            && let Some(path) = pipeline_cache_path(info)
        {
            let loaded = load_pipeline_cache_file(&path);
            let raw = loaded.as_ref().map(|(_, b)| b.as_slice());
            if let Some((keys, _)) = loaded.as_ref() {
                cached_keys = keys.clone();
            }
            // SAFETY: `fallback: true` instructs wgpu/Vulkan to safely ignore corrupt or driver-mismatched bytes.
            let pc = unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("igv pipeline cache"),
                    data: raw,
                    fallback: true,
                })
            };
            log::debug!(
                "hardware pipeline cache {} ({} keys)",
                if raw.is_some() { "loaded" } else { "created" },
                cached_keys.len()
            );
            cache = Some(pc);
            cache_path = Some(path);
        }
        Self { modules: HashMap::new(), map: HashMap::new(), cache, cache_path, cached_keys, cache_dirty: false }
    }

    pub fn cache(&self) -> Option<&wgpu::PipelineCache> {
        self.cache.as_ref()
    }

    pub fn mark_aux_compiled(&mut self, tag: u64) {
        if self.cache.is_some() {
            let mut h = FnvHasher::default();
            shader_version_hash().hash(&mut h);
            tag.hash(&mut h);
            if self.cached_keys.insert(h.finish()) {
                self.cache_dirty = true;
            }
        }
    }

    pub fn flush_cache(&mut self) {
        if !self.cache_dirty {
            return;
        }
        if let (Some(cache), Some(path)) = (&self.cache, &self.cache_path)
            && let Some(raw) = cache.get_data()
            && !raw.is_empty()
        {
            save_pipeline_cache_file(path, &self.cached_keys, &raw);
            log::debug!("hardware pipeline cache saved ({} bytes, {} keys)", raw.len(), self.cached_keys.len());
        }
        self.cache_dirty = false;
    }

    pub fn get(&self, key: PipeKey) -> &wgpu::RenderPipeline {
        self.map.get(&key).unwrap_or_else(|| panic!("pipeline {key:?} not prepared"))
    }

    fn get_module<'a>(
        modules: &'a mut HashMap<&'static str, wgpu::ShaderModule>,
        device: &wgpu::Device,
        name: &'static str,
    ) -> &'a wgpu::ShaderModule {
        modules.entry(name).or_insert_with(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(source(name).into()),
            })
        })
    }

    pub fn ensure(&mut self, device: &wgpu::Device, l: &Layouts, key: PipeKey) {
        if self.map.contains_key(&key) {
            return;
        }
        let p = Self::build_with(&mut self.modules, self.cache.as_ref(), device, l, key);
        self.map.insert(key, p);
        if self.cache.is_some() && self.cached_keys.insert(pipe_key_hash(key)) {
            self.cache_dirty = true;
        }
    }

    fn build_with(
        modules: &mut HashMap<&'static str, wgpu::ShaderModule>,
        cache: Option<&wgpu::PipelineCache>,
        device: &wgpu::Device,
        l: &Layouts,
        key: PipeKey,
    ) -> wgpu::RenderPipeline {
        let layout = |label: &str, groups: &[&wgpu::BindGroupLayout]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                push_constant_ranges: &[],
            })
        };
        let depth_state = |write: bool, compare: wgpu::CompareFunction| {
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: write,
                depth_compare: compare,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        };
        let ms = wgpu::MultisampleState::default();
        let opaque = |format: wgpu::TextureFormat| {
            Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })
        };
        let premult_over = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let tri_list = wgpu::PrimitiveState { cull_mode: None, ..Default::default() };
        let fs_pass = |key_name: &str,
                       fragment_entry: &'static str,
                       vs_entry: &'static str,
                       module: &wgpu::ShaderModule,
                       lay: &wgpu::PipelineLayout,
                       target: Option<wgpu::ColorTargetState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(key_name),
                layout: Some(lay),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs_entry),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fragment_entry),
                    compilation_options: Default::default(),
                    targets: &[target],
                }),
                primitive: tri_list,
                depth_stencil: None,
                multisample: ms,
                multiview: None,
                cache,
            })
        };

        match key {
            PipeKey::Mesh { cull_back, prepass } => {
                let m = Self::get_module(modules, device, "mesh");
                let lay = layout("mesh layout", &[&l.frame, &l.env_res, &l.material, &l.geom]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if prepass { "mesh early-z" } else { "mesh" }),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[vertex_layout(), instance_layout()],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[opaque(HDR_FORMAT)],
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: if cull_back { Some(wgpu::Face::Back) } else { None },
                        ..Default::default()
                    },
                    depth_stencil: if prepass {
                        depth_state(false, wgpu::CompareFunction::GreaterEqual)
                    } else {
                        depth_state(true, wgpu::CompareFunction::Greater)
                    },
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::MeshOit => {
                let m = Self::get_module(modules, device, "mesh");
                let lay = layout("oit layout", &[&l.frame, &l.env_res, &l.material, &l.geom]);
                let add = wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                };
                let rev = wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc,
                    operation: wgpu::BlendOperation::Add,
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mesh oit"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[vertex_layout(), instance_layout()],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_oit"),
                        compilation_options: Default::default(),
                        targets: &[
                            Some(wgpu::ColorTargetState {
                                format: OIT_ACCUM_FORMAT,
                                blend: Some(wgpu::BlendState { color: add, alpha: add }),
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: OIT_REVEAL_FORMAT,
                                blend: Some(wgpu::BlendState { color: rev, alpha: rev }),
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                        ],
                    }),
                    primitive: tri_list,
                    depth_stencil: depth_state(false, wgpu::CompareFunction::Greater),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::MeshAlpha => {
                let m = Self::get_module(modules, device, "mesh");
                let lay = layout("alpha layout", &[&l.frame, &l.env_res, &l.material, &l.geom]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mesh alpha"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[vertex_layout(), instance_layout()],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_alpha"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: Some(premult_over),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: tri_list,
                    depth_stencil: depth_state(false, wgpu::CompareFunction::Greater),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::MeshStochastic => {
                let m = Self::get_module(modules, device, "mesh");
                let lay = layout("stochastic layout", &[&l.frame, &l.env_res, &l.material, &l.geom]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("mesh stochastic"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[vertex_layout(), instance_layout()],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_stochastic"),
                        compilation_options: Default::default(),
                        targets: &[opaque(HDR_FORMAT)],
                    }),
                    primitive: tri_list,
                    depth_stencil: depth_state(true, wgpu::CompareFunction::Greater),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::Depth { cull_back } => {
                let m = Self::get_module(modules, device, "depth");
                let lay = layout("depth layout", &[&l.frame, &l.material]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if cull_back { "depth cull" } else { "depth" }),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_depth"),
                        compilation_options: Default::default(),
                        buffers: &[vertex_layout(), instance_layout()],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_depth"),
                        compilation_options: Default::default(),
                        targets: &[],
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: if cull_back { Some(wgpu::Face::Back) } else { None },
                        ..Default::default()
                    },
                    depth_stencil: depth_state(true, wgpu::CompareFunction::Greater),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::Points { compact, variant } => {
                let m = Self::get_module(modules, device, "points");
                let lay = layout("points layout", &[&l.frame, &l.geom, &l.cmap]);
                let compact_attrs = [
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 12, shader_location: 1 },
                ];
                let mesh_attrs = [
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float16x4, offset: 40, shader_location: 4 },
                ];
                let buffers = if compact {
                    wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &compact_attrs,
                    }
                } else {
                    wgpu::VertexBufferLayout {
                        array_stride: 48,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &mesh_attrs,
                    }
                };
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("points"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some(if compact { "vs_compact" } else { "vs_mesh" }),
                        compilation_options: Default::default(),
                        buffers: &[buffers],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some(match variant {
                            PointVariant::Flat => "fs_point",
                            PointVariant::Sphere => "fs_point_sphere",
                            PointVariant::Gaussian => "fs_point_gauss",
                        }),
                        compilation_options: Default::default(),
                        targets: &[if variant == PointVariant::Gaussian {
                            Some(wgpu::ColorTargetState {
                                format: HDR_FORMAT,
                                blend: Some(premult_over),
                                write_mask: wgpu::ColorWrites::ALL,
                            })
                        } else {
                            opaque(HDR_FORMAT)
                        }],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: depth_state(variant != PointVariant::Gaussian, wgpu::CompareFunction::GreaterEqual),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::PointCloud | PipeKey::PointCloudDepth => {
                let depth_only = key == PipeKey::PointCloudDepth;
                let m = Self::get_module(modules, device, "points");
                let lay = layout("points layout", &[&l.frame, &l.geom, &l.cmap]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if depth_only { "point cloud depth" } else { "point cloud" }),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some(if depth_only { "vs_cloud_depth" } else { "vs_cloud" }),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some(if depth_only { "fs_cloud_depth" } else { "fs_point" }),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
                            write_mask: if depth_only { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL },
                        })],
                    }),
                    primitive: Default::default(),
                    depth_stencil: depth_state(true, wgpu::CompareFunction::GreaterEqual),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::Lines | PipeKey::LinesOverlay => {
                let overlay = matches!(key, PipeKey::LinesOverlay);
                let m = Self::get_module(modules, device, "lines");
                let lay = layout(
                    if overlay { "lines overlay layout" } else { "lines layout" },
                    &[&l.frame, &l.geom, &l.cmap, &l.flow],
                );
                let seg_attrs =
                    [wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32x2, offset: 0, shader_location: 0 }];
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(if overlay { "lines overlay" } else { "lines" }),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_line"),
                        compilation_options: Default::default(),
                        buffers: &[wgpu::VertexBufferLayout {
                            array_stride: 8,
                            step_mode: wgpu::VertexStepMode::Instance,
                            attributes: &seg_attrs,
                        }],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_line"),
                        compilation_options: Default::default(),
                        targets: &[opaque(HDR_FORMAT)],
                    }),
                    primitive: tri_list,
                    depth_stencil: if overlay { None } else { depth_state(true, wgpu::CompareFunction::GreaterEqual) },
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::Grid => {
                let m = Self::get_module(modules, device, "grid");
                let lay = layout("grid layout", &[&l.frame, &l.grid]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("grid"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_grid"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_grid"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: Some(premult_over),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: tri_list,
                    depth_stencil: depth_state(false, wgpu::CompareFunction::GreaterEqual),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::AxesGrid => {
                let m = Self::get_module(modules, device, "axesgrid");
                let lay = layout("axes grid layout", &[&l.frame, &l.axes_grid]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("axes grid"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_axgrid"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_axgrid"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: Some(premult_over),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: tri_list,
                    depth_stencil: depth_state(false, wgpu::CompareFunction::GreaterEqual),
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::Sky { depth } => {
                let m = Self::get_module(modules, device, "sky");
                let lay = layout("sky layout", &[&l.frame, &l.skybox]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("sky"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_sky"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_sky"),
                        compilation_options: Default::default(),
                        targets: &[opaque(HDR_FORMAT)],
                    }),
                    primitive: tri_list,
                    depth_stencil: if depth { depth_state(false, wgpu::CompareFunction::Always) } else { None },
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::BokehDir => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("bokeh dir layout", &[&l.post]);
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("bokeh dir"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some("vs_fullscreen"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some("fs_bokeh_dir"),
                        compilation_options: Default::default(),
                        targets: &[opaque(HDR_FORMAT), opaque(HDR_FORMAT)],
                    }),
                    primitive: tri_list,
                    depth_stencil: None,
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::BokehRhomboid => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("bokeh rhomboid layout", &[&l.post]);
                fs_pass("bokeh rhomboid", "fs_bokeh_rhomboid", "vs_fullscreen", m, &lay, opaque(HDR_FORMAT))
            }
            PipeKey::Taa => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("taa layout", &[&l.post]);
                fs_pass("taa", "fs_taa", "vs_fullscreen", m, &lay, opaque(LDR_FORMAT))
            }
            PipeKey::Tonemap => {
                let m = Self::get_module(modules, device, "tonemap");
                let lay = layout("tonemap layout", &[&l.frame, &l.hdr]);
                fs_pass("tonemap", "fs_tonemap", "vs_fullscreen", m, &lay, opaque(LDR_FORMAT))
            }
            PipeKey::TonemapDirect { format } => {
                let m = Self::get_module(modules, device, "tonemap");
                let lay = layout("tonemap layout", &[&l.frame, &l.hdr]);
                fs_pass("tonemap direct", "fs_tonemap_direct", "vs_fullscreen", m, &lay, opaque(format))
            }
            PipeKey::DisplayDepth => {
                let m = Self::get_module(modules, device, "display_depth");
                let lay = layout("display depth layout", &[&l.frame, &l.depth_tex, &l.cmap]);
                fs_pass("display depth", "fs_display_depth", "vs_fullscreen", m, &lay, opaque(LDR_FORMAT))
            }
            PipeKey::OitComposite => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("oit composite layout", &[&l.post]);
                fs_pass(
                    "oit composite",
                    "fs_oit",
                    "vs_fullscreen",
                    m,
                    &lay,
                    Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(premult_over),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                )
            }
            PipeKey::Ssao => {
                let m = Self::get_module(modules, device, "ssao");
                let lay = layout("ssao layout", &[&l.frame, &l.depth_tex]);
                fs_pass("ssao", "fs_ssao", "vs_fullscreen", m, &lay, opaque(AO_FORMAT))
            }
            PipeKey::Blur => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("blur layout", &[&l.post]);
                fs_pass("blur", "fs_blur", "vs_fullscreen", m, &lay, opaque(AO_FORMAT))
            }
            PipeKey::Axes | PipeKey::Bar => {
                let m = Self::get_module(modules, device, "overlay");
                let axes = key == PipeKey::Axes;
                let lay = layout("overlay layout", &[&l.frame, &l.cmap]);
                let blend = wgpu::BlendState::ALPHA_BLENDING;
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("overlay"),
                    layout: Some(&lay),
                    vertex: wgpu::VertexState {
                        module: m,
                        entry_point: Some(if axes { "vs_axes" } else { "vs_bar" }),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: m,
                        entry_point: Some(if axes { "fs_flat" } else { "fs_bar" }),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: LDR_FORMAT,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: tri_list,
                    depth_stencil: None,
                    multisample: ms,
                    multiview: None,
                    cache,
                })
            }
            PipeKey::Final { mode, format } => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("final layout", &[&l.post]);
                let entry = match mode {
                    FinalMode::Copy => "fs_copy",
                    FinalMode::Fxaa => "fs_fxaa",
                    FinalMode::Downsample => "fs_downsample",
                };
                fs_pass("final", entry, "vs_fullscreen", m, &lay, opaque(format))
            }
            PipeKey::Over { format } => {
                let m = Self::get_module(modules, device, "post");
                let lay = layout("over layout", &[&l.post]);
                let straight = wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                };
                let target =
                    Some(wgpu::ColorTargetState { format, blend: Some(straight), write_mask: wgpu::ColorWrites::ALL });
                fs_pass("over", "fs_copy", "vs_fullscreen", m, &lay, target)
            }
        }
    }
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        self.flush_cache();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_cache_blob_roundtrip_and_corruption_recovery() {
        let mut keys = HashSet::new();
        keys.insert(0x1111_2222_3333_4444);
        keys.insert(0xdead_beef_cafe_babe);
        let raw = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let encoded = encode_pipeline_cache(&keys, &raw);
        let (k2, r2) = decode_pipeline_cache(&encoded).expect("valid blob");
        assert_eq!(k2, keys);
        assert_eq!(r2, raw);
        assert!(decode_pipeline_cache(b"corrupt").is_none());
        assert!(decode_pipeline_cache(&encoded[..encoded.len() - 1]).is_none());
    }
}
