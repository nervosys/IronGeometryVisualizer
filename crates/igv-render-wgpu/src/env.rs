//! Image-based lighting: HDRI loading, GGX prefiltered specular cubemap, SH9 irradiance, BRDF LUT.

use crate::gpu_types::{IblParams, f32_to_f16};
use crate::mipmap::{MipGen, mip_count};
use igv_scene::RenderError;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::util::DeviceExt;

static NEXT_ENV_ID: AtomicU64 = AtomicU64::new(1);

fn next_env_id() -> u64 {
    NEXT_ENV_ID.fetch_add(1, Ordering::Relaxed)
}

pub const CUBE_SIZE: u32 = 256;
pub const BRDF_SIZE: u32 = 128;

const CACHE_MAGIC: &[u8; 8] = b"IGVHDRI1";
const BRDF_MAGIC: &[u8; 8] = b"IGVBRDF1";

/// Base cache directory for IGV on-disk caches (`%LOCALAPPDATA%\igv`, `$XDG_CACHE_HOME/igv`, `~/Library/Caches/igv`).
pub fn cache_root() -> Option<PathBuf> {
    let env_dir = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        env_dir("LOCALAPPDATA").map(|d| d.join("igv"))
    } else if cfg!(target_os = "macos") {
        env_dir("HOME").map(|d| d.join("Library").join("Caches").join("igv"))
    } else {
        env_dir("XDG_CACHE_HOME").or_else(|| env_dir("HOME").map(|h| h.join(".cache"))).map(|d| d.join("igv"))
    }
}

/// Directory for on-disk prefiltered HDRI and BRDF LUT caches (mirrors F3D's cache locations). Disabled when
/// `IGV_NO_HDRI_CACHE` is set.
pub fn hdri_cache_dir() -> Option<PathBuf> {
    if std::env::var_os("IGV_NO_HDRI_CACHE").is_some() {
        return None;
    }
    cache_root().map(|d| d.join("hdri_cache"))
}

/// Stable cache key for the embedded default environment (`assets/defaultHDRI.png`).
pub fn default_env_cache_key() -> u64 {
    let mut buf = Vec::with_capacity(256);
    buf.extend_from_slice(b"igv_default_env_v1");
    buf.extend_from_slice(&CUBE_SIZE.to_le_bytes());
    buf.extend_from_slice(include_bytes!("../assets/defaultHDRI.png"));
    igv_scene::fnv1a(&buf)
}

/// Stable cache key for an HDRI file based on its path, size, modification time and build parameters.
pub fn hdri_cache_key(path: &str, max_dim: u32) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    let canon = std::path::absolute(Path::new(path)).unwrap_or_else(|_| PathBuf::from(path));
    let mut buf = Vec::new();
    buf.extend_from_slice(canon.to_string_lossy().as_bytes());
    buf.extend_from_slice(&meta.len().to_le_bytes());
    if let Ok(modified) = meta.modified() {
        if let Ok(d) = modified.duration_since(std::time::UNIX_EPOCH) {
            buf.extend_from_slice(&d.as_secs().to_le_bytes());
            buf.extend_from_slice(&d.subsec_nanos().to_le_bytes());
        }
    }
    buf.extend_from_slice(&CUBE_SIZE.to_le_bytes());
    buf.extend_from_slice(&max_dim.to_le_bytes());
    Some(igv_scene::fnv1a(&buf))
}

struct CachedIbl {
    sh: [[f32; 4]; 9],
    /// Tight `Rgba16Float` cubemap mip bytes (6 faces per mip).
    mips: Vec<Vec<u8>>,
}

fn expected_mip_bytes(cube_size: u32, cube_mips: u32) -> Vec<usize> {
    (0..cube_mips)
        .map(|m| {
            let s = (cube_size >> m).max(1) as usize;
            s * s * 8 * 6
        })
        .collect()
}

fn load_cached_ibl(dir: &Path, key: u64, cube_size: u32, cube_mips: u32) -> Option<CachedIbl> {
    let path = dir.join(format!("{key:016x}.igvhdri"));
    let data = std::fs::read(&path).ok()?;
    let sizes = expected_mip_bytes(cube_size, cube_mips);
    let total_mips: usize = sizes.iter().sum();
    let header_len = 8 + 4 + 4 + 9 * 16;
    if data.len() != header_len + total_mips || &data[0..8] != CACHE_MAGIC {
        return None;
    }
    let cs = u32::from_le_bytes(data[8..12].try_into().ok()?);
    let cm = u32::from_le_bytes(data[12..16].try_into().ok()?);
    if cs != cube_size || cm != cube_mips {
        return None;
    }
    let sh: [[f32; 4]; 9] = bytemuck::pod_read_unaligned(&data[16..header_len]);
    let mut off = header_len;
    let mut mips = Vec::with_capacity(sizes.len());
    for len in sizes {
        mips.push(data[off..off + len].to_vec());
        off += len;
    }
    Some(CachedIbl { sh, mips })
}

fn save_cached_ibl(dir: &Path, key: u64, cube_size: u32, sh: &[[f32; 4]; 9], mips: &[Vec<u8>]) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let total_mips: usize = mips.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(16 + 9 * 16 + total_mips);
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&cube_size.to_le_bytes());
    out.extend_from_slice(&(mips.len() as u32).to_le_bytes());
    out.extend_from_slice(bytemuck::bytes_of(sh));
    for m in mips {
        out.extend_from_slice(m);
    }
    let tmp = dir.join(format!("{key:016x}.{}.tmp", std::process::id()));
    let dst = dir.join(format!("{key:016x}.igvhdri"));
    if std::fs::write(&tmp, &out).is_ok() && std::fs::rename(&tmp, &dst).is_err() {
        let _ = std::fs::remove_file(&dst);
        if std::fs::rename(&tmp, &dst).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn load_cached_brdf(dir: &Path, size: u32) -> Option<Vec<u8>> {
    let path = dir.join(format!("brdf_lut_{size}_v1.igvbrdf"));
    let data = std::fs::read(&path).ok()?;
    let expected = (size as usize) * (size as usize) * 8;
    let header_len = 8 + 4;
    if data.len() != header_len + expected || &data[0..8] != BRDF_MAGIC {
        return None;
    }
    let s = u32::from_le_bytes(data[8..12].try_into().ok()?);
    if s != size {
        return None;
    }
    Some(data[header_len..].to_vec())
}

fn save_cached_brdf(dir: &Path, size: u32, bytes: &[u8]) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let mut out = Vec::with_capacity(12 + bytes.len());
    out.extend_from_slice(BRDF_MAGIC);
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(bytes);
    let tmp = dir.join(format!("brdf_lut_{size}_v1.{}.tmp", std::process::id()));
    let dst = dir.join(format!("brdf_lut_{size}_v1.igvbrdf"));
    if std::fs::write(&tmp, &out).is_ok() && std::fs::rename(&tmp, &dst).is_err() {
        let _ = std::fs::remove_file(&dst);
        if std::fs::rename(&tmp, &dst).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// A decoded equirectangular environment (linear RGB, f32, top row first).
pub struct EnvImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<f32>,
}

/// A processed environment ready for shading.
pub struct Env {
    pub id: u64,
    /// Equirectangular texture view for skybox rendering (`None` for the cached built-in default environment).
    pub equi_view: Option<wgpu::TextureView>,
    pub cube_view: wgpu::TextureView,
    pub sh: [[f32; 4]; 9],
    pub max_lod: f32,
    _textures: Vec<wgpu::Texture>,
}

/// F3D's built-in default HDRI (`resources/defaultHDRI.png`, a 2x16 grey gradient: sRGB 143 at the zenith down to 37 at
/// the nadir). F3D lights every model with it (`hdri-ambient`) unless `--hdri-file` is given, so igv does the same.
pub fn procedural_env() -> EnvImage {
    let img = image::load_from_memory(include_bytes!("../assets/defaultHDRI.png")).expect("embedded default HDRI");
    // VTK builds the diffuse spherical harmonics from the PNG's raw 8-bit values (no sRGB decode), which makes the
    // default environment far brighter than its sRGB-decoded texture; matching F3D's pixels needs the raw values.
    let mut src = env_from_dynamic(img.clone());
    src.rgb = img.into_rgb32f().into_raw();
    // The source is only 2 texels wide, which aliases the SH / cubemap projections (azimuth-dependent lighting).
    // Resample it to 128x64 with vertical linear interpolation between texel centres; it is constant in azimuth.
    let (w, h) = (128u32, 64u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        let fy = ((y as f32 + 0.5) / h as f32 * src.height as f32 - 0.5).clamp(0.0, (src.height - 1) as f32);
        let (y0, t) = (fy.floor() as u32, fy.fract());
        let y1 = (y0 + 1).min(src.height - 1);
        let texel = |yy: u32, c: usize| {
            (0..src.width).map(|x| src.rgb[((yy * src.width + x) * 3) as usize + c]).sum::<f32>() / src.width as f32
        };
        let row = [0, 1, 2].map(|c| texel(y0, c) * (1.0 - t) + texel(y1, c) * t);
        for _ in 0..w {
            rgb.extend_from_slice(&row);
        }
    }
    EnvImage { width: w, height: h, rgb }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// 8-bit images are display-referred, so they are sRGB-decoded (as F3D does for 8-bit HDRI files); float images are linear.
fn env_from_dynamic(img: image::DynamicImage) -> EnvImage {
    let is_8bit = matches!(
        img,
        image::DynamicImage::ImageLuma8(_)
            | image::DynamicImage::ImageLumaA8(_)
            | image::DynamicImage::ImageRgb8(_)
            | image::DynamicImage::ImageRgba8(_)
    );
    let rgb32 = img.into_rgb32f();
    let (w, h) = (rgb32.width(), rgb32.height());
    let mut rgb: Vec<f32> = rgb32.into_raw();
    if is_8bit {
        for v in &mut rgb {
            *v = srgb_to_linear(*v);
        }
    }
    EnvImage { width: w, height: h, rgb }
}

/// Load an HDR / EXR / LDR equirectangular image; large images are box-downsampled to `max_dim`.
pub fn load_hdri(path: &str, max_dim: u32) -> Result<EnvImage, RenderError> {
    let img = image::open(path).map_err(|e| RenderError::Unsupported(format!("cannot load HDRI '{path}': {e}")))?;
    let EnvImage { width: mut w, height: mut h, rgb: mut data } = env_from_dynamic(img);
    for v in &mut data {
        if !v.is_finite() {
            *v = 0.0;
        }
        *v = v.clamp(0.0, 60000.0);
    }
    while w > max_dim || h > max_dim {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut out = vec![0.0f32; (nw * nh * 3) as usize];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..3 {
                    let mut s = 0.0;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (x * 2 + dx).min(w - 1);
                        let sy = (y * 2 + dy).min(h - 1);
                        s += data[((sy * w + sx) * 3 + c) as usize];
                    }
                    out[((y * nw + x) * 3 + c) as usize] = s * 0.25;
                }
            }
        }
        data = out;
        w = nw;
        h = nh;
    }
    Ok(EnvImage { width: w, height: h, rgb: data })
}

/// Irradiance (divided by pi) as 9 SH coefficients with the cosine-lobe convolution folded in.
pub fn compute_sh(img: &EnvImage) -> [[f32; 4]; 9] {
    // Box-average down to at most 128x64 so the projection is cheap and free of aliasing.
    let bx = (img.width / 128).max(1);
    let by = (img.height / 64).max(1);
    let (tw, th) = (img.width / bx, img.height / by);
    let mut sh = [[0.0f64; 3]; 9];
    for ty in 0..th {
        let theta = (ty as f64 + 0.5) / th as f64 * std::f64::consts::PI;
        let (sin_t, cos_t) = theta.sin_cos();
        let d_omega = (2.0 * std::f64::consts::PI / tw as f64) * (std::f64::consts::PI / th as f64) * sin_t;
        for tx in 0..tw {
            let a = ((tx as f64 + 0.5) / tw as f64 - 0.5) * 2.0 * std::f64::consts::PI;
            let (x, y, z) = (a.cos() * sin_t, cos_t, a.sin() * sin_t);
            let mut c = [0.0f64; 3];
            for yy in 0..by {
                for xx in 0..bx {
                    let px = tx * bx + xx;
                    let py = ty * by + yy;
                    let i = ((py * img.width + px) * 3) as usize;
                    for (k, ck) in c.iter_mut().enumerate() {
                        *ck += f64::from(img.rgb[i + k]);
                    }
                }
            }
            let inv = 1.0 / f64::from(bx * by);
            let basis = [
                0.282095,
                0.488603 * y,
                0.488603 * z,
                0.488603 * x,
                1.092548 * x * y,
                1.092548 * y * z,
                0.315392 * (3.0 * z * z - 1.0),
                1.092548 * x * z,
                0.546274 * (x * x - y * y),
            ];
            for (i, b) in basis.iter().enumerate() {
                for k in 0..3 {
                    sh[i][k] += c[k] * inv * b * d_omega;
                }
            }
        }
    }
    // A_l / pi: 1, 2/3, 1/4.
    let band = [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25];
    let mut out = [[0.0f32; 4]; 9];
    for i in 0..9 {
        for k in 0..3 {
            out[i][k] = (sh[i][k] * band[i]) as f32;
        }
    }
    out
}

struct IblPipelines {
    bgl: wgpu::BindGroupLayout,
    prefilter: wgpu::ComputePipeline,
    brdf: wgpu::ComputePipeline,
}

pub struct IblGpu {
    pipes: Option<IblPipelines>,
    pub sampler: wgpu::Sampler,
    pub brdf_view: Option<wgpu::TextureView>,
    brdf_tex: Option<wgpu::Texture>,
}

impl IblGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("env sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { pipes: None, sampler, brdf_view: None, brdf_tex: None }
    }

    fn ensure_pipes(&mut self, device: &wgpu::Device, pipeline_cache: Option<&wgpu::PipelineCache>) -> &IblPipelines {
        self.pipes.get_or_insert_with(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ibl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ibl.wgsl").into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ibl bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ibl layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let mk = |entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: pipeline_cache,
                })
            };
            IblPipelines { prefilter: mk("prefilter"), brdf: mk("brdf_lut"), bgl }
        })
    }

    fn bind_with(
        bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        device: &wgpu::Device,
        params: &IblParams,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ibl params"),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ibl bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(dst) },
            ],
        })
    }

    /// Build or load from disk the split-sum BRDF LUT once (needs any filterable 2D texture as a placeholder source).
    /// Returns `true` if compute pipelines were compiled on this call.
    pub fn ensure_brdf(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        placeholder: &wgpu::TextureView,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> bool {
        if self.brdf_view.is_some() {
            return false;
        }
        let cache_dir = hdri_cache_dir();
        if let Some(dir) = &cache_dir {
            if let Some(bytes) = load_cached_brdf(dir, BRDF_SIZE) {
                log::debug!("BRDF LUT cache hit");
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("brdf lut (cached)"),
                    size: wgpu::Extent3d { width: BRDF_SIZE, height: BRDF_SIZE, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(BRDF_SIZE * 8),
                        rows_per_image: Some(BRDF_SIZE),
                    },
                    wgpu::Extent3d { width: BRDF_SIZE, height: BRDF_SIZE, depth_or_array_layers: 1 },
                );
                self.brdf_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
                self.brdf_tex = Some(tex);
                return false;
            }
        }
        let compiled = self.pipes.is_none();
        let _ = self.ensure_pipes(device, pipeline_cache);
        let pipes = self.pipes.as_ref().expect("ibl pipes");
        let mut usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        if cache_dir.is_some() {
            usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("brdf lut"),
            size: wgpu::Extent3d { width: BRDF_SIZE, height: BRDF_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage,
            view_formats: &[],
        });
        let storage = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let params = IblParams { size: BRDF_SIZE, samples: 256, ..Default::default() };
        let bg = Self::bind_with(&pipes.bgl, &self.sampler, device, &params, placeholder, &storage);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("brdf lut") });
        {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("brdf lut"), timestamp_writes: None });
            pass.set_pipeline(&pipes.brdf);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(BRDF_SIZE.div_ceil(8), BRDF_SIZE.div_ceil(8), 1);
        }
        if let Some(dir) = &cache_dir {
            let unpadded = BRDF_SIZE * 8;
            let padded = unpadded.div_ceil(256) * 256;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("brdf cache readback"),
                size: u64::from(padded) * u64::from(BRDF_SIZE),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(BRDF_SIZE),
                    },
                },
                wgpu::Extent3d { width: BRDF_SIZE, height: BRDF_SIZE, depth_or_array_layers: 1 },
            );
            queue.submit([enc.finish()]);
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok().and_then(Result::ok).is_some() {
                let mapped = slice.get_mapped_range();
                let mut tight = Vec::with_capacity((unpadded * BRDF_SIZE) as usize);
                for row in 0..BRDF_SIZE {
                    let start = (row * padded) as usize;
                    tight.extend_from_slice(&mapped[start..start + unpadded as usize]);
                }
                drop(mapped);
                staging.unmap();
                save_cached_brdf(dir, BRDF_SIZE, &tight);
                log::debug!("BRDF LUT cache stored");
            }
        } else {
            queue.submit([enc.finish()]);
        }
        self.brdf_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        self.brdf_tex = Some(tex);
        compiled
    }

    /// Build or load from disk the built-in default ambient environment (`assets/defaultHDRI.png`).
    /// On a cache hit this avoids PNG decode, equirectangular mip generation, and all IBL compute shaders.
    pub fn build_default_env(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mipgen: &mut MipGen,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> (Arc<Env>, bool) {
        let key = default_env_cache_key();
        let cube_mips = mip_count(CUBE_SIZE, CUBE_SIZE) - 1;
        if let Some(dir) = hdri_cache_dir() {
            if let Some(cached) = load_cached_ibl(&dir, key, CUBE_SIZE, cube_mips) {
                log::debug!("default HDRI cache hit ({key:016x})");
                let cube = upload_cached_cube(device, queue, cube_mips, &cached.mips);
                let cube_view = cube.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::Cube),
                    ..Default::default()
                });
                return (
                    Arc::new(Env {
                        id: next_env_id(),
                        equi_view: None,
                        cube_view,
                        sh: cached.sh,
                        max_lod: (cube_mips - 1) as f32,
                        _textures: vec![cube],
                    }),
                    false,
                );
            }
        }
        let img = procedural_env();
        self.build_env_cached(device, queue, mipgen, &img, Some(key), pipeline_cache)
    }

    /// Like [`IblGpu::build_env_cached`], reusing (or populating) the on-disk prefiltered cubemap + SH9 cache when
    /// `cache_key` is provided and the cache directory is available. Returns `(env, compiled_pipelines)`.
    pub fn build_env_cached(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mipgen: &mut MipGen,
        img: &EnvImage,
        cache_key: Option<u64>,
        pipeline_cache: Option<&wgpu::PipelineCache>,
    ) -> (Arc<Env>, bool) {
        // Equirect as Rgba16Float with a full mip chain.
        let mips = mip_count(img.width, img.height);
        let equi = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env equirect"),
            size: wgpu::Extent3d { width: img.width, height: img.height, depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mut texels: Vec<u16> = Vec::with_capacity((img.width * img.height * 4) as usize);
        for px in img.rgb.chunks_exact(3) {
            texels.push(f32_to_f16(px[0]));
            texels.push(f32_to_f16(px[1]));
            texels.push(f32_to_f16(px[2]));
            texels.push(f32_to_f16(1.0));
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &equi,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(img.width * 8),
                rows_per_image: Some(img.height),
            },
            wgpu::Extent3d { width: img.width, height: img.height, depth_or_array_layers: 1 },
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("env build") });
        let mut compiled =
            mipgen.generate(device, &mut enc, &equi, wgpu::TextureFormat::Rgba16Float, mips, pipeline_cache);
        let equi_view = equi.create_view(&wgpu::TextureViewDescriptor::default());

        let cube_mips = mip_count(CUBE_SIZE, CUBE_SIZE) - 1; // down to 2x2
        let cache_dir = cache_key.and_then(|_| hdri_cache_dir());
        if let (Some(dir), Some(key)) = (&cache_dir, cache_key) {
            if let Some(cached) = load_cached_ibl(dir, key, CUBE_SIZE, cube_mips) {
                log::debug!("HDRI cache hit ({key:016x})");
                queue.submit([enc.finish()]);
                let cube = upload_cached_cube(device, queue, cube_mips, &cached.mips);
                let cube_view = cube.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::Cube),
                    ..Default::default()
                });
                return (
                    Arc::new(Env {
                        id: next_env_id(),
                        equi_view: Some(equi_view),
                        cube_view,
                        sh: cached.sh,
                        max_lod: (cube_mips - 1) as f32,
                        _textures: vec![equi, cube],
                    }),
                    compiled,
                );
            }
        }

        compiled |= self.pipes.is_none();
        let _ = self.ensure_pipes(device, pipeline_cache);
        let pipes = self.pipes.as_ref().expect("ibl pipes");
        let want_save = cache_dir.is_some() && cache_key.is_some();
        let mut cube_usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        if want_save {
            cube_usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env cube"),
            size: wgpu::Extent3d { width: CUBE_SIZE, height: CUBE_SIZE, depth_or_array_layers: 6 },
            mip_level_count: cube_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: cube_usage,
            view_formats: &[],
        });
        for m in 0..cube_mips {
            let size = (CUBE_SIZE >> m).max(1);
            let dst = cube.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: m,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(6),
                ..Default::default()
            });
            let params = IblParams {
                size,
                mip: m,
                samples: 256,
                pad: 0,
                roughness: m as f32 / (cube_mips - 1) as f32,
                src_w: img.width as f32,
                src_h: img.height as f32,
                max_src_lod: (mips - 1) as f32,
            };
            let bg = Self::bind_with(&pipes.bgl, &self.sampler, device, &params, &equi_view, &dst);
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prefilter"), timestamp_writes: None });
            pass.set_pipeline(&pipes.prefilter);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }
        let sh = compute_sh(img);
        if let (Some(dir), Some(key)) = (&cache_dir, cache_key) {
            let mut layout: Vec<(u64, u32, u32, u32)> = Vec::with_capacity(cube_mips as usize);
            let mut total = 0u64;
            for m in 0..cube_mips {
                let size = (CUBE_SIZE >> m).max(1);
                let unpadded = size * 8;
                let padded = unpadded.div_ceil(256) * 256;
                layout.push((total, size, unpadded, padded));
                total += u64::from(padded) * u64::from(size) * 6;
            }
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("env cache readback"),
                size: total,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            for (m, &(offset, size, _, padded)) in layout.iter().enumerate() {
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &cube,
                        mip_level: m as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: Some(padded),
                            rows_per_image: Some(size),
                        },
                    },
                    wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
                );
            }
            queue.submit([enc.finish()]);
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok().and_then(Result::ok).is_some() {
                let mapped = slice.get_mapped_range();
                let mut mips_data = Vec::with_capacity(layout.len());
                for &(offset, size, unpadded, padded) in &layout {
                    let mut tight = Vec::with_capacity((unpadded * size * 6) as usize);
                    for row in 0..(size * 6) {
                        let start = offset as usize + (row * padded) as usize;
                        tight.extend_from_slice(&mapped[start..start + unpadded as usize]);
                    }
                    mips_data.push(tight);
                }
                drop(mapped);
                staging.unmap();
                save_cached_ibl(dir, key, CUBE_SIZE, &sh, &mips_data);
                log::debug!("HDRI cache stored ({key:016x})");
            }
        } else {
            queue.submit([enc.finish()]);
        }
        let cube_view = cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        (
            Arc::new(Env {
                id: next_env_id(),
                equi_view: Some(equi_view),
                cube_view,
                sh,
                max_lod: (cube_mips - 1) as f32,
                _textures: vec![equi, cube],
            }),
            compiled,
        )
    }
}

fn upload_cached_cube(device: &wgpu::Device, queue: &wgpu::Queue, cube_mips: u32, mips: &[Vec<u8>]) -> wgpu::Texture {
    let cube = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("env cube (cached)"),
        size: wgpu::Extent3d { width: CUBE_SIZE, height: CUBE_SIZE, depth_or_array_layers: 6 },
        mip_level_count: cube_mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (m, bytes) in mips.iter().enumerate() {
        let size = (CUBE_SIZE >> m).max(1);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &cube,
                mip_level: m as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 8), rows_per_image: Some(size) },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        );
    }
    cube
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_of_constant_environment_is_constant() {
        let img = EnvImage { width: 64, height: 32, rgb: vec![0.5; 64 * 32 * 3] };
        let sh = compute_sh(&img);
        // Irradiance / pi of a constant radiance L equals L; evaluate at an arbitrary normal.
        let v = sh[0][0] * 0.282095;
        assert!((v - 0.5).abs() < 0.01, "{v}");
        for c in sh.iter().skip(1) {
            assert!(c[0].abs() < 0.01);
        }
    }

    #[test]
    fn procedural_env_is_brighter_above_than_below() {
        let e = procedural_env();
        let top = e.rgb[1];
        let bottom = e.rgb[(e.width * (e.height - 1) * 3 + 1) as usize];
        assert!(top > bottom);
    }

    #[test]
    fn hdri_cache_roundtrip_and_corruption_recovery() {
        let dir = std::env::temp_dir().join(format!("igv_hdri_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cube_size = 4u32;
        let cube_mips = mip_count(cube_size, cube_size);
        let sizes = expected_mip_bytes(cube_size, cube_mips);
        let sh = [[0.25, 0.5, 0.75, 1.0]; 9];
        let mips: Vec<Vec<u8>> =
            sizes.iter().enumerate().map(|(i, &len)| vec![(i as u8).wrapping_mul(17).wrapping_add(3); len]).collect();
        let key = 0x1234_5678_9abc_def0u64;
        assert!(load_cached_ibl(&dir, key, cube_size, cube_mips).is_none());
        save_cached_ibl(&dir, key, cube_size, &sh, &mips);
        let loaded = load_cached_ibl(&dir, key, cube_size, cube_mips).expect("cache hit");
        assert_eq!(loaded.sh, sh);
        assert_eq!(loaded.mips, mips);
        // Mismatched cube size misses.
        assert!(load_cached_ibl(&dir, key, cube_size * 2, cube_mips + 1).is_none());
        // Corrupt file is rejected and overwritten on subsequent save (including on Windows).
        let dst = dir.join(format!("{key:016x}.igvhdri"));
        std::fs::write(&dst, b"corrupt").unwrap();
        assert!(load_cached_ibl(&dir, key, cube_size, cube_mips).is_none());
        save_cached_ibl(&dir, key, cube_size, &sh, &mips);
        assert!(load_cached_ibl(&dir, key, cube_size, cube_mips).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn brdf_cache_roundtrip_and_corruption_recovery() {
        let dir = std::env::temp_dir().join(format!("igv_brdf_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let size = 4u32;
        let bytes = vec![0x5Au8; (size * size * 8) as usize];
        assert!(load_cached_brdf(&dir, size).is_none());
        save_cached_brdf(&dir, size, &bytes);
        assert_eq!(load_cached_brdf(&dir, size).as_deref(), Some(bytes.as_slice()));
        assert!(load_cached_brdf(&dir, size * 2).is_none());
        let dst = dir.join(format!("brdf_lut_{size}_v1.igvbrdf"));
        std::fs::write(&dst, b"corrupt").unwrap();
        assert!(load_cached_brdf(&dir, size).is_none());
        save_cached_brdf(&dir, size, &bytes);
        assert!(load_cached_brdf(&dir, size).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
