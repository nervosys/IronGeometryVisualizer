//! Image-based lighting: HDRI loading, GGX prefiltered specular cubemap, SH9 irradiance, BRDF LUT.

use crate::gpu_types::{IblParams, f32_to_f16};
use crate::mipmap::{MipGen, mip_count};
use igv_scene::RenderError;
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub const CUBE_SIZE: u32 = 256;
pub const BRDF_SIZE: u32 = 128;

/// A decoded equirectangular environment (linear RGB, f32, top row first).
pub struct EnvImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<f32>,
}

/// A processed environment ready for shading.
pub struct Env {
    pub equi_view: wgpu::TextureView,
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

pub struct IblGpu {
    bgl: wgpu::BindGroupLayout,
    prefilter: wgpu::ComputePipeline,
    brdf: wgpu::ComputePipeline,
    pub sampler: wgpu::Sampler,
    pub brdf_view: Option<wgpu::TextureView>,
    brdf_tex: Option<wgpu::Texture>,
}

impl IblGpu {
    pub fn new(device: &wgpu::Device) -> Self {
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
                cache: None,
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("env sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { prefilter: mk("prefilter"), brdf: mk("brdf_lut"), bgl, sampler, brdf_view: None, brdf_tex: None }
    }

    fn bind(
        &self,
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
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(dst) },
            ],
        })
    }

    /// Build the split-sum BRDF LUT once (needs any filterable 2D texture as a placeholder source).
    pub fn ensure_brdf(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, placeholder: &wgpu::TextureView) {
        if self.brdf_view.is_some() {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("brdf lut"),
            size: wgpu::Extent3d { width: BRDF_SIZE, height: BRDF_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let storage = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let params = IblParams { size: BRDF_SIZE, samples: 256, ..Default::default() };
        let bg = self.bind(device, &params, placeholder, &storage);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("brdf lut") });
        {
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("brdf lut"), timestamp_writes: None });
            pass.set_pipeline(&self.brdf);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(BRDF_SIZE.div_ceil(8), BRDF_SIZE.div_ceil(8), 1);
        }
        queue.submit([enc.finish()]);
        self.brdf_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        self.brdf_tex = Some(tex);
    }

    /// Upload an equirectangular image and precompute the specular cubemap and SH9 irradiance.
    pub fn build_env(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mipgen: &mut MipGen,
        img: &EnvImage,
    ) -> Arc<Env> {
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
        mipgen.generate(device, &mut enc, &equi, wgpu::TextureFormat::Rgba16Float, mips);
        let equi_view = equi.create_view(&wgpu::TextureViewDescriptor::default());

        let cube_mips = mip_count(CUBE_SIZE, CUBE_SIZE) - 1; // down to 2x2
        let cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("env cube"),
            size: wgpu::Extent3d { width: CUBE_SIZE, height: CUBE_SIZE, depth_or_array_layers: 6 },
            mip_level_count: cube_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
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
            let bg = self.bind(device, &params, &equi_view, &dst);
            let mut pass = enc
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prefilter"), timestamp_writes: None });
            pass.set_pipeline(&self.prefilter);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
        }
        queue.submit([enc.finish()]);
        let cube_view = cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        Arc::new(Env {
            equi_view,
            cube_view,
            sh: compute_sh(img),
            max_lod: (cube_mips - 1) as f32,
            _textures: vec![equi, cube],
        })
    }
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
}
