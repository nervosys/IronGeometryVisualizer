//! Direct volume rendering (F3D `--volume`) of the scene's tetrahedral volumes.
//!
//! The colouring field is resampled on the CPU onto a regular grid ([`igv_scene::volume_render`]) and uploaded as a
//! 3D texture, cached on the volumes' content, the array, the component and the resolution, so camera moves and
//! colour range or transfer function edits do not resample. A fullscreen pass marches the texture front to back
//! (`shaders/volume.wgsl`), clamped to the opaque depth; with translucent meshes in the frame it writes into the
//! weighted blended OIT targets instead of the HDR target.

use crate::colormap;
use crate::pipelines::{HDR_FORMAT, Layouts, OIT_ACCUM_FORMAT, OIT_REVEAL_FORMAT};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3};
use igv_scene::volume_render::{self, OPACITY_TABLE_SIZE};
use igv_scene::{Aabb, ImageVolume, Scene, VolumeMesh};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// Upper bound on samples per ray; the step grows when a ray would need more.
const MAX_STEPS: f64 = 2048.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct VolumeUniform {
    pub tex_from_view: [[f32; 4]; 4],
    pub dims: [f32; 4],
    pub range: [f32; 4],
    pub params: [f32; 4],
    pub opacity: [[f32; 4]; OPACITY_TABLE_SIZE / 4],
}

/// Pure-CPU volume resampling work that can run on a worker thread and be installed on the GPU later via
/// [`WgpuRenderer::install_volume_grid`](crate::WgpuRenderer::install_volume_grid).
pub struct VolumeResampleRequest {
    key: u64,
    volumes: Vec<Arc<VolumeMesh>>,
    image_volumes: Vec<Arc<ImageVolume>>,
    name: String,
    by_cells: bool,
    comp: Option<u32>,
    resolution: u32,
}

impl VolumeResampleRequest {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        key: u64,
        volumes: Vec<Arc<VolumeMesh>>,
        image_volumes: Vec<Arc<ImageVolume>>,
        name: String,
        by_cells: bool,
        comp: Option<u32>,
        resolution: u32,
    ) -> Self {
        Self { key, volumes, image_volumes, name, by_cells, comp, resolution }
    }

    /// Cache key identifying this volume geometry, array, component and resolution.
    pub fn key(&self) -> u64 {
        self.key
    }

    /// Execute the CPU resampling (or direct regular image-volume grid extraction) and `Rg16Float` texel packing off
    /// the render thread.
    pub fn run(self) -> PreparedVolumeGrid {
        let t0 = Instant::now();
        let (grid, direct_image) = if let Some(g) =
            volume_render::image_volume_grid(&self.image_volumes, &self.name, self.by_cells, self.comp, self.resolution)
        {
            (g, true)
        } else if let Some(g) =
            volume_render::resample_volumes(&self.volumes, &self.name, self.by_cells, self.comp, self.resolution)
        {
            (g, false)
        } else {
            return PreparedVolumeGrid { key: self.key, data: None };
        };
        let resample_ms = t0.elapsed().as_secs_f64() * 1e3;
        log::debug!(
            "volume rendering: '{}' {} {}x{}x{} nodes ({} filled) in {resample_ms:.1} ms",
            self.name,
            if direct_image { "direct image grid" } else { "resampled onto" },
            grid.dims[0],
            grid.dims[1],
            grid.dims[2],
            grid.filled()
        );
        if std::env::var_os("IGV_TIMING").is_some() {
            eprintln!("igv timing: volume {} {resample_ms:.1} ms", if direct_image { "grid" } else { "resample" });
        }
        let array_range =
            volume_render::volume_range_all(&self.volumes, &self.image_volumes, &self.name, self.by_cells, self.comp);
        let data_range = grid.range.unwrap_or((0.0, 1.0));
        let texels = grid.range.map(|(lo, hi)| {
            let span = if hi > lo { hi - lo } else { 1.0 };
            let mut out: Vec<u16> = Vec::with_capacity(grid.values.len() * 2);
            for &v in &grid.values {
                if v.is_finite() {
                    out.push(crate::gpu_types::f32_to_f16((v - lo) / span));
                    out.push(crate::gpu_types::f32_to_f16(1.0));
                } else {
                    out.extend([0, 0]);
                }
            }
            out
        });
        PreparedVolumeGrid {
            key: self.key,
            data: Some(PreparedGridData {
                dims: grid.dims,
                bounds: grid.bounds(),
                data_range,
                array_range,
                direct_image,
                texels,
            }),
        }
    }
}

/// CPU-resampled volume grid and pre-packed `Rg16Float` texels ready for GPU upload.
pub struct PreparedVolumeGrid {
    key: u64,
    data: Option<PreparedGridData>,
}

impl PreparedVolumeGrid {
    /// Cache key matching the originating [`VolumeResampleRequest::key`].
    pub fn key(&self) -> u64 {
        self.key
    }
}

struct PreparedGridData {
    dims: [u32; 3],
    bounds: Aabb,
    data_range: (f32, f32),
    array_range: Option<(f32, f32)>,
    direct_image: bool,
    texels: Option<Vec<u16>>,
}

/// The resampled (or directly uploaded) grid of the current array, resident on the GPU.
pub(crate) struct GridGpu {
    key: u64,
    /// False when the cached resample found no volume carrying the array (prevents repeat worker spawns).
    has_array: bool,
    /// `None` when the grid has no filled node (nothing to draw).
    view: Option<wgpu::TextureView>,
    pub dims: [u32; 3],
    pub bounds: Aabb,
    /// Range of the resampled values (the texture holds them normalised to it).
    pub data_range: (f32, f32),
    /// Range of the array itself over the volumes (the automatic colouring range).
    pub array_range: Option<(f32, f32)>,
    /// True when backed by a regular [`ImageVolume`] rather than tetrahedral resampling.
    pub direct_image: bool,
}

pub(crate) struct VolumeRenderer {
    layout: wgpu::BindGroupLayout,
    direct: Option<wgpu::RenderPipeline>,
    oit: Option<wgpu::RenderPipeline>,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    grid: Option<GridGpu>,
    /// Opacity map files by `path|mtime`: the map, or why it could not be read.
    opacity_files: HashMap<String, Result<Vec<f32>, String>>,
}

/// Content key of the volumes and the selected field: pointers, sizes and sparse samples of the values, so a new
/// snapshot or a recomputed array resamples while visibility changes and camera moves do not.
pub(crate) fn grid_key(
    volumes: &[Arc<VolumeMesh>],
    image_volumes: &[Arc<ImageVolume>],
    name: &str,
    by_cells: bool,
    comp: Option<u32>,
    res: u32,
) -> u64 {
    let mut bytes: Vec<u8> = Vec::new();
    for v in volumes {
        bytes.extend((Arc::as_ptr(v) as usize as u64).to_le_bytes());
        bytes.extend((v.positions.as_ptr() as usize as u64).to_le_bytes());
        bytes.extend((v.positions.len() as u64).to_le_bytes());
        bytes.extend((v.tets.len() as u64).to_le_bytes());
        for o in v.origin {
            bytes.extend(o.to_le_bytes());
        }
        for a in v.scalars.iter().filter(|a| a.name == name) {
            bytes.extend((a.values.as_ptr() as usize as u64).to_le_bytes());
            bytes.extend((a.values.len() as u64).to_le_bytes());
            let step = (a.values.len() / 32).max(1);
            for x in a.values.iter().step_by(step) {
                bytes.extend(x.to_bits().to_le_bytes());
            }
        }
    }
    for v in image_volumes {
        bytes.extend((Arc::as_ptr(v) as usize as u64).to_le_bytes());
        for d in v.dims {
            bytes.extend(d.to_le_bytes());
        }
        for o in v.origin.into_iter().chain(v.spacing) {
            bytes.extend(o.to_le_bytes());
        }
        for a in v.scalars.iter().filter(|a| a.name == name) {
            bytes.extend((a.values.as_ptr() as usize as u64).to_le_bytes());
            bytes.extend((a.values.len() as u64).to_le_bytes());
            let step = (a.values.len() / 32).max(1);
            for x in a.values.iter().step_by(step) {
                bytes.extend(x.to_bits().to_le_bytes());
            }
        }
    }
    bytes.extend(name.as_bytes());
    bytes.push(u8::from(by_cells));
    bytes.extend(comp.unwrap_or(u32::MAX).to_le_bytes());
    bytes.extend(res.to_le_bytes());
    igv_scene::fnv1a(&bytes)
}

impl VolumeRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::ShaderStages as S;
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volume"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<VolumeUniform>() as u64),
                    },
                ),
                entry(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                ),
                entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(
                    3,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(
                    4,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volume uniform"),
            size: std::mem::size_of::<VolumeUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("volume sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { layout, direct: None, oit: None, uniform, sampler, grid: None, opacity_files: HashMap::new() }
    }

    /// Whether the grid for `key` is already cached (including negative caches when no volume carries the array).
    pub fn has_grid(&self, key: u64) -> bool {
        self.grid.as_ref().is_some_and(|g| g.key == key)
    }

    /// Upload a CPU-prepared grid onto the GPU and install it as the current cached volume grid.
    pub fn install_grid(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, prepared: PreparedVolumeGrid) {
        let Some(data) = prepared.data else {
            self.grid = Some(GridGpu {
                key: prepared.key,
                has_array: false,
                view: None,
                dims: [0; 3],
                bounds: Aabb::default(),
                data_range: (0.0, 1.0),
                array_range: None,
                direct_image: false,
            });
            return;
        };
        let view = data.texels.map(|texels| {
            let tex = device.create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("volume grid"),
                    size: wgpu::Extent3d {
                        width: data.dims[0],
                        height: data.dims[1],
                        depth_or_array_layers: data.dims[2],
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rg16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&texels),
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        });
        self.grid = Some(GridGpu {
            key: prepared.key,
            has_array: true,
            view,
            dims: data.dims,
            bounds: data.bounds,
            data_range: data.data_range,
            array_range: data.array_range,
            direct_image: data.direct_image,
        });
    }

    /// Resample the field (unless cached) and keep it on the GPU. `None` when no volume carries the array or the
    /// volumes enclose no space.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        name: &str,
        by_cells: bool,
        comp: Option<u32>,
        resolution: u32,
    ) -> Option<&GridGpu> {
        let res = resolution.clamp(volume_render::MIN_RESOLUTION, volume_render::MAX_RESOLUTION);
        let key = grid_key(&scene.volumes, &scene.image_volumes, name, by_cells, comp, res);
        if !self.has_grid(key) {
            self.grid = None;
            let req = VolumeResampleRequest::new(
                key,
                scene.volumes.clone(),
                scene.image_volumes.clone(),
                name.to_string(),
                by_cells,
                comp,
                res,
            );
            let prepared = req.run();
            self.install_grid(device, queue, prepared);
        }
        self.grid.as_ref().filter(|g| g.has_array)
    }

    /// The grid of the last [`Self::prepare`], when it has something to draw.
    pub fn drawable(&self) -> Option<&GridGpu> {
        self.grid.as_ref().filter(|g| g.view.is_some())
    }

    /// The opacity map for the frame: the file's (cached by path and modification time) when one is given and
    /// readable, else the option's. Unreadable files are logged once and noted in `approx`.
    pub fn opacity_map(&mut self, map: &[f32], file: Option<&str>, approx: &mut Vec<String>) -> Vec<f32> {
        let Some(file) = file.map(str::trim).filter(|f| !f.is_empty()) else { return map.to_vec() };
        let path = colormap::find_file(file);
        let mtime = path.as_ref().and_then(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
        let key = format!("{file}|{mtime:?}");
        let entry = self.opacity_files.entry(key).or_insert_with(|| {
            let r = match &path {
                Some(p) => colormap::opacity_file(p),
                None => Err(format!("opacity map file '{file}' not found")),
            };
            if let Err(e) = &r {
                log::error!("Cannot read the opacity map {file}: {e}");
            }
            r
        });
        match entry {
            Ok(m) => m.clone(),
            Err(e) => {
                approx.push(format!("opacity map file not usable ({e}); the opacity map option was used"));
                map.to_vec()
            }
        }
    }

    /// Fill the uniform for this frame. `color_range` is the colouring range, `unit` the opacity unit distance in
    /// world units (`None`: a quarter of the grid diagonal).
    pub fn write_uniform(
        &self,
        queue: &wgpu::Queue,
        view: &DMat4,
        color_range: (f32, f32),
        opacity: &[f32],
        unit: Option<f32>,
    ) -> Option<f64> {
        let g = self.drawable()?;
        let lo = DVec3::from(g.bounds.min);
        let ext = DVec3::from(g.bounds.max) - lo;
        let tex_from_world = DMat4::from_scale(ext.recip()) * DMat4::from_translation(-lo);
        let tex_from_view = tex_from_world * view.inverse();
        let spacing: [f64; 3] = std::array::from_fn(|a| ext[a] / f64::from(g.dims[a] - 1));
        let diag = ext.length();
        let mut step = 0.5 * spacing.iter().copied().fold(f64::INFINITY, f64::min);
        step = step.max(diag / MAX_STEPS);
        let unit = unit.map(f64::from).filter(|u| u.is_finite() && *u > 0.0).unwrap_or(diag * 0.25);
        let mut table = [[0.0f32; 4]; OPACITY_TABLE_SIZE / 4];
        for (i, o) in opacity.iter().take(OPACITY_TABLE_SIZE).enumerate() {
            table[i / 4][i % 4] = *o;
        }
        let u = VolumeUniform {
            tex_from_view: crate::gpu_types::mat4_to_f32(&tex_from_view),
            dims: [g.dims[0] as f32, g.dims[1] as f32, g.dims[2] as f32, step as f32],
            range: [g.data_range.0, g.data_range.1, color_range.0, color_range.1],
            params: [unit as f32, (diag / step).ceil().min(MAX_STEPS) as f32 + 2.0, 0.0, 0.0],
            opacity: table,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        Some(step)
    }

    pub fn ensure_pipeline(&mut self, device: &wgpu::Device, layouts: &Layouts, oit: bool) {
        let slot = if oit { &mut self.oit } else { &mut self.direct };
        if slot.is_some() {
            return;
        }
        let src = [include_str!("shaders/common.wgsl"), include_str!("shaders/volume.wgsl")].join("\n");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let lay = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("volume layout"),
            bind_group_layouts: &[&layouts.frame, &self.layout],
            push_constant_ranges: &[],
        });
        let premult_over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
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
        let direct_targets = [Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState { color: premult_over, alpha: premult_over }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let oit_targets = [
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
        ];
        let p = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if oit { "volume oit" } else { "volume" }),
            layout: Some(&lay),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_volume"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if oit { "fs_volume_oit" } else { "fs_volume" }),
                compilation_options: Default::default(),
                targets: if oit { &oit_targets } else { &direct_targets },
            }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        *slot = Some(p);
    }

    /// Bind group of the volume pass, or `None` without a drawable grid.
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        depth: &wgpu::TextureView,
        lut: &wgpu::TextureView,
    ) -> Option<wgpu::BindGroup> {
        let view = self.drawable()?.view.as_ref()?;
        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(lut) },
            ],
        }))
    }

    /// Draw the volume into the bound pass (HDR target, or the OIT targets with `oit`).
    pub fn encode(&self, pass: &mut wgpu::RenderPass<'_>, frame_bg: &wgpu::BindGroup, bg: &wgpu::BindGroup, oit: bool) {
        let Some(p) = (if oit { self.oit.as_ref() } else { self.direct.as_ref() }) else { return };
        pass.set_pipeline(p);
        pass.set_bind_group(0, frame_bg, &[0]);
        pass.set_bind_group(1, bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_matches_the_wgsl_layout() {
        // mat4 + 3 vec4 + 64 vec4.
        assert_eq!(std::mem::size_of::<VolumeUniform>(), 64 + 48 + 1024);
    }

    #[test]
    fn grid_key_tracks_content_and_selection() {
        let mut v = VolumeMesh {
            positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            tets: vec![[0, 1, 2, 3]],
            ..Default::default()
        };
        v.scalars.push(igv_scene::ScalarArray {
            name: "f".into(),
            location: igv_scene::ScalarLocation::Point,
            components: 1,
            values: vec![0.0, 1.0, 2.0, 3.0],
            units: None,
        });
        let a = vec![Arc::new(v.clone())];
        let k = grid_key(&a, &[], "f", false, None, 64);
        assert_eq!(k, grid_key(&a, &[], "f", false, None, 64), "stable");
        assert_ne!(k, grid_key(&a, &[], "f", true, None, 64));
        assert_ne!(k, grid_key(&a, &[], "f", false, Some(0), 64));
        assert_ne!(k, grid_key(&a, &[], "f", false, None, 65));
        assert_ne!(k, grid_key(&a, &[], "g", false, None, 64));
        assert_ne!(k, grid_key(&[Arc::new(v)], &[], "f", false, None, 64), "another snapshot");
    }
}
