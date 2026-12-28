//! Motion blur, rolling shutter and the look of a phone's camera on a finished frame (`shaders/lens.wgsl`). Only frames
//! that ask for it have the pass, and only then do splats record how far away they are.

use crate::pipelines::{DEPTH_FORMAT, HDR_FORMAT};
use glam::{DMat4, DVec3};
use igv_scene::{Camera, Projection, RenderOptions};
use std::collections::HashMap;
use wgpu::TextureFormat as F;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    back: [[f32; 4]; 4],
    half_exposure_readout: [f32; 4],
    depth_lens_seed: [f32; 4],
    flags: [u32; 4],
}

/// Whether a frame gets the pass.
pub(crate) fn wanted(options: &RenderOptions) -> bool {
    options.lens > 0.0 || moving(options)
}

/// Whether the frame needs distances.
pub(crate) fn moving(options: &RenderOptions) -> bool {
    options.motion.is_some_and(|m| m.exposure > 0.0 || m.readout > 0.0)
}

/// Takes a view-space ray and 1 / distance to clip space as it was at `from`.
fn back(now: &Camera, from: &Camera, aspect: f64) -> DMat4 {
    let proj = from.proj(aspect, 0.1, 10.0);
    // Its depth is not used; x, y and w do not depend on the planes.
    proj * from.view() * now.view().inverse()
}

struct Source {
    size: (u32, u32),
    format: F,
    /// What the frame is drawn to, and the same without conversion from sRGB.
    target: wgpu::TextureView,
    raw: wgpu::TextureView,
    glow: wgpu::TextureView,
    around: wgpu::TextureView,
}

pub(crate) struct Lens {
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    pipelines: HashMap<(&'static str, F), wgpu::RenderPipeline>,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// Stands in for what a pass does not have or need.
    none: wgpu::TextureView,
    source: Option<Source>,
}

impl Lens {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let float = |filterable| texture(wgpu::TextureSampleType::Float { filterable });
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lens"),
            entries: &[
                entry(0, uniform),
                entry(1, float(true)),
                entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(3, texture(wgpu::TextureSampleType::Depth)),
                entry(4, float(false)),
                entry(5, float(true)),
                entry(6, float(true)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lens"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lens"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lens.wgsl").into()),
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lens"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lens"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let none = texture_of(device, "no splats", (1, 1), HDR_FORMAT, &[]).create_view(&Default::default());
        let pipelines = HashMap::new();
        Self { layout, pipeline_layout, module, pipelines, params, sampler, none, source: None }
    }

    /// What the frame is to be drawn to instead of its target.
    pub fn target(&mut self, device: &wgpu::Device, size: (u32, u32), format: F) -> wgpu::TextureView {
        if self.source.as_ref().is_none_or(|s| s.size != size || s.format != format) {
            let raw = format.remove_srgb_suffix();
            let tex = texture_of(device, "before the lens", size, format, &[raw]);
            let small = (size.0.div_ceil(8), size.1.div_ceil(8));
            self.source = Some(Source {
                size,
                format,
                target: tex.create_view(&Default::default()),
                raw: tex.create_view(&wgpu::TextureViewDescriptor { format: Some(raw), ..Default::default() }),
                glow: texture_of(device, "glow", small, HDR_FORMAT, &[]).create_view(&Default::default()),
                around: texture_of(device, "nearest around", small, HDR_FORMAT, &[]).create_view(&Default::default()),
            });
        }
        self.source.as_ref().expect("made above").target.clone()
    }

    fn pipeline(&mut self, device: &wgpu::Device, entry: &'static str, format: F) -> wgpu::RenderPipeline {
        let (layout, module) = (&self.pipeline_layout, &self.module);
        let make = || {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("lens"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_lens"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        self.pipelines.entry((entry, format)).or_insert_with(make).clone()
    }

    /// Draw the picture in [`Self::target`] to `to`. `planes` are the near and far plane, `far` the distances of the
    /// splats, if there are any.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera: &Camera,
        options: &RenderOptions,
        proj: &DMat4,
        depth: &wgpu::TextureView,
        far: Option<&wgpu::TextureView>,
        to: &wgpu::TextureView,
        opaque: bool,
    ) {
        let Some((size, format)) = self.source.as_ref().map(|s| (s.size, s.format)) else { return };
        let aspect = f64::from(size.0) / f64::from(size.1.max(1));
        // Parallel rays move alike at every distance; that case is left sharp.
        let motion = options.motion.filter(|_| matches!(camera.projection, Projection::Perspective { .. }));
        let (turn, exposure, readout) =
            motion.map_or((DMat4::IDENTITY, 0.0, 0.0), |m| (back(camera, &m.from, aspect), m.exposure, m.readout));
        let half = match camera.projection {
            Projection::Perspective { fov_y_deg } => (fov_y_deg.to_radians() * 0.5).tan(),
            Projection::Orthographic { .. } => 1.0,
        };
        // Depth at two distances gives the line from depth to 1 / distance.
        let depth_at = |d: f64| {
            let c = *proj * DVec3::new(0.0, 0.0, -d).extend(1.0);
            c.z / c.w
        };
        let slope = 0.5 / (depth_at(1.0) - depth_at(2.0));
        // Grain that is new in every frame of a walk, and the same whenever a frame is drawn again.
        let e = camera.eye;
        let seed = e.iter().chain(&camera.target).fold(0u32, |h, v| {
            let b = v.to_bits();
            (h ^ b as u32 ^ (b >> 32) as u32).wrapping_mul(0x9E37_79B1).rotate_left(13)
        });
        let params = Params {
            back: turn.as_mat4().to_cols_array_2d(),
            half_exposure_readout: [(half * aspect) as f32, half as f32, exposure, readout],
            depth_lens_seed: [
                slope as f32,
                (1.0 - slope * depth_at(1.0)) as f32,
                options.lens.clamp(0.0, 1.0),
                (seed >> 22) as f32 / 1024.0,
            ],
            flags: [u32::from(format.is_srgb()), u32::from(opaque), u32::from(far.is_some()), 0],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let (moves, shines) = (exposure + readout > 0.0, options.lens > 0.0);
        let passes = [("fs_around", HDR_FORMAT, moves), ("fs_glow", HDR_FORMAT, shines), ("fs_lens", format, true)];
        let passes = passes.map(|(name, f, on)| (name, on.then(|| self.pipeline(device, name, f))));
        let Some(source) = &self.source else { return };
        for (name, pipeline) in passes {
            let Some(pipeline) = pipeline else { continue };
            let last = name == "fs_lens";
            let small = |v, on| if last && on { v } else { &self.none };
            let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lens"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                    view(1, &source.raw),
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    view(3, depth),
                    view(4, far.unwrap_or(&self.none)),
                    view(5, small(&source.glow, shines)),
                    view(6, small(&source.around, moves)),
                ],
            });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lens"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: match name {
                        "fs_around" => &source.around,
                        "fs_glow" => &source.glow,
                        _ => to,
                    },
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
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

fn texture_of(device: &wgpu::Device, label: &str, size: (u32, u32), format: F, views: &[F]) -> wgpu::Texture {
    debug_assert_ne!(format, DEPTH_FORMAT);
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec4;

    #[test]
    fn a_point_is_traced_back_to_where_it_was() {
        let now = Camera { eye: [0.0, 0.0, 5.0], target: [0.0; 3], ..Default::default() };
        let from = Camera { eye: [1.0, 0.0, 5.0], target: [1.0, 0.0, 0.0], ..now };
        // The origin is straight ahead, 5 away; from a unit to the right it was to the left of the middle.
        let was = back(&now, &from, 1.0) * DVec4::new(0.0, 0.0, -1.0, 1.0 / 5.0);
        let direct = from.proj(1.0, 0.1, 10.0) * from.view() * DVec4::new(0.0, 0.0, 0.0, 1.0);
        assert!((was.x / was.w - direct.x / direct.w).abs() < 1e-12 && was.x < 0.0);
        // Something endlessly far away does not move when the camera only shifts.
        let far = back(&now, &from, 1.0) * DVec4::new(0.0, 0.0, -1.0, 0.0);
        assert!(far.x.abs() < 1e-12);
    }
}
