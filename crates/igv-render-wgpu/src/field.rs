//! Neural radiance fields: a full-screen pass marches the rays and runs the field's networks in the fragment shader
//! (`shaders/field.wgsl`), stopping at the opaque depth. The result lies in a layer of display values and is laid over
//! the frame the way splats are.

use crate::pipelines::{HDR_FORMAT, Layouts};
use bytemuck::{Pod, Zeroable};
use glam::DMat4;
use igv_scene::{Layer, RadianceField};
use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Arc, Weak};
use wgpu::util::DeviceExt;

/// Smallest step: the unit cube's diagonal in 1024 steps.
const MIN_STEP: f32 = 1.732_050_8 / 1024.0;
/// Rows of the picture in one draw.
const BAND: u32 = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    from_view: [[f32; 4]; 4],
    origin: [f32; 4],
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    steps: [f32; 4],
}

struct FieldGpu {
    /// See `SetGpu::source`: the data is shared and does not change, and its address stays taken while this is held.
    source: Weak<RadianceField>,
    pipeline: wgpu::RenderPipeline,
    grid: wgpu::Buffer,
    weights: wgpu::Buffer,
    occupancy: wgpu::Buffer,
}

struct Target {
    size: (u32, u32),
    /// Pixels per sample, along each side.
    scale: u32,
    layer: wgpu::TextureView,
    under: wgpu::Texture,
    bg: wgpu::BindGroup,
}

/// One field to draw this frame.
pub(crate) struct Draw {
    key: usize,
    uniform: Uniform,
    /// View-space depth of its middle; the farthest is drawn first.
    z: f64,
}

pub(crate) struct FieldRenderer {
    layout: wgpu::BindGroupLayout,
    composite: Option<wgpu::RenderPipeline>,
    fields: HashMap<usize, FieldGpu>,
    target: Option<Target>,
    /// Pixels per sample to draw with. More than 1 only in a window, while the view moves.
    pub scale: u32,
}

fn key_of(f: &Arc<RadianceField>) -> usize {
    Arc::as_ptr(f) as usize
}

/// A network as WGSL: takes and returns arrays of `vec4`, and reads its weights from `first` on. Returns the next free
/// place among the weights.
///
/// Outputs are looped over and inputs written out. Measured on an RTX 3090 Ti, writing out both takes the driver ten
/// seconds to compile and runs half as fast (the layers no longer fit the registers); so does a uniform buffer.
fn network(out: &mut String, name: &str, layers: &[Layer], result: &str, first: u32) -> u32 {
    let _ = writeln!(out, "fn {name}(x: array<vec4<f32>, {}>) -> {result} {{", layers[0].inputs / 4);
    let mut at = first;
    for (l, layer) in layers.iter().enumerate() {
        let (from, last) = (layer.inputs / 4, l + 1 == layers.len());
        // A colour is made by the first row alone.
        let rows = if last && result == "vec3<f32>" { 1 } else { layer.outputs / 4 };
        let input = if l == 0 { "x".into() } else { format!("h{}", l - 1) };
        let sum: Vec<String> = (0..from).map(|i| format!("weights[w + {i}u] * {input}[{i}]")).collect();
        let sum = sum.join(" + ");
        let sum = if last { sum } else { format!("max({sum}, vec4<f32>(0.0))") };
        let _ = writeln!(out, "    var h{l}: array<vec4<f32>, {rows}>;");
        let _ =
            writeln!(out, "    for (var j = 0u; j < {rows}u; j++) {{ let w = {at}u + j * {from}u; h{l}[j] = {sum}; }}");
        at += from * layer.outputs / 4;
    }
    let part = if result == "vec3<f32>" { "[0].xyz" } else { "" };
    let _ = writeln!(out, "    return h{}{part};\n}}", layers.len() - 1);
    at
}

/// The part of the shader made for this field.
fn describe(f: &RadianceField) -> String {
    let mut s = format!(
        "const LEVELS = {}u;\nconst WIDTH = {}u;\nconst INPUTS = {};\nconst GRIDS = {}u;\n",
        f.levels.len(),
        f.width,
        f.density[0].inputs / 4,
        f.cascades() + 1
    );
    // First entry, entries, vertices along an edge (0: hashed), and the bits of the scale.
    let row = |l: &igv_scene::FieldLevel| {
        format!("vec4<u32>({}u, {}u, {}u, {}u)", l.offset, l.len, l.dense, l.scale.to_bits())
    };
    let rows: Vec<String> = f.levels.iter().map(row).collect();
    let _ = writeln!(s, "var<private> LEVEL: array<vec4<u32>, {}> = array({});", rows.len(), rows.join(", "));
    let next = network(&mut s, "density_net", &f.density, "array<vec4<f32>, 4>", 0);
    network(&mut s, "color_net", &f.color, "vec3<f32>", next);
    s
}

/// The weights as 4x4 blocks, column by column.
fn blocks(layers: &[Layer]) -> Vec<f32> {
    let mut out = Vec::new();
    for l in layers {
        let (from, to) = (l.inputs as usize, l.outputs as usize);
        for j in (0..to).step_by(4) {
            for i in (0..from).step_by(4) {
                out.extend((0..16).map(|k| l.weights[(j + k % 4) * from + i + k / 4]));
            }
        }
    }
    out
}

impl FieldRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let storage = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("field"),
            entries: &[
                entry(0, buffer(wgpu::BufferBindingType::Uniform)),
                entry(1, storage),
                entry(2, storage),
                entry(3, storage),
                entry(
                    4,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        Self { layout, composite: None, fields: HashMap::new(), target: None, scale: 1 }
    }

    /// Whether any field is loaded.
    pub fn any(&self) -> bool {
        !self.fields.is_empty()
    }

    /// Let go of fields whose data is gone.
    pub fn sync_scene(&mut self) {
        self.fields.retain(|_, f| f.source.strong_count() > 0);
        if self.fields.is_empty() {
            self.target = None;
        }
    }

    /// Have the field on the GPU and say how to draw it. `limit` is the largest buffer a shader can read.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        layouts: &Layouts,
        f: &Arc<RadianceField>,
        view_from_field: &DMat4,
        limit: u64,
    ) -> Result<Draw, String> {
        let key = key_of(f);
        if !self.fields.contains_key(&key) {
            if f.grid.len() as u64 * 2 > limit {
                return Err(format!("radiance field not drawn: its grid is over the {} MB buffer limit", limit >> 20));
            }
            let made = self.upload(device, layouts, f);
            self.fields.insert(key, made);
        }
        let wide = |v: [f64; 3], w: f32| [v[0] as f32, v[1] as f32, v[2] as f32, w];
        // The step never grows past a cell of the coarsest occupancy grid instant-ngp has.
        let largest = MIN_STEP * 1024.0;
        let uniform = Uniform {
            from_view: crate::gpu_types::mat4_to_f32(&view_from_field.inverse()),
            origin: [f.min[0], f.min[1], f.min[2], f.size],
            clip_min: wide(f.clip.min, MIN_STEP),
            clip_max: wide(f.clip.max, largest),
            steps: [f.cone, f.cone.ln_1p(), f32::from(u8::from(f.hdr)), self.scale as f32],
        };
        let middle = (glam::DVec3::from(f.focus.min) + glam::DVec3::from(f.focus.max)) / 2.0;
        Ok(Draw { key, uniform, z: view_from_field.transform_point3(middle).z })
    }

    fn upload(&mut self, device: &wgpu::Device, layouts: &Layouts, f: &Arc<RadianceField>) -> FieldGpu {
        let filled = |label, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let weights = [blocks(&f.density), blocks(&f.color)].concat();
        if self.composite.is_none() {
            self.composite = Some(crate::splats::SplatRenderer::composite_pipeline(device, layouts));
        }
        FieldGpu {
            source: Arc::downgrade(f),
            pipeline: self.pipeline(device, layouts, f),
            grid: filled("field grid", bytemuck::cast_slice(&f.grid)),
            weights: filled("field networks", bytemuck::cast_slice(&weights)),
            occupancy: filled("field occupancy", bytemuck::cast_slice(&f.occupancy)),
        }
    }

    fn pipeline(&self, device: &wgpu::Device, layouts: &Layouts, f: &RadianceField) -> wgpu::RenderPipeline {
        let source = [include_str!("shaders/common.wgsl"), &describe(f), include_str!("shaders/field.wgsl")].join("\n");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("field"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("field"),
            bind_group_layouts: &[&layouts.frame, &self.layout],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("field"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_full"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_field"),
                compilation_options: Default::default(),
                targets: &[Some(HDR_FORMAT.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        })
    }

    fn target(&mut self, device: &wgpu::Device, frame: &wgpu::Texture) {
        let (size, scale) = ((frame.width(), frame.height()), self.scale);
        if self.target.as_ref().is_some_and(|t| t.size == size && t.scale == scale) {
            return;
        }
        let Some(composite) = &self.composite else { return };
        let tex = |label, size, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let small = wgpu::Extent3d { width: size.0.div_ceil(scale), height: size.1.div_ceil(scale), ..frame.size() };
        let layer = tex("field layer", small, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let under = tex("under field", frame.size(), wgpu::TextureUsages::COPY_DST);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("field composite"),
            layout: &composite.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&layer) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&under.create_view(&Default::default())),
                },
            ],
        });
        self.target = Some(Target { size, scale, layer, under, bg });
    }

    /// Draw the fields over the frame, the farthest first.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        frame_bg: &wgpu::BindGroup,
        draws: &mut [Draw],
        frame: (&wgpu::Texture, &wgpu::TextureView),
        depth: &wgpu::TextureView,
    ) {
        self.target(device, frame.0);
        let (Some(composite), Some(target)) = (&self.composite, &self.target) else { return };
        draws.sort_by(|a, b| a.z.total_cmp(&b.z));
        for draw in draws {
            let Some(f) = self.fields.get(&draw.key) else { continue };
            let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("field"),
                contents: bytemuck::bytes_of(&draw.uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("field"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: f.grid.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: f.weights.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: f.occupancy.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(depth) },
                ],
            });
            enc.copy_texture_to_texture(frame.0.as_image_copy(), target.under.as_image_copy(), frame.0.size());
            let small = (target.size.0.div_ceil(target.scale), target.size.1.div_ceil(target.scale));
            let steps = [
                (&target.layer, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), &f.pipeline, &bg),
                (frame.1, wgpu::LoadOp::Load, composite, &target.bg),
            ];
            for (view, load, pipeline, bg) in steps {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("field"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, frame_bg, &[0]);
                pass.set_bind_group(1, bg, &[]);
                // In bands: a GPU that switches tasks only between draws would otherwise be held for the whole march, and
                // Windows resets one that does not answer for two seconds.
                let (w, h) = if std::ptr::eq(view, &target.layer) { small } else { target.size };
                for y in (0..h).step_by(BAND as usize) {
                    pass.set_scissor_rect(0, y, w, BAND.min(h - y));
                    pass.draw(0..3, 0..1);
                }
            }
        }
    }
}
