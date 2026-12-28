//! 3D Gaussian splat rendering: GPU residency of the per-splat data, the per-frame front-to-back sort and the draw.
//!
//! Per splat the storage buffer holds `stride` vec4s: position + opacity, scale, rotation, SH degree-0 colour and the
//! higher-order SH coefficients (see `shaders/splat.wgsl`). Each frame the splats of every visible instance are
//! sorted by view-space depth, by default on the GPU (`gpu_sort.rs`: key kernel + stable radix sort, the indices stay on
//! the GPU and the draw is indirect) and otherwise on the CPU (rayon, `u64` keys of depth bits and index, so the order
//! is deterministic and ties go to the lower index). Both paths give the same order. The shader then expands one quad
//! per splat from the EWA-projected 2D covariance.
//!
//! The nearest are drawn first, in slices that double in size; within a slice the order is back to front. Between slices `shaders/splat_mask.wgsl` closes the
//! pixels that are opaque already, so most of a deep scan is dropped before it is shaded.

use crate::gpu_sort::{Cull, GpuSorter, SLOT_BYTES, SortJob};
use crate::pipelines::{DEPTH_FORMAT, HDR_FORMAT, Layouts};
use crate::timer::Timer;
use glam::DMat4;
use igv_scene::{Scene, SplatData};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Instant;

/// Splats below this opacity never contribute a visible pixel (8-bit output).
pub(crate) const MIN_ALPHA: f32 = 1.0 / 255.0;

struct SetGpu {
    /// The data this was made from. Shared data does not change, and its address stays taken while this is held.
    source: Weak<SplatData>,
    /// The last frame that drew it.
    used: u64,
    bg: wgpu::BindGroup,
    /// Splat data; also bound by the GPU sort (position + opacity are the first vec4 of each splat).
    buf: wgpu::Buffer,
    count: u32,
    degree: u32,
    stride: u32,
}

/// A splat instance collected while walking the scene, before sorting.
pub(crate) struct Pending {
    /// [`set_key`] of its data, and the index in the scene.
    pub set: usize,
    pub index: usize,
    /// Row 2 of the view-model matrix (view-space z of a splat-local position is `dot(row, (p, 1))`).
    pub zrow: [f32; 4],
    pub ortho: bool,
    /// Leaves off-screen splats out of the GPU sort.
    pub cull: Cull,
    /// Offset of this instance's [`crate::gpu_types::DrawUniform`] in the draw-uniform buffer.
    pub uniform_offset: u32,
}

/// One draw: the instance's uniform, its set and its slice of the order buffer.
pub(crate) struct Draw {
    pub set: usize,
    pub uniform_offset: u32,
    first: u32,
    count: u32,
    /// Indirect-args slot when the order came from the GPU sort (instance count = visible splats).
    slot: Option<u32>,
}

/// A GPU sort queued by [`SplatRenderer::plan_frame`] and encoded by [`SplatRenderer::record_sort`].
struct JobSpec {
    set: usize,
    zrow: [f32; 4],
    ortho: bool,
    cull: Cull,
    n: u32,
    out_off: u32,
}

#[derive(PartialEq, Clone)]
struct OrderKey {
    set: usize,
    zrow: [u32; 4],
    ortho: bool,
    cull: Cull,
}

type OrderState = (Vec<OrderKey>, Vec<(u32, u32)>, bool);

pub(crate) struct SplatRenderer {
    layout: wgpu::BindGroupLayout,
    /// As they are, with splat_burn.wgsl (+ 1), and also drawing distances (+ 2); each made when first needed.
    pipelines: [Option<wgpu::RenderPipeline>; 4],
    /// Which of them draws.
    variant: usize,
    composite: Option<wgpu::RenderPipeline>,
    between: Option<Between>,
    /// The layer, read to find what is opaque.
    tiles_layout: wgpu::BindGroupLayout,
    /// The opaque tiles and the order of one draw.
    order_layout: wgpu::BindGroupLayout,
    /// Two triangles for each splat of a batch.
    indices: wgpu::Buffer,
    /// Stands in for the indirect arguments of a slice that is drawn whole.
    whole: wgpu::Buffer,
    layer: Option<Layer>,
    pub timer: Option<Timer>,
    sets: HashMap<usize, SetGpu>,
    frame: u64,
    /// Sets uploaded so far.
    pub uploads: u64,
    order: Option<(wgpu::Buffer, u64)>,
    /// Instance keys, `(first, count)` spans and whether the order came from the GPU.
    order_state: Option<OrderState>,
    gpu_enabled: bool,
    sorter: Option<GpuSorter>,
    sorter_tried: bool,
    jobs: Vec<JobSpec>,
    order_elems: u64,
    /// Host time spent building and uploading the order of the last frame that sorted (ms).
    pub last_sort_ms: f64,
    /// Number of splats sorted by the last frame that sorted.
    pub last_sorted: usize,
}

/// The splats of one slice blend back to front, in sRGB values, into a layer of eight bits, which is what scans are
/// trained against and what GPUs blend fastest.
const SLICE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Finished slices go under the nearer ones here. Eight bits would lose what shows through many faint ones.
const LAYER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Distances, of slices and of the layer.
const FAR_FORMAT: wgpu::TextureFormat = LAYER_FORMAT;
const TILES_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

/// Splats per instance of the draw (splat.wgsl has the same).
pub(crate) const BATCH: u32 = 128;

const MAX_SLICES: u32 = 8;
/// Indirect-args slots per instance: the count of visible splats, then one draw per slice.
const SLOTS: u32 = MAX_SLICES + 1;

/// How many slices to draw an instance of `n` splats in; a small one is not worth the passes between them.
fn slices(n: u32) -> u32 {
    if n < 50_000 { 1 } else { MAX_SLICES }
}

/// Coverage from which a pixel counts as opaque: nothing further back is drawn there, and what is there is scaled up
/// to fill it. On a 5M-splat scan that changes the picture by 0.05 of 255 levels on average.
const OPAQUE: &str = "const OPAQUE: f32 = 0.99;\n";

/// Start of slice `k` of `count`: each holds as many splats as all nearer ones together.
fn slice_start(n: u32, count: u32, k: u32) -> u32 {
    // Multiples of 64 entries, the alignment of a storage binding.
    if k == 0 {
        0
    } else if k == count {
        n
    } else {
        (n >> (count - k)) & !63
    }
}

/// The splat layer, and a copy of the frame it is laid over, for one frame size.
struct Layer {
    size: (u32, u32),
    view: wgpu::TextureView,
    under: wgpu::Texture,
    bg: wgpu::BindGroup,
    /// The frame's depth, and the nearest depth where the layer is opaque.
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// The layer, for finding what is opaque, and the tiles that are.
    mask_bg: wgpu::BindGroup,
    /// The slice being drawn.
    slice: wgpu::TextureView,
    slice_bg: wgpu::BindGroup,
    tiles: wgpu::TextureView,
    far: Option<Far>,
}

/// The distances that go with a [`Layer`]: of a slice, and of all.
struct Far {
    slice: wgpu::TextureView,
    slice_bg: wgpu::BindGroup,
    view: wgpu::TextureView,
}

/// The full-screen passes between two slices (`shaders/splat_mask.wgsl`).
struct Between {
    /// Lays the finished slice under the nearer ones.
    gather: wgpu::RenderPipeline,
    /// Closes the pixels that are opaque to later slices.
    close: wgpu::RenderPipeline,
    /// Finds the tiles that are opaque throughout.
    tiles: wgpu::RenderPipeline,
}

impl Between {
    fn new(device: &wgpu::Device, input: &wgpu::BindGroupLayout) -> Self {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("between splats"),
            bind_group_layouts: &[input],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("between splats"),
            source: wgpu::ShaderSource::Wgsl([OPAQUE, include_str!("shaders/splat_mask.wgsl")].concat().into()),
        });
        let pipeline = |entry: &str, targets: &[Option<wgpu::ColorTargetState>], depth: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_mask"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets,
                }),
                primitive: Default::default(),
                depth_stencil: depth.then(|| wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let under = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let layer = wgpu::ColorTargetState {
            format: LAYER_FORMAT,
            blend: Some(wgpu::BlendState { color: under, alpha: under }),
            write_mask: wgpu::ColorWrites::ALL,
        };
        Self {
            gather: pipeline("fs_gather", &[Some(layer)], false),
            close: pipeline("fs_mask", &[], true),
            tiles: pipeline("fs_tiles", &[Some(TILES_FORMAT.into())], false),
        }
    }
}

/// vec4s needed for the higher-order SH coefficients of `degree`, stored as half floats.
fn sh_vec4s(degree: u32) -> usize {
    let coeffs = ((degree + 1) * (degree + 1) - 1) as usize;
    (coeffs * 3).div_ceil(8)
}

fn ordered_bits(d: f32) -> u32 {
    let b = d.to_bits();
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

/// Most GPU memory for sets that are not on screen: earlier frames of a sequence, for when it comes round again.
const KEPT_BYTES: u64 = 2 << 30;

/// Identity of a splat set.
pub(crate) fn set_key(sd: &Arc<SplatData>) -> usize {
    Arc::as_ptr(sd) as usize
}

impl SplatRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splats"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let tiles_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat tiles"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let texture = |visibility| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let order_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat order"),
            entries: &[
                texture(wgpu::ShaderStages::VERTEX),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let quads: Vec<u16> = (0..BATCH as u16).flat_map(|q| [0, 1, 2, 2, 1, 3].map(|v| q * 4 + v)).collect();
        let filled = |label, contents, usage| {
            use wgpu::util::DeviceExt as _;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        let indices = filled("splat quads", bytemuck::cast_slice(&quads), wgpu::BufferUsages::INDEX);
        let whole = filled("whole slice", bytemuck::cast_slice(&[u32::MAX; 6]), wgpu::BufferUsages::STORAGE);
        Self {
            layout,
            tiles_layout,
            order_layout,
            indices,
            whole,
            pipelines: [const { None }; 4],
            variant: 0,
            composite: None,
            between: None,
            layer: None,
            timer: Timer::new(device, queue),
            sets: HashMap::new(),
            frame: 0,
            uploads: 0,
            order: None,
            order_state: None,
            gpu_enabled: !std::env::var("IGV_SPLAT_SORT").is_ok_and(|v| v.eq_ignore_ascii_case("cpu")),
            sorter: None,
            sorter_tried: false,
            jobs: Vec::new(),
            order_elems: 0,
            last_sort_ms: 0.0,
            last_sorted: 0,
        }
    }

    /// Build the render pipeline on first use.
    pub fn ensure_pipeline(&mut self, device: &wgpu::Device, layouts: &Layouts) {
        if self.composite.is_some() {
            return;
        }
        self.composite = Some(Self::composite_pipeline(device, layouts));
        self.between = Some(Between::new(device, &self.tiles_layout));
    }

    /// Whether the coming frames have splats burning, and whether they need distances ([`Self::distances`]).
    pub fn set_variant(&mut self, device: &wgpu::Device, layouts: &Layouts, burning: bool, far: bool) {
        self.variant = usize::from(burning) + 2 * usize::from(far);
        if self.pipelines[self.variant].is_none() {
            self.pipelines[self.variant] = Some(self.splat_pipeline(device, layouts, burning, far));
        }
    }

    /// 1 / distance by coverage, and coverage, of the splats drawn last, if asked for.
    pub fn distances(&self) -> Option<&wgpu::TextureView> {
        self.layer.as_ref()?.far.as_ref().filter(|_| self.variant >= 2).map(|f| &f.view)
    }

    fn splat_pipeline(
        &self,
        device: &wgpu::Device,
        layouts: &Layouts,
        burning: bool,
        far: bool,
    ) -> wgpu::RenderPipeline {
        let mut source = [include_str!("shaders/common.wgsl"), include_str!("shaders/splat.wgsl")].join("\n");
        if burning {
            source = source.replace("//#burn", "") + include_str!("shaders/splat_burn.wgsl");
        }
        if far {
            source = source.replace("//#far", "");
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat layout"),
            bind_group_layouts: &[&layouts.frame, &self.layout, &self.order_layout],
            push_constant_ranges: &[],
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splats"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_splat"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if far { "fs_splat_far" } else { "fs_splat" }),
                compilation_options: Default::default(),
                targets: &[SLICE_FORMAT, FAR_FORMAT].map(|format| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState { color: over, alpha: over }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })
                })[..1 + usize::from(far)],
            }),
            primitive: Default::default(),
            // Test against the opaque depth, never write: splats are sorted, not depth-resolved.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    pub(crate) fn composite_pipeline(device: &wgpu::Device, layouts: &Layouts) -> wgpu::RenderPipeline {
        let source =
            [include_str!("shaders/common.wgsl"), OPAQUE, include_str!("shaders/splat_composite.wgsl")].join("\n");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("splat composite"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let own = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat composite"),
            entries: &[texture(0), texture(1)],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat composite"),
            bind_group_layouts: &[&layouts.frame, &own],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("splat composite"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_full"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_composite"),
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

    /// Start a frame: let go of sets whose data is gone, and of others beyond [`KEPT_BYTES`]. Of those the one used
    /// last goes first, since in a loop it is the one that is needed again last.
    pub fn sync_scene(&mut self, scene: &Scene) {
        self.frame += 1;
        for sd in &scene.splats {
            if let Some(set) = self.sets.get_mut(&set_key(sd)) {
                set.used = self.frame;
            }
        }
        let before = self.sets.len();
        self.sets.retain(|_, s| s.source.strong_count() > 0);
        self.forget_extra();
        if self.sets.len() < before {
            // New data may come to lie where the old was, and its key would match an order that is not its own.
            self.order_state = None;
        }
    }

    fn forget_extra(&mut self) {
        loop {
            let kept = || self.sets.iter().filter(|(_, s)| s.used < self.frame);
            if kept().map(|(_, s)| s.buf.size()).sum::<u64>() <= KEPT_BYTES {
                return;
            }
            let Some(last) = kept().max_by_key(|(_, s)| s.used).map(|(k, _)| *k) else { return };
            self.sets.remove(&last);
        }
    }

    /// Make a set resident. Returns `(count, sh_degree, stride)`; `None` when the set is empty. Notes about
    /// anything dropped to fit the device go to `approx`.
    pub fn ensure_set(
        &mut self,
        device: &wgpu::Device,
        sd: &Arc<SplatData>,
        limit_bytes: u64,
        approx: &mut Vec<String>,
    ) -> Option<(u32, u32, u32)> {
        if let Some(s) = self.sets.get(&set_key(sd)) {
            return Some((s.count, s.degree, s.stride));
        }
        let n_all = sd.len().min(sd.scales.len()).min(sd.rotations.len()).min(sd.opacities.len()).min(sd.colors.len());
        if n_all == 0 {
            return None;
        }
        let coeffs_of = |d: u32| ((d + 1) * (d + 1) - 1) as usize;
        let mut degree = sd.sh_degree.min(3);
        // The stored coefficients must actually be there, otherwise their layout is unknown: use degree 0.
        if sd.sh_rest.len() < n_all * coeffs_of(degree) * 3 {
            degree = 0;
        }
        let per_splat = |d: u32| ((4 + sh_vec4s(d)) * 16) as u64;
        let data_degree = degree;
        while degree > 0 && per_splat(degree) * n_all as u64 > limit_bytes {
            degree -= 1;
        }
        if degree < data_degree {
            approx.push(format!(
                "gaussian splat SH degree reduced from {data_degree} to {degree} to fit the {} MB storage-buffer limit",
                limit_bytes >> 20
            ));
        }
        let mut n = n_all;
        if per_splat(degree) * n as u64 > limit_bytes {
            n = (limit_bytes / per_splat(degree)) as usize;
            approx
                .push(format!("gaussian splats truncated to the first {n} of {n_all} to fit the storage-buffer limit"));
        }
        let stride = 4 + sh_vec4s(degree);
        let coeffs = coeffs_of(degree);
        let src_coeffs = coeffs_of(data_degree);
        // Written straight into mapped memory: a large scene's data never exists twice on the host.
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat data"),
            size: (n * stride * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        let mut map = buf.slice(..).get_mapped_range_mut();
        let data: &mut [[f32; 4]] = bytemuck::cast_slice_mut(&mut map);
        data.par_chunks_mut(stride).enumerate().for_each(|(i, out)| {
            let (p, s, q, c) = (sd.positions[i], sd.scales[i], sd.rotations[i], sd.colors[i]);
            out[0] = [p[0], p[1], p[2], sd.opacities[i]];
            // The largest axis is for off-screen culling.
            out[1] = [s[0], s[1], s[2], s[0].max(s[1]).max(s[2])];
            out[2] = q;
            out[3] = [c[0], c[1], c[2], 0.0];
            if coeffs > 0 {
                // The first `coeffs` triples are the lower degrees, which are a prefix of the higher-degree layout.
                let src = &sd.sh_rest[i * src_coeffs * 3..i * src_coeffs * 3 + coeffs * 3];
                let bits = |f: usize| src.get(f).map_or(0, |v| u32::from(half::f16::from_f32(*v).to_bits()));
                for (k, v) in out[4..].as_flattened_mut().iter_mut().enumerate() {
                    *v = f32::from_bits(bits(2 * k) | bits(2 * k + 1) << 16);
                }
            }
        });
        drop(map);
        buf.unmap();
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splat bg"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
        });
        self.uploads += 1;
        let (source, used) = (Arc::downgrade(sd), self.frame);
        self.sets.insert(set_key(sd), SetGpu { source, used, bg, buf, count: n as u32, degree, stride: stride as u32 });
        Some((n as u32, degree, stride as u32))
    }

    /// Front-to-back order of the splats of `sd` for a view-space z row: indices of visible splats, nearest first.
    /// Deterministic: ties on depth go to the lower index.
    pub fn sort_order(sd: &SplatData, count: usize, zrow: [f32; 4], ortho: bool) -> Vec<u32> {
        let key = |i: usize| -> Option<u64> {
            if sd.opacities[i] < MIN_ALPHA {
                return None;
            }
            let p = sd.positions[i];
            let depth = -(zrow[0] * p[0] + zrow[1] * p[1] + zrow[2] * p[2] + zrow[3]);
            if !depth.is_finite() || (!ortho && depth <= 0.0) {
                return None;
            }
            Some((u64::from(ordered_bits(depth)) << 32) | i as u64)
        };
        let mut keys: Vec<u64> = if count >= 32_768 {
            (0..count).into_par_iter().filter_map(key).collect()
        } else {
            (0..count).filter_map(key).collect()
        };
        if keys.len() >= 32_768 {
            keys.par_sort_unstable();
            keys.par_iter().map(|k| *k as u32).collect()
        } else {
            keys.sort_unstable();
            keys.iter().map(|k| *k as u32).collect()
        }
    }

    /// Choose the GPU (`true`) or CPU sort for the following frames.
    pub fn set_gpu_sort(&mut self, on: bool) {
        if self.gpu_enabled != on {
            self.gpu_enabled = on;
            self.order_state = None;
        }
    }

    /// Which path produced the order of the last planned frame.
    pub fn sort_path(&self) -> &'static str {
        match &self.order_state {
            Some((.., true)) => "GPU",
            _ => "CPU",
        }
    }

    /// Plan the sort of every pending instance (reusing last frame's order when nothing relevant changed) and return
    /// the draws, far instances first. The CPU path sorts and uploads here; the GPU path only allocates and queues
    /// the sort, which [`SplatRenderer::record_sort`] encodes.
    pub fn plan_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        pending: &[Pending],
    ) -> Vec<Draw> {
        let mut pend: Vec<&Pending> = pending.iter().filter(|p| self.sets.contains_key(&p.set)).collect();
        // Instances near to far by the depth of their origin (the splats' bounding-box centre); stable.
        pend.sort_by(|a, b| b.zrow[3].partial_cmp(&a.zrow[3]).unwrap_or(std::cmp::Ordering::Equal));
        let keys: Vec<OrderKey> = pend
            .iter()
            .map(|p| OrderKey { set: p.set, zrow: p.zrow.map(f32::to_bits), ortho: p.ortho, cull: p.cull })
            .collect();
        self.jobs.clear();
        // The GPU path when enabled, supported by the device and within its limits.
        let total: u64 = pend.iter().map(|p| u64::from(self.sets[&p.set].count)).sum();
        if self.gpu_enabled && !self.sorter_tried {
            self.sorter_tried = true;
            self.sorter = GpuSorter::new(device);
        }
        let gpu = self.gpu_enabled
            && self.sorter.as_ref().is_some_and(|s| pend.iter().all(|p| s.can_sort(self.sets[&p.set].count, total)));
        let reuse = self.order_state.as_ref().is_some_and(|(k, _, g)| *k == keys && *g == gpu) && self.order.is_some();
        if !reuse {
            let t0 = Instant::now();
            let mut all: Vec<u32> = Vec::new();
            let mut spans: Vec<(u32, u32)> = Vec::with_capacity(pend.len());
            if gpu {
                let mut off = 0u32;
                for p in &pend {
                    let n = self.sets[&p.set].count;
                    spans.push((off, n));
                    self.jobs.push(JobSpec { set: p.set, zrow: p.zrow, ortho: p.ortho, cull: p.cull, n, out_off: off });
                    off += n.next_multiple_of(64);
                }
                self.order_elems = u64::from(off);
            } else {
                for p in &pend {
                    let count = self.sets[&p.set].count as usize;
                    let order = Self::sort_order(&scene.splats[p.index], count, p.zrow, p.ortho);
                    spans.push((all.len() as u32, order.len() as u32));
                    all.extend_from_slice(&order);
                    all.resize(all.len().next_multiple_of(64), u32::MAX);
                }
                self.order_elems = all.len() as u64;
            }
            let bytes = (self.order_elems * 4).max(16);
            if self.order.as_ref().is_none_or(|(_, size)| *size < bytes) {
                let size = bytes.next_power_of_two();
                self.order = Some((
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("splat order"),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    }),
                    size,
                ));
            }
            if !all.is_empty() {
                queue.write_buffer(&self.order.as_ref().expect("order buffer").0, 0, bytemuck::cast_slice(&all));
            }
            self.last_sort_ms = t0.elapsed().as_secs_f64() * 1e3;
            self.last_sorted = self.order_elems as usize;
            if std::env::var_os("IGV_TIMING").is_some() && !gpu {
                eprintln!("igv timing: splat sort+upload {:.2} ms ({} splats)", self.last_sort_ms, all.len());
            }
            self.order_state = Some((keys, spans, gpu));
        }
        let (_, spans, gpu) = self.order_state.as_ref().expect("order state");
        let gpu = *gpu;
        pend.iter()
            .zip(spans)
            .enumerate()
            .filter(|(_, (_, (_, count)))| *count > 0)
            .map(|(slot, (p, &(first, count)))| Draw {
                set: p.set,
                uniform_offset: p.uniform_offset,
                first,
                count,
                slot: gpu.then_some(slot as u32 * SLOTS),
            })
            .collect()
    }

    /// Encode the GPU sort queued by [`SplatRenderer::plan_frame`] (a no-op when the order is reused or CPU sorted).
    pub fn record_sort(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        if self.jobs.is_empty() {
            return;
        }
        let t0 = Instant::now();
        let (Some(sorter), Some((order, _))) = (self.sorter.as_mut(), self.order.as_ref()) else { return };
        let jobs: Vec<SortJob<'_>> = self
            .jobs
            .iter()
            .enumerate()
            .map(|(slot, j)| {
                let set = &self.sets[&j.set];
                SortJob {
                    data: &set.buf,
                    stride: set.stride,
                    n: j.n,
                    zrow: j.zrow,
                    ortho: j.ortho,
                    cull: j.cull,
                    out_off: j.out_off,
                    slot: slot as u32 * SLOTS,
                    slices: slices(j.n),
                }
            })
            .collect();
        sorter.record(
            device,
            queue,
            enc,
            &jobs,
            jobs.len() as u32 * SLOTS,
            order,
            self.order_elems,
            self.timer.as_mut(),
        );
        self.jobs.clear();
        self.last_sort_ms = t0.elapsed().as_secs_f64() * 1e3;
        if std::env::var_os("IGV_TIMING").is_some() {
            eprintln!("igv timing: splat GPU sort encode {:.2} ms ({} splats)", self.last_sort_ms, self.last_sorted);
        }
    }

    /// Record the splat draws into the main pass (after opaque geometry).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        frame_bg: &wgpu::BindGroup,
        draws: &[Draw],
        frame: &wgpu::Texture,
        frame_view: &wgpu::TextureView,
        depth: &wgpu::Texture,
    ) {
        let (Some(composite), Some(between)) = (&self.composite, &self.between) else { return };
        let size = (frame.width(), frame.height());
        if self.layer.as_ref().is_none_or(|l| l.size != size) {
            let tex = |label, format, usage| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: frame.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: usage | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            let view = tex("splat layer", LAYER_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT)
                .create_view(&Default::default());
            let under = tex("under splats", HDR_FORMAT, wgpu::TextureUsages::COPY_DST);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("splat composite"),
                layout: &composite.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&under.create_view(&Default::default())),
                    },
                ],
            });
            let own_depth = tex(
                "splat depth",
                DEPTH_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_DST,
            );
            let read = |view| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("between splats"),
                    layout: &self.tiles_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) }],
                })
            };
            let slice = tex("splat slice", SLICE_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT)
                .create_view(&Default::default());
            let (mask_bg, slice_bg) = (read(&view), read(&slice));
            let depth_view = own_depth.create_view(&Default::default());
            let tiles = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("splat tiles"),
                    size: wgpu::Extent3d {
                        width: size.0.div_ceil(8),
                        height: size.1.div_ceil(8),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: TILES_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            self.layer = Some(Layer {
                size,
                view,
                under,
                bg,
                depth: own_depth,
                depth_view,
                mask_bg,
                slice,
                slice_bg,
                tiles,
                far: None,
            });
        }
        if self.variant >= 2
            && let Some(layer) = self.layer.as_mut().filter(|l| l.far.is_none())
        {
            let [slice, view] = ["splat slice distances", "splat distances"].map(|label| {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: frame.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FAR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                tex.create_view(&Default::default())
            });
            let slice_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("splat distances"),
                layout: &self.tiles_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&slice) }],
            });
            layer.far = Some(Far { slice, slice_bg, view });
        }
        // Out of `self` while the passes borrow it.
        let mut timer = self.timer.take();
        let Some(layer) = &self.layer else { return };
        let target = |view, load| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })
        };
        let far = layer.far.as_ref().filter(|_| self.variant >= 2);
        enc.copy_texture_to_texture(depth.as_image_copy(), layer.depth.as_image_copy(), depth.size());
        // Nearest first, in slices: after each, pixels that are opaque are closed to the ones behind.
        let runs: Vec<(&Draw, u32)> = draws.iter().flat_map(|d| (0..slices(d.count)).map(move |k| (d, k))).collect();
        for (i, &(draw, k)) in runs.iter().enumerate() {
            let depth_ops = |load| {
                Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &layer.depth_view,
                    depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                })
            };
            let Some(bg) = self.order_group(device, &layer.tiles, draw, k) else { continue };
            {
                // Cleared before the first slice, when nothing is opaque.
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("splat tiles"),
                    color_attachments: &[target(&layer.tiles, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT))],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if i > 0 {
                    pass.set_pipeline(&between.tiles);
                    pass.set_bind_group(0, &layer.mask_bg, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            if i > 0 {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("splat mask"),
                    color_attachments: &[],
                    depth_stencil_attachment: depth_ops(wgpu::LoadOp::Load),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&between.close);
                pass.set_bind_group(0, &layer.mask_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
            let slices = [target(&layer.slice, clear), far.and_then(|f| target(&f.slice, clear))];
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("splats"),
                color_attachments: &slices[..1 + usize::from(far.is_some())],
                depth_stencil_attachment: depth_ops(wgpu::LoadOp::Load),
                timestamp_writes: timer.as_mut().and_then(|t| t.render(1, i == 0, false)),
                occlusion_query_set: None,
            });
            self.draw(&mut pass, frame_bg, draw, k, &bg);
            drop(pass);
            let load = if i == 0 { clear } else { wgpu::LoadOp::Load };
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gather splats"),
                color_attachments: &[target(&layer.view, load)],
                depth_stencil_attachment: None,
                timestamp_writes: timer.as_mut().and_then(|t| t.render(1, false, i + 1 == runs.len())),
                occlusion_query_set: None,
            });
            pass.set_pipeline(&between.gather);
            pass.set_bind_group(0, &layer.slice_bg, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            if let Some(f) = far {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("gather splat distances"),
                    color_attachments: &[target(&f.view, load)],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&between.gather);
                pass.set_bind_group(0, &f.slice_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        enc.copy_texture_to_texture(frame.as_image_copy(), layer.under.as_image_copy(), frame.size());
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("splat composite"),
            color_attachments: &[target(frame_view, wgpu::LoadOp::Load)],
            depth_stencil_attachment: None,
            timestamp_writes: timer.as_mut().and_then(|t| t.render(2, true, true)),
            occlusion_query_set: None,
        });
        pass.set_pipeline(composite);
        pass.set_bind_group(0, frame_bg, &[0]);
        pass.set_bind_group(1, &layer.bg, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        if let Some(t) = &timer {
            t.resolve(enc);
        }
        self.timer = timer;
    }

    /// Slice `k` of an instance, with the tiles to test it against.
    fn order_group(
        &self,
        device: &wgpu::Device,
        tiles: &wgpu::TextureView,
        d: &Draw,
        k: u32,
    ) -> Option<wgpu::BindGroup> {
        let count = slices(d.count);
        let (from, to) = (slice_start(d.count, count, k), slice_start(d.count, count, k + 1));
        let order = wgpu::BufferBinding {
            buffer: &self.order.as_ref()?.0,
            offset: u64::from(d.first + from) * 4,
            size: Some(std::num::NonZeroU64::new(u64::from(to - from) * 4)?),
        };
        // The CPU's order holds visible splats only, so all of a slice counts.
        let (buffer, slot) = match (d.slot, self.sorter.as_ref().and_then(GpuSorter::indirect)) {
            (Some(slot), Some(args)) => (args, slot + 1 + k),
            _ => (&self.whole, 0),
        };
        let args =
            wgpu::BufferBinding { buffer, offset: u64::from(slot) * SLOT_BYTES, size: std::num::NonZeroU64::new(24) };
        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("splat order"),
            layout: &self.order_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tiles) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Buffer(order) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(args) },
            ],
        }))
    }

    /// Draw slice `k` of an instance, bound by [`Self::order_group`].
    fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        frame_bg: &wgpu::BindGroup,
        d: &Draw,
        k: u32,
        order: &wgpu::BindGroup,
    ) {
        let (Some(pipeline), Some(set)) = (&self.pipelines[self.variant], self.sets.get(&d.set)) else { return };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, frame_bg, &[d.uniform_offset]);
        pass.set_bind_group(1, &set.bg, &[]);
        pass.set_bind_group(2, order, &[]);
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        match (d.slot, self.sorter.as_ref().and_then(GpuSorter::indirect)) {
            (Some(slot), Some(args)) => pass.draw_indexed_indirect(args, u64::from(slot + 1 + k) * SLOT_BYTES),
            _ => {
                let count = slices(d.count);
                let n = slice_start(d.count, count, k + 1) - slice_start(d.count, count, k);
                pass.draw_indexed(0..BATCH * 6, 0, 0..n.div_ceil(BATCH));
            }
        }
    }
}

/// Row 2 of a view-model matrix as `f32` (the view-space z row).
pub(crate) fn z_row(mv: &DMat4) -> [f32; 4] {
    let c = mv.to_cols_array();
    [c[2] as f32, c[6] as f32, c[10] as f32, c[14] as f32]
}
