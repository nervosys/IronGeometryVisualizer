//! GPU depth sort of gaussian splats: a view-depth key kernel and a stable 4-pass 8-bit LSD radix sort
//! (`shaders/radix_sort.wgsl`), recorded into one compute pass. No subgroup operations are used, so it runs on every
//! adapter with compute shaders and the default limits (256 invocations, 16 KB workgroup storage, 8 storage buffers).
//!
//! The result is exactly the CPU order of [`crate::splats::SplatRenderer::sort_order`] (ties to the lower index) for the
//! same depth values; the sorted indices of every instance land in a slice of the order buffer, and the number of
//! visible splats is accumulated into a `DrawIndirectArgs` slot, so the draw needs no CPU round trip.

use bytemuck::{Pod, Zeroable};
use std::num::NonZeroU64;

/// Elements per workgroup tile (one per invocation).
const TILE: u32 = 256;
/// Entries scanned per workgroup (4 per invocation).
const SCAN_BLOCK: u32 = 1024;
/// Dynamic-offset stride of the parameter blocks (the default `min_uniform_buffer_offset_alignment`).
const PARAM_STRIDE: u64 = 256;
/// Bytes per indirect-args slot: the arguments of an indexed draw, then its number of splats; bound one at a time.
pub(crate) const SLOT_BYTES: u64 = 256;
/// Largest sortable instance: one tile per workgroup, 65535 workgroups per dimension.
pub(crate) const MAX_ELEMENTS: u32 = 65535 * TILE;

/// What the key kernel needs to leave out splats that cannot touch the screen; all zero turns that off.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub(crate) struct Cull {
    /// Rows 0 and 1 of the view-model matrix.
    pub xrow: [f32; 4],
    pub yrow: [f32; 4],
    /// Projection terms `[0][0]`, `[1][1]`, `[2][0]`, `[2][1]`.
    pub proj: [f32; 4],
    /// Half the viewport in pixels, the largest scale of the view-model matrix, and 1 when enabled.
    pub view: [f32; 4],
}

impl Cull {
    /// For a perspective view of `size` pixels.
    pub fn new(mv: &glam::DMat4, proj: &glam::DMat4, size: [f32; 2]) -> Self {
        let (m, p) = (mv.to_cols_array_2d(), proj.to_cols_array_2d());
        let row = |r: usize| std::array::from_fn(|c| m[c][r] as f32);
        // The Frobenius norm bounds the largest stretch of any matrix, skewed ones included; it is sqrt(3) too much for
        // a rotation, so use the exact value when the columns are orthogonal.
        let c = [mv.x_axis, mv.y_axis, mv.z_axis].map(|c| c.truncate());
        let len = c.map(|c| c.length());
        let max = len.iter().copied().fold(0.0, f64::max);
        let skew = c[0].dot(c[1]).abs().max(c[1].dot(c[2]).abs()).max(c[0].dot(c[2]).abs());
        let stretch = if skew < 1e-6 * max * max { max } else { len.iter().map(|l| l * l).sum::<f64>().sqrt() };
        Self {
            xrow: row(0),
            yrow: row(1),
            proj: [p[0][0], p[1][1], p[2][0], p[2][1]].map(|v| v as f32),
            view: [size[0] * 0.5, size[1] * 0.5, stretch as f32 * 1.0001, 1.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    num_tiles: u32,
    shift: u32,
    dir: u32,
    out_off: u32,
    stride: u32,
    instance: u32,
    ortho: u32,
    scan_off: u32,
    scan_len: u32,
    sums_off: u32,
    min_alpha_bits: u32,
    zrow: [f32; 4],
    cull: Cull,
}

#[derive(Clone, Copy)]
enum Kernel {
    Keys,
    Count,
    Scatter,
    ScanBlock,
    ScanAdd,
    Slices,
    PassArgs,
}

/// How many workgroups a step dispatches.
#[derive(Clone, Copy)]
enum Groups {
    Fixed(u32),
    /// As many as the visible splats need, from this offset in the job's pass arguments.
    Visible(u64),
}

/// One instance to sort: `n` splats of `data` (stride vec4s each, position + opacity first), results go to
/// `order[out_off..out_off + n]`, visible count to indirect slot `slot`.
pub(crate) struct SortJob<'a> {
    pub data: &'a wgpu::Buffer,
    pub stride: u32,
    pub n: u32,
    pub zrow: [f32; 4],
    pub ortho: bool,
    pub cull: Cull,
    pub out_off: u32,
    pub slot: u32,
    /// Draws to share the visible splats between; their arguments go to the slots after `slot`.
    pub slices: u32,
}

pub(crate) struct GpuSorter {
    layout: wgpu::BindGroupLayout,
    keys: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    scan_block: wgpu::ComputePipeline,
    scan_add: wgpu::ComputePipeline,
    slices: wgpu::ComputePipeline,
    pass_args: wgpu::ComputePipeline,
    /// Where `pass_args` writes; a buffer of its own, as it cannot be bound for writing while it is dispatched from.
    args_layout: wgpu::BindGroupLayout,
    params: Option<(wgpu::Buffer, u64)>,
    kv: Option<(wgpu::Buffer, wgpu::Buffer, u64)>,
    scan: Option<(wgpu::Buffer, u64)>,
    indirect: Option<(wgpu::Buffer, u32)>,
    max_binding: u64,
}

/// `(offset, len)` of every scan level; the last one fits one block. Followed by one dummy slot for its total.
fn scan_levels(entries: u32) -> Vec<(u32, u32)> {
    let mut levels = vec![(0u32, entries)];
    while levels.last().expect("level").1 > SCAN_BLOCK {
        let (off, len) = *levels.last().expect("level");
        levels.push((off + len, len.div_ceil(SCAN_BLOCK)));
    }
    levels
}

fn scan_entries(n: u32) -> u64 {
    let tiles = n.div_ceil(TILE).max(1);
    let levels = scan_levels(tiles * 256);
    let (off, len) = *levels.last().expect("level");
    u64::from(off + len) + 1
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bind(buffer: &wgpu::Buffer, bytes: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size: NonZeroU64::new(bytes) })
}

fn grow(size: u64) -> u64 {
    size.max(256).next_power_of_two()
}

impl GpuSorter {
    /// `None` when the device cannot run the sort (no compute support or limits below the defaults).
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        let l = device.limits();
        if l.max_compute_invocations_per_workgroup < TILE
            || l.max_compute_workgroup_size_x < TILE
            || l.max_compute_workgroups_per_dimension < 65535
            || l.max_compute_workgroup_storage_size < 16 * 1024
            || l.max_storage_buffers_per_shader_stage < 6
            || l.max_dynamic_uniform_buffers_per_pipeline_layout < 1
            || l.min_uniform_buffer_offset_alignment as u64 > PARAM_STRIDE
        {
            return None;
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat sort"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radix sort"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/radix_sort.wgsl").into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat sort layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let args_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("splat sort pass args"),
            entries: &[storage_entry(0, false)],
        });
        let args_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat sort pass args"),
            bind_group_layouts: &[&layout, &args_layout],
            push_constant_ranges: &[],
        });
        let pipe_in = |entry: &str, layout: &wgpu::PipelineLayout| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipe = |entry: &str| pipe_in(entry, &pl);
        Some(Self {
            pass_args: pipe_in("pass_args", &args_pl),
            args_layout,
            keys: pipe("keys"),
            count: pipe("rs_count"),
            scatter: pipe("rs_scatter"),
            scan_block: pipe("scan_block"),
            scan_add: pipe("scan_add"),
            slices: pipe("slice_args"),
            layout,
            params: None,
            kv: None,
            scan: None,
            indirect: None,
            max_binding: u64::from(l.max_storage_buffer_binding_size),
        })
    }

    /// Whether an instance of `n` splats, and an order buffer of `order_elems` u32, fit the device limits.
    pub fn can_sort(&self, n: u32, order_elems: u64) -> bool {
        n <= MAX_ELEMENTS
            && u64::from(n) * 8 <= self.max_binding
            && scan_entries(n) * 4 <= self.max_binding
            && order_elems * 4 <= self.max_binding
    }

    /// The indirect-args slots ([`SLOT_BYTES`] each); valid after [`GpuSorter::record`].
    pub fn indirect(&self) -> Option<&wgpu::Buffer> {
        self.indirect.as_ref().map(|(b, _)| b)
    }

    /// Record the sort of every job into `enc`. `order` needs STORAGE usage and holds `order_elems` u32. Indirect
    /// slots `0..slots` are reset to `{4, 0, 0, 0}` first.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        jobs: &[SortJob<'_>],
        slots: u32,
        order: &wgpu::Buffer,
        order_elems: u64,
        timer: Option<&mut crate::timer::Timer>,
    ) {
        if jobs.is_empty() {
            return;
        }
        let max_n = jobs.iter().map(|j| j.n).max().unwrap_or(1).max(1);
        let max_scan = jobs.iter().map(|j| scan_entries(j.n)).max().unwrap_or(1);
        if self.kv.as_ref().is_none_or(|k| k.2 < u64::from(max_n)) {
            let cap = grow(u64::from(max_n));
            let mk = |label| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: cap * 8,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            self.kv = Some((mk("splat sort kv a"), mk("splat sort kv b"), cap));
        }
        if self.scan.as_ref().is_none_or(|s| s.1 < max_scan) {
            let cap = grow(max_scan);
            self.scan = Some((
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("splat sort scan"),
                    size: cap * 4,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                cap,
            ));
        }
        if self.indirect.as_ref().is_none_or(|s| s.1 < slots) {
            let cap = slots.next_power_of_two().max(4);
            self.indirect = Some((
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("splat indirect"),
                    size: u64::from(cap) * SLOT_BYTES,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                cap,
            ));
        }
        let mut args = vec![[0u32; SLOT_BYTES as usize / 4]; slots as usize];
        args.iter_mut().for_each(|a| a[0] = crate::splats::BATCH * 6);
        let (indirect, _) = self.indirect.as_ref().expect("indirect");
        queue.write_buffer(indirect, 0, bytemuck::cast_slice(&args));

        // Parameter blocks and dispatch lists of all jobs.
        let mut params: Vec<Params> = Vec::new();
        let mut steps: Vec<Vec<(Kernel, u32, Groups)>> = Vec::new();
        for j in jobs {
            let tiles = j.n.div_ceil(TILE).max(1);
            let levels = scan_levels(tiles * 256);
            let dummy = {
                let (off, len) = *levels.last().expect("level");
                off + len
            };
            let base = Params {
                n: j.n,
                num_tiles: tiles,
                shift: 0,
                dir: 0,
                out_off: j.out_off,
                stride: j.stride,
                instance: j.slot,
                ortho: u32::from(j.ortho),
                scan_off: 0,
                scan_len: 0,
                sums_off: 0,
                min_alpha_bits: crate::splats::MIN_ALPHA.to_bits(),
                zrow: j.zrow,
                cull: j.cull,
            };
            let mut s: Vec<(Kernel, u32, Groups)> = Vec::new();
            let mut push = |k: Kernel, p: Params, groups: Groups, params: &mut Vec<Params>| {
                params.push(p);
                s.push((k, (params.len() - 1) as u32, groups));
            };
            push(Kernel::Keys, base, Groups::Fixed(tiles), &mut params);
            // Any shift but the first counts visible splats only.
            push(Kernel::PassArgs, Params { shift: 8, ..base }, Groups::Fixed(1), &mut params);
            for (pass, dir) in [0u32, 1, 0, 2].into_iter().enumerate() {
                let pb = Params { shift: pass as u32 * 8, dir, ..base };
                let (all, blocks) = match pass {
                    0 => (Groups::Fixed(tiles), Groups::Fixed(levels[0].1.div_ceil(SCAN_BLOCK))),
                    _ => (Groups::Visible(0), Groups::Visible(12)),
                };
                // The higher levels are short, and what they hold past the visible part is never read.
                let blocks = |l: usize| if l == 0 { blocks } else { Groups::Fixed(levels[l].1.div_ceil(SCAN_BLOCK)) };
                push(Kernel::Count, pb, all, &mut params);
                for (l, &(off, len)) in levels.iter().enumerate() {
                    let sums_off = levels.get(l + 1).map_or(dummy, |n| n.0);
                    push(
                        Kernel::ScanBlock,
                        Params { scan_off: off, scan_len: len, sums_off, ..pb },
                        blocks(l),
                        &mut params,
                    );
                }
                for l in (0..levels.len() - 1).rev() {
                    let (off, len) = levels[l];
                    push(
                        Kernel::ScanAdd,
                        Params { scan_off: off, scan_len: len, sums_off: levels[l + 1].0, ..pb },
                        blocks(l),
                        &mut params,
                    );
                }
                push(Kernel::Scatter, pb, all, &mut params);
            }
            push(Kernel::Slices, Params { scan_len: j.slices, ..base }, Groups::Fixed(1), &mut params);
            steps.push(s);
        }
        let need = params.len() as u64 * PARAM_STRIDE;
        if self.params.as_ref().is_none_or(|p| p.1 < need) {
            let cap = grow(need);
            self.params = Some((
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("splat sort params"),
                    size: cap,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                cap,
            ));
        }
        let mut bytes = vec![0u8; need as usize];
        for (i, p) in params.iter().enumerate() {
            let o = i * PARAM_STRIDE as usize;
            bytes[o..o + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(p));
        }
        let (pbuf, _) = self.params.as_ref().expect("params");
        queue.write_buffer(pbuf, 0, &bytes);

        let (kv_a, kv_b, _) = self.kv.as_ref().expect("kv");
        let (scan, _) = self.scan.as_ref().expect("scan");
        let bgs: Vec<wgpu::BindGroup> = jobs
            .iter()
            .map(|j| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("splat sort bg"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: bind(pbuf, std::mem::size_of::<Params>() as u64) },
                        wgpu::BindGroupEntry { binding: 1, resource: j.data.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: bind(kv_a, u64::from(j.n.max(1)) * 8) },
                        wgpu::BindGroupEntry { binding: 3, resource: bind(kv_b, u64::from(j.n.max(1)) * 8) },
                        wgpu::BindGroupEntry { binding: 4, resource: bind(scan, scan_entries(j.n) * 4) },
                        wgpu::BindGroupEntry { binding: 5, resource: bind(order, order_elems.max(1) * 4) },
                        wgpu::BindGroupEntry { binding: 6, resource: indirect.as_entire_binding() },
                    ],
                })
            })
            .collect();
        let pass_args: Vec<(wgpu::BindGroup, wgpu::Buffer)> = jobs
            .iter()
            .map(|_| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("splat sort pass args"),
                    size: 24,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                    mapped_at_creation: false,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("splat sort pass args"),
                    layout: &self.args_layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
                });
                (bg, buffer)
            })
            .collect();
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("splat sort"),
            timestamp_writes: timer.map(|t| t.compute(0)),
        });
        for ((bg, (args_bg, args)), list) in bgs.iter().zip(&pass_args).zip(&steps) {
            for &(kernel, pi, groups) in list {
                pass.set_pipeline(match kernel {
                    Kernel::Keys => &self.keys,
                    Kernel::Count => &self.count,
                    Kernel::Scatter => &self.scatter,
                    Kernel::ScanBlock => &self.scan_block,
                    Kernel::ScanAdd => &self.scan_add,
                    Kernel::Slices => &self.slices,
                    Kernel::PassArgs => &self.pass_args,
                });
                pass.set_bind_group(0, bg, &[pi * PARAM_STRIDE as u32]);
                if matches!(kernel, Kernel::PassArgs) {
                    pass.set_bind_group(1, args_bg, &[]);
                }
                match groups {
                    Groups::Fixed(n) => pass.dispatch_workgroups(n, 1, 1),
                    Groups::Visible(offset) => pass.dispatch_workgroups_indirect(args, offset),
                }
            }
        }
    }
}

fn read_u32s(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("splat sort readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
    queue.submit([enc.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().expect("map callback").expect("map");
    let v = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range()).to_vec();
    staging.unmap();
    v
}

/// Test hook: sort `sd` on the GPU and read the visible order back. Returns the order and the average time (ms)
/// of `iters` blocking sort submissions (no readback); `None` without GPU sort support.
pub(crate) fn sort_blocking(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sd: &igv_scene::SplatData,
    zrow: [f32; 4],
    ortho: bool,
    iters: u32,
) -> Option<(Vec<u32>, f64)> {
    use wgpu::util::DeviceExt;
    let n = sd.len();
    let mut sorter = GpuSorter::new(device)?;
    if !sorter.can_sort(n as u32, n as u64) {
        return None;
    }
    let data: Vec<[f32; 4]> =
        (0..n).map(|i| [sd.positions[i][0], sd.positions[i][1], sd.positions[i][2], sd.opacities[i]]).collect();
    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sort test data"),
        contents: bytemuck::cast_slice(&data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sort test out"),
        size: (n as u64 * 4).max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let job = [SortJob {
        data: &buf,
        stride: 1,
        n: n as u32,
        zrow,
        ortho,
        cull: Cull::default(),
        out_off: 0,
        slot: 0,
        slices: 1,
    }];
    let run = |sorter: &mut GpuSorter| {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sort test") });
        sorter.record(device, queue, &mut enc, &job, 2, &out, n as u64, None);
        queue.submit([enc.finish()]);
        device.poll(wgpu::Maintain::Wait);
    };
    run(&mut sorter);
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        run(&mut sorter);
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(iters.max(1));
    let visible = read_u32s(device, queue, sorter.indirect()?, 16)[1] as usize;
    let mut order = read_u32s(device, queue, &out, (n as u64 * 4).max(16));
    order.truncate(visible);
    Some((order, ms))
}
