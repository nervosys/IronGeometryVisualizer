//! GPU residency of a scene: meshes, point sets, materials and textures, cached per scene revision.

use crate::gpu_types::*;
use crate::mipmap::{MipGen, mip_count};
use crate::pipelines::{Defaults, Layouts};
use igv_scene::{
    Aabb, AlphaMode, ColorComponent, MeshData, PbrMaterial, PointData, RenderError, ScalarLocation, Scene,
};
use std::mem::size_of;
use wgpu::util::DeviceExt;

/// Everything uploads need from the renderer.
pub struct UploadCtx<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub layouts: &'a Layouts,
    pub defaults: &'a Defaults,
    pub mipgen: &'a mut MipGen,
    pub pipeline_cache: Option<&'a wgpu::PipelineCache>,
    pub max_buffer: u64,
    pub max_storage_binding: u64,
    pub max_texture: u32,
}

pub struct Expanded {
    pub vbuf: wgpu::Buffer,
    pub count: u32,
}

pub struct MeshScalar {
    pub _buf: wgpu::Buffer,
    pub bg: wgpu::BindGroup,
    pub expanded: Option<Expanded>,
}

pub struct MeshGpu {
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub vcount: u32,
    pub icount: u32,
    pub has_normals: bool,
    /// Bounding box of `MeshData::positions` in local space (without `origin`), for per-instance frustum culling.
    pub local_bounds: Aabb,
    /// Segment index pairs for `MeshData::lines` (Uint32x2 per segment).
    pub lines: Option<(wgpu::Buffer, u32)>,
    pub edges: Option<(wgpu::Buffer, u32)>,
    pub pos: Option<wgpu::Buffer>,
    pub base_bg: Option<wgpu::BindGroup>,
    pub scalar: Option<MeshScalar>,
    /// Flow parameter of a line mesh, for animated dashes (uploaded on first use).
    pub flow: Option<FlowGpu>,
}

/// The per-vertex flow parameter of a line mesh and its bind group (group 3 of the lines pipeline).
pub struct FlowGpu {
    /// Name of the array uploaded.
    pub array: String,
    /// Smallest and largest finite value.
    pub range: (f32, f32),
    /// Mean rate of change of the parameter along the lines, per unit of (mesh-local) arc length; see
    /// [`flow_param_rate`].
    pub rate: Option<f64>,
    pub _buf: wgpu::Buffer,
    pub bg: wgpu::BindGroup,
}

impl FlowGpu {
    /// Dash spacing in parameter units for a scene of diagonal `diag`; see [`flow_spacing`].
    pub fn spacing(&self, spacing: Option<f32>, diag: f64) -> f32 {
        flow_spacing(spacing, self.rate, self.range, diag)
    }
}

/// Default dash periods per scene diagonal: the dashes of every line mesh repeat every `diag / 30` of arc length.
pub const FLOW_DASHES_PER_DIAGONAL: f64 = 30.0;

/// Mean rate of change of a line mesh's flow parameter `values` per unit arc length: the total parameter change
/// over the total length of the segments `lines` (pairs of vertex indices into `positions`), segments with a
/// non-finite value or no length left out. `None` when nothing is left or the parameter does not change. For
/// `arc length` it is 1; for `integration time` it is the length-weighted mean of 1 / speed.
pub fn flow_param_rate(positions: &[[f32; 3]], lines: &[u32], values: &[f32]) -> Option<f64> {
    let (mut dv, mut ds) = (0.0f64, 0.0f64);
    for seg in lines.as_chunks::<2>().0 {
        let (a, b) = (seg[0] as usize, seg[1] as usize);
        let (Some(pa), Some(pb), Some(va), Some(vb)) =
            (positions.get(a), positions.get(b), values.get(a), values.get(b))
        else {
            continue;
        };
        let len = (0..3).map(|k| (f64::from(pb[k]) - f64::from(pa[k])).powi(2)).sum::<f64>().sqrt();
        let d = (f64::from(*vb) - f64::from(*va)).abs();
        if len > 0.0 && len.is_finite() && d.is_finite() {
            dv += d;
            ds += len;
        }
    }
    let r = dv / ds;
    (ds > 0.0 && r.is_finite() && r > 0.0).then_some(r)
}

/// Dash spacing in units of the flow parameter. An explicit positive `spacing` is used as it is. Otherwise the
/// dashes are spaced evenly in space: `diag / FLOW_DASHES_PER_DIAGONAL` of arc length, converted to parameter units
/// with the line mesh's mean `rate` (so lines that loop many times, whose parameter range is large, still get short
/// dashes). Without a rate or a diagonal it falls back to a twentieth of the parameter `range`, then to 1.
pub fn flow_spacing(spacing: Option<f32>, rate: Option<f64>, range: (f32, f32), diag: f64) -> f32 {
    if let Some(s) = spacing.filter(|s| s.is_finite() && *s > 0.0) {
        return s;
    }
    if let Some(r) = rate.filter(|r| r.is_finite() && *r > 0.0) {
        let s = (r * diag / FLOW_DASHES_PER_DIAGONAL) as f32;
        if diag.is_finite() && s.is_finite() && s > 0.0 {
            return s;
        }
    }
    let span = range.1 - range.0;
    if span.is_finite() && span > 0.0 { span / 20.0 } else { 1.0 }
}

pub struct PointChunk {
    pub buf: wgpu::Buffer,
    pub count: u32,
    pub base_bg: wgpu::BindGroup,
    pub scalar: Option<(wgpu::Buffer, wgpu::BindGroup)>,
}

pub struct PointsGpu {
    pub chunks: Vec<PointChunk>,
    /// Bounding box of `PointData::positions` in local space (without `origin`), for per-instance frustum culling.
    pub local_bounds: Aabb,
}

pub struct MaterialGpu {
    pub bg: wgpu::BindGroup,
    pub translucent: bool,
    pub double_sided: bool,
    pub _buf: wgpu::Buffer,
}

pub struct ArmatureGpu {
    pub origin: [f64; 3],
    pub segs: wgpu::Buffer,
    pub count: u32,
    pub _pos: wgpu::Buffer,
    pub bg: wgpu::BindGroup,
}

#[derive(Default)]
pub struct SceneGpu {
    pub fingerprint: u64,
    pub meshes: Vec<Option<MeshGpu>>,
    pub points: Vec<Option<PointsGpu>>,
    /// One per scene material, then the default material last.
    pub materials: Vec<MaterialGpu>,
    pub _textures: Vec<wgpu::Texture>,
    /// Lazily uploaded skeleton bone segments for `--armature` (`None` = unbuilt, `Some(None)` = no bones).
    pub armature: Option<Option<ArmatureGpu>>,
}

pub fn scene_fingerprint(scene: &Scene) -> u64 {
    let mut h = igv_scene::fnv1a(&scene.content_revision.to_le_bytes());
    let mut mix = |v: u64| {
        h ^= v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = h.rotate_left(27).wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(scene.meshes.len() as u64);
    mix(scene.points.len() as u64);
    mix(scene.materials.len() as u64);
    mix(scene.textures.len() as u64);
    // `content_revision` is the contract's change token, but callers that rebuild a Scene from scratch tend to leave it
    // at 0, so also fold in cheap content samples (sizes, attribute presence, sparse values, material params).
    for m in &scene.meshes {
        mix(m.positions.len() as u64);
        mix(m.indices.len() as u64);
        mix(m.positions.as_ptr() as usize as u64);
        mix(u64::from(m.normals.is_some())
            | u64::from(m.uvs.is_some()) << 1
            | u64::from(m.colors.is_some()) << 2
            | u64::from(m.tangents.is_some()) << 3);
        mix(m.lines.len() as u64);
        mix(m.scalars.len() as u64);
        for o in m.origin {
            mix(o.to_bits());
        }
        let step = (m.positions.len() / 16).max(1);
        for p in m.positions.iter().step_by(step) {
            for c in p {
                mix(u64::from(c.to_bits()));
            }
        }
        let step = (m.indices.len() / 16).max(1);
        for i in m.indices.iter().step_by(step) {
            mix(u64::from(*i));
        }
    }
    for p in &scene.points {
        mix(p.positions.len() as u64);
        mix(p.positions.as_ptr() as usize as u64);
    }
    for m in &scene.materials {
        for c in m.base_color {
            mix(u64::from(c.to_bits()));
        }
        mix(u64::from(m.metallic.to_bits()));
        mix(u64::from(m.roughness.to_bits()));
        for c in m.emissive {
            mix(u64::from(c.to_bits()));
        }
        mix(u64::from(m.clearcoat.to_bits()));
        mix(u64::from(m.clearcoat_roughness.to_bits()));
        mix(match m.alpha_mode {
            AlphaMode::Opaque => 0,
            AlphaMode::Mask => 1,
            AlphaMode::Blend => 2,
        });
        mix(u64::from(m.alpha_cutoff.to_bits()));
        mix(u64::from(m.double_sided) | (u64::from(m.unlit) << 1) | (u64::from(m.modulate_scalars) << 2));
        mix(u64::from(m.normal_scale.to_bits()));
        mix(u64::from(m.ior.to_bits()));
        mix(u64::from(m.transmission.to_bits()));
        for c in m.attenuation_color {
            mix(u64::from(c.to_bits()));
        }
        mix(u64::from(m.attenuation_distance.to_bits()));
        mix(u64::from(m.thickness.to_bits()));
        for t in [
            m.base_color_texture,
            m.metallic_roughness_texture,
            m.normal_texture,
            m.occlusion_texture,
            m.emissive_texture,
        ] {
            mix(t.map_or(u64::MAX, |i| i as u64));
        }
        for mat in m.uv_transforms.matrices() {
            for row in mat {
                for v in row {
                    mix(u64::from(v.to_bits()));
                }
            }
        }
    }
    for t in &scene.textures {
        mix(u64::from(t.width) << 32 | u64::from(t.height));
        mix(u64::from(t.srgb));
        mix(t.rgba8.len() as u64);
        let step = (t.rgba8.len() / 64).max(1);
        for b in t.rgba8.iter().step_by(step) {
            mix(u64::from(*b));
        }
    }
    mix(scene.skins.len() as u64);
    for s in &scene.skins {
        let step = (s.joints.len() / 16).max(1);
        for &j in s.joints.iter().step_by(step) {
            if let Some(m) = scene.nodes.get(j).and_then(|n| n.world_transform) {
                for c in [m[12], m[13], m[14]] {
                    mix(c.to_bits());
                }
            }
        }
    }
    h
}

fn buffer_too_big(what: &str, bytes: u64, max: u64) -> RenderError {
    RenderError::Unsupported(format!(
        "{what} needs a {} MiB buffer but this device allows {} MiB (max_buffer_size)",
        bytes >> 20,
        max >> 20
    ))
}

pub fn geom_bind_group(ctx: &UploadCtx, scalars: &wgpu::Buffer, pos: Option<&wgpu::Buffer>) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("geometry bg"),
        layout: &ctx.layouts.geom,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: scalars.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: pos.unwrap_or(&ctx.defaults.dummy_storage).as_entire_binding(),
            },
        ],
    })
}

fn build_vertex(m: &MeshData, i: usize) -> Vertex {
    let n = m.normals.as_ref().map_or([0.0, 0.0, 1.0], |n| n[i]);
    let uv = m.uvs.as_ref().map_or([0.0; 2], |u| u[i]);
    let t = m.tangents.as_ref().map_or([0i16; 4], |t| {
        let t = t[i];
        [snorm16(t[0]), snorm16(t[1]), snorm16(t[2]), if t[3] < 0.0 { -32767 } else { 32767 }]
    });
    let c = m.colors.as_ref().map_or([f32_to_f16(1.0); 4], |c| {
        let c = c[i];
        [f32_to_f16(c[0]), f32_to_f16(c[1]), f32_to_f16(c[2]), f32_to_f16(c[3])]
    });
    Vertex { pos: m.positions[i], normal: n, uv, tangent: t, color: c }
}

/// Bytes written per `write_buffer_with` call. Staging memory is bounded to about two chunks.
const UPLOAD_CHUNK: usize = 48 * (1 << 19); // 24 MiB, a multiple of the 48-byte vertex

/// Fill `buf` (`total` bytes, created with `COPY_DST`) in bounded chunks written straight into queue staging memory,
/// so a big mesh never needs a second whole-buffer copy on the host (`mapped_at_creation` on a non-mappable buffer
/// allocates and zeroes a staging buffer of the full size). `fill(byte_offset, out)` must be thread-safe: it is
/// called on pieces in parallel. Submissions are throttled so at most two chunks are staged at once.
fn write_chunked(ctx: &UploadCtx, buf: &wgpu::Buffer, total: usize, fill: &(dyn Fn(usize, &mut [u8]) + Sync)) {
    use rayon::prelude::*;
    let mut in_flight: Option<wgpu::SubmissionIndex> = None;
    let mut offset = 0usize;
    while offset < total {
        let len = UPLOAD_CHUNK.min(total - offset);
        let size = wgpu::BufferSize::new(len as u64).expect("non-empty chunk");
        let mut view =
            ctx.queue.write_buffer_with(buf, offset as u64, size).expect("buffer is large enough for the chunk");
        // 64 KiB pieces keep all cores busy without splitting records (pieces are multiples of 4 and 48 bytes).
        const PIECE: usize = 48 * 4096;
        let base = offset;
        if len >= 4 * PIECE {
            view.par_chunks_mut(PIECE).enumerate().for_each(|(i, out)| fill(base + i * PIECE, out));
        } else {
            fill(base, &mut view);
        }
        drop(view);
        offset += len;
        if offset < total {
            let idx = ctx.queue.submit(std::iter::empty());
            if let Some(prev) = in_flight.replace(idx) {
                ctx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(prev));
            }
        }
    }
}

fn ok_attr<T>(opt: &Option<Vec<T>>, n: usize) -> bool {
    opt.as_ref().is_none_or(|v| v.len() >= n)
}

fn compute_local_bounds(positions: &[[f32; 3]]) -> Aabb {
    use rayon::prelude::*;
    if positions.len() >= 65_536 {
        positions
            .par_chunks(16_384)
            .map(|chunk| {
                let mut b = Aabb::EMPTY;
                for p in chunk {
                    b.grow([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                }
                b
            })
            .reduce(
                || Aabb::EMPTY,
                |mut a, b| {
                    a.union(&b);
                    a
                },
            )
    } else {
        let mut b = Aabb::EMPTY;
        for p in positions {
            b.grow([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        }
        b
    }
}

fn upload_mesh(ctx: &UploadCtx, m: &MeshData) -> Result<Option<MeshGpu>, RenderError> {
    let n = m.positions.len();
    if n == 0 || (m.indices.len() < 3 && m.lines.len() < 2) {
        return Ok(None);
    }
    let vbytes = (n * size_of::<Vertex>()) as u64;
    if vbytes > ctx.max_buffer {
        return Err(buffer_too_big(&format!("mesh '{}' vertex data", m.name), vbytes, ctx.max_buffer));
    }
    let tri_bytes = (m.indices.len() * 4) as u64;
    if tri_bytes > ctx.max_buffer {
        return Err(buffer_too_big(&format!("mesh '{}' index data", m.name), tri_bytes, ctx.max_buffer));
    }
    // Sanitise optional attributes: wrong-length arrays are ignored instead of read out of bounds.
    let mesh_view;
    let m_attr = if ok_attr(&m.normals, n) && ok_attr(&m.uvs, n) && ok_attr(&m.colors, n) && ok_attr(&m.tangents, n) {
        m
    } else {
        log::warn!("mesh '{}' has attribute arrays shorter than its vertex count; ignoring them", m.name);
        mesh_view = MeshData {
            name: m.name.clone(),
            origin: m.origin,
            positions: m.positions.clone(),
            normals: m.normals.clone().filter(|v| v.len() >= n),
            uvs: m.uvs.clone().filter(|v| v.len() >= n),
            colors: m.colors.clone().filter(|v| v.len() >= n),
            tangents: m.tangents.clone().filter(|v| v.len() >= n),
            indices: Vec::new(),
            lines: Vec::new(),
            line_color: None,
            scalars: Vec::new(),
        };
        &mesh_view
    };
    let has_normals = m_attr.normals.is_some();
    let vbuf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mesh vertices"),
        size: vbytes,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    write_chunked(ctx, &vbuf, vbytes as usize, &|off, out| {
        let verts: &mut [Vertex] = bytemuck::cast_slice_mut(out);
        let first = off / size_of::<Vertex>();
        for (i, v) in verts.iter_mut().enumerate() {
            *v = build_vertex(m_attr, first + i);
        }
    });
    let local_bounds = compute_local_bounds(&m.positions);
    let n_u32 = n as u32;
    let clean = sanitized_indices(&m.indices, n_u32, 3);
    let idx: &[u32] = clean.as_deref().unwrap_or(&m.indices[..m.indices.len() / 3 * 3]);
    let (ibuf, icount) = if !idx.is_empty() {
        let ibytes: &[u8] = bytemuck::cast_slice(idx);
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh indices"),
            size: ibytes.len() as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        write_chunked(ctx, &buf, ibytes.len(), &|off, out| out.copy_from_slice(&ibytes[off..off + out.len()]));
        (buf, idx.len() as u32)
    } else {
        (
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("placeholder"),
                size: 4,
                usage: wgpu::BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
            0,
        )
    };
    let lclean = sanitized_indices(&m.lines, n_u32, 2);
    let lidx: &[u32] = lclean.as_deref().unwrap_or(&m.lines[..m.lines.len() / 2 * 2]);
    let lines = (!lidx.is_empty()).then(|| {
        (
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("line segments"),
                contents: bytemuck::cast_slice(lidx),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            (lidx.len() / 2) as u32,
        )
    });
    Ok(Some(MeshGpu {
        vbuf,
        ibuf,
        vcount: n_u32,
        icount,
        has_normals,
        local_bounds,
        lines,
        edges: None,
        pos: None,
        base_bg: None,
        scalar: None,
        flow: None,
    }))
}

/// Index data, dropping triangles/segments that reference missing vertices.
fn sanitized_indices(idx: &[u32], n: u32, group: usize) -> Option<Vec<u32>> {
    if idx.iter().all(|&i| i < n) && idx.len().is_multiple_of(group) {
        return None;
    }
    let mut out = Vec::with_capacity(idx.len());
    for c in idx.chunks_exact(group) {
        if c.iter().all(|&i| i < n) {
            out.extend_from_slice(c);
        }
    }
    Some(out)
}

fn upload_texture_batched(
    ctx: &mut UploadCtx,
    mip_enc: &mut Option<wgpu::CommandEncoder>,
    t: &igv_scene::Texture,
) -> Option<(wgpu::Texture, wgpu::TextureView)> {
    let (w, h) = (t.width, t.height);
    if w == 0
        || h == 0
        || w > ctx.max_texture
        || h > ctx.max_texture
        || t.rgba8.len() != (w as usize) * (h as usize) * 4
    {
        log::warn!("texture '{}' is invalid ({}x{}, {} bytes); using a default", t.name, w, h, t.rgba8.len());
        return None;
    }
    let format = if t.srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
    let mips = mip_count(w, h);
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&t.name),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &t.rgba8,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    if mips > 1 {
        let enc = mip_enc.get_or_insert_with(|| {
            ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("texture mips") })
        });
        ctx.mipgen.generate(ctx.device, enc, &tex, format, mips, ctx.pipeline_cache);
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    Some((tex, view))
}

pub fn upload_texture(ctx: &mut UploadCtx, t: &igv_scene::Texture) -> Option<(wgpu::Texture, wgpu::TextureView)> {
    let mut enc = None;
    let res = upload_texture_batched(ctx, &mut enc, t);
    if let Some(enc) = enc {
        ctx.queue.submit([enc.finish()]);
    }
    res
}

fn material_uniform(m: &PbrMaterial, tex_ok: &dyn Fn(Option<usize>) -> bool) -> MaterialUniform {
    let alpha_mode = match m.alpha_mode {
        AlphaMode::Opaque => 0,
        AlphaMode::Mask => 1,
        AlphaMode::Blend => 2,
    };
    MaterialUniform {
        base_color: m.base_color,
        // w: scalar colouring multiplies the base colour texture (`modulate_scalars`).
        emissive: [m.emissive[0], m.emissive[1], m.emissive[2], f32::from(u8::from(m.modulate_scalars))],
        params: [m.metallic, m.roughness, m.alpha_cutoff, m.normal_scale],
        extra: [m.clearcoat, m.clearcoat_roughness, 1.0, m.ior],
        flags: [
            alpha_mode,
            u32::from(tex_ok(m.base_color_texture)),
            u32::from(tex_ok(m.metallic_roughness_texture)),
            u32::from(tex_ok(m.normal_texture)),
        ],
        flags2: [
            u32::from(tex_ok(m.occlusion_texture)),
            u32::from(tex_ok(m.emissive_texture)),
            u32::from(m.double_sided),
            u32::from(m.unlit),
        ],
        uv_xf: {
            let mut out = [[0.0; 4]; 10];
            for (i, mat) in m.uv_transforms.matrices().iter().enumerate() {
                out[2 * i] = [mat[0][0], mat[0][1], mat[0][2], 0.0];
                out[2 * i + 1] = [mat[1][0], mat[1][1], mat[1][2], 0.0];
            }
            out
        },
    }
}

impl SceneGpu {
    pub fn upload(ctx: &mut UploadCtx, scene: &Scene) -> Result<Self, RenderError> {
        let mut out = SceneGpu { fingerprint: scene_fingerprint(scene), ..Default::default() };

        // Textures (batch all mipmap generations into a single command encoder / queue submit).
        let mut tex_views: Vec<Option<wgpu::TextureView>> = Vec::with_capacity(scene.textures.len());
        let mut mip_enc: Option<wgpu::CommandEncoder> = None;
        for t in &scene.textures {
            match upload_texture_batched(ctx, &mut mip_enc, t) {
                Some((tex, view)) => {
                    out._textures.push(tex);
                    tex_views.push(Some(view));
                }
                None => tex_views.push(None),
            }
        }
        if let Some(enc) = mip_enc {
            ctx.queue.submit([enc.finish()]);
        }
        // Materials (+ the default material at the end).
        let default_mat = PbrMaterial::unassigned();
        for m in scene.materials.iter().chain(std::iter::once(&default_mat)) {
            let tv = |i: Option<usize>| i.and_then(|i| tex_views.get(i)).and_then(|v| v.as_ref());
            let ok = |i: Option<usize>| tv(i).is_some();
            let u = material_uniform(m, &ok);
            let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("material"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let d = ctx.defaults;
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material bg"),
                layout: &ctx.layouts.material,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(tv(m.base_color_texture).unwrap_or(&d.white)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            tv(m.metallic_roughness_texture).unwrap_or(&d.white),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(tv(m.normal_texture).unwrap_or(&d.flat_normal)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(tv(m.occlusion_texture).unwrap_or(&d.white)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(tv(m.emissive_texture).unwrap_or(&d.white)),
                    },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&d.tex_sampler) },
                ],
            });
            out.materials.push(MaterialGpu {
                bg,
                translucent: m.alpha_mode == AlphaMode::Blend,
                double_sided: m.double_sided,
                _buf: buf,
            });
        }

        // Meshes.
        for m in &scene.meshes {
            out.meshes.push(upload_mesh(ctx, m)?);
        }

        // Point sets.
        for p in &scene.points {
            out.points.push(upload_points(ctx, p)?);
        }
        Ok(out)
    }
}

fn upload_points(ctx: &UploadCtx, p: &PointData) -> Result<Option<PointsGpu>, RenderError> {
    let n = p.positions.len();
    if n == 0 {
        return Ok(None);
    }
    let chunk_points = (ctx.max_buffer / 16).min(ctx.max_storage_binding / 16).clamp(1024, 1 << 22) as usize;
    let colors_ok = p.colors.as_ref().is_some_and(|c| c.len() >= n);
    let mut chunks = Vec::new();
    for (ci, start) in (0..n).step_by(chunk_points).enumerate() {
        let end = (start + chunk_points).min(n);
        let count = end - start;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("points"),
            size: (count * size_of::<PointVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        {
            let mut view = buf.slice(..).get_mapped_range_mut();
            let verts: &mut [PointVertex] = bytemuck::cast_slice_mut(&mut view);
            for (k, v) in verts.iter_mut().enumerate() {
                let i = start + k;
                let c = if colors_ok { p.colors.as_ref().map_or([1.0; 4], |c| c[i]) } else { [1.0; 4] };
                let enc = |x: f32| (linear_to_srgb(x) * 255.0 + 0.5) as u8;
                *v = PointVertex {
                    pos: p.positions[i],
                    color: [enc(c[0]), enc(c[1]), enc(c[2]), (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8],
                };
            }
        }
        buf.unmap();
        let _ = ci;
        let base_bg = geom_bind_group(ctx, &ctx.defaults.dummy_storage, Some(&buf));
        chunks.push(PointChunk { buf, count: count as u32, base_bg, scalar: None });
    }
    let mut local_bounds = Aabb::EMPTY;
    for q in &p.positions {
        local_bounds.grow([f64::from(q[0]), f64::from(q[1]), f64::from(q[2])]);
    }
    Ok(Some(PointsGpu { chunks, local_bounds }))
}

/// Raw positions for vertex-pulling line quads.
pub fn ensure_pos_buffer(ctx: &UploadCtx, g: &mut MeshGpu, m: &MeshData) -> bool {
    if g.pos.is_some() {
        return true;
    }
    let bytes = (m.positions.len() * 12) as u64;
    if bytes > ctx.max_storage_binding || bytes > ctx.max_buffer {
        log::warn!("mesh '{}' is too large for line rendering on this device; skipping lines/edges", m.name);
        return false;
    }
    g.pos = Some(ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh positions"),
        contents: bytemuck::cast_slice(&m.positions),
        usage: wgpu::BufferUsages::STORAGE,
    }));
    g.base_bg = None;
    true
}

/// The flow parameter array of a line mesh: the first name of `prefer` that is a one-component point array with one
/// value per vertex.
pub fn flow_array<'a>(m: &'a MeshData, prefer: &[&str]) -> Option<&'a igv_scene::ScalarArray> {
    prefer.iter().find_map(|name| {
        m.scalars.iter().find(|a| {
            a.name == *name
                && a.location == ScalarLocation::Point
                && a.components == 1
                && a.values.len() == m.positions.len()
        })
    })
}

/// Upload the flow parameter of a line mesh (see [`flow_array`]) unless it is already resident; false when the mesh
/// has none. Non-finite values become 0.
pub fn ensure_flow(ctx: &UploadCtx, g: &mut MeshGpu, m: &MeshData, prefer: &[&str]) -> bool {
    let Some(arr) = flow_array(m, prefer) else { return false };
    if g.flow.as_ref().is_some_and(|f| f.array == arr.name) {
        return true;
    }
    if (arr.values.len() * 4) as u64 > ctx.max_storage_binding || arr.values.is_empty() {
        return false;
    }
    let vals: Vec<f32> = arr.values.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect();
    let range = arr
        .values
        .iter()
        .filter(|v| v.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("flow parameter"),
        contents: bytemuck::cast_slice(&vals),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let bg = flow_bind_group(ctx.device, &ctx.layouts.flow, &buf);
    let rate = flow_param_rate(&m.positions, &m.lines, &arr.values);
    g.flow = Some(FlowGpu { array: arr.name.clone(), range, rate, _buf: buf, bg });
    true
}

/// Bind group of a flow parameter buffer (or of a dummy buffer for lines without flow).
pub fn flow_bind_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buf: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("flow bg"),
        layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }],
    })
}

/// Triangle edge segments for the wireframe overlay (3 per triangle).
pub fn ensure_edges(ctx: &UploadCtx, g: &mut MeshGpu, m: &MeshData) -> bool {
    if g.edges.is_some() {
        return true;
    }
    let tris = (g.icount / 3) as usize;
    let bytes = (tris * 3 * 8) as u64;
    if tris == 0 || bytes > ctx.max_buffer {
        return false;
    }
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("edge segments"),
        size: bytes,
        usage: wgpu::BufferUsages::VERTEX,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut();
        let out: &mut [[u32; 2]] = bytemuck::cast_slice_mut(&mut view);
        let clean = sanitized_indices(&m.indices, g.vcount, 3);
        let idx: &[u32] = clean.as_deref().unwrap_or(&m.indices[..m.indices.len() / 3 * 3]);
        for (t, tri) in idx.as_chunks::<3>().0.iter().enumerate() {
            out[t * 3] = [tri[0], tri[1]];
            out[t * 3 + 1] = [tri[1], tri[2]];
            out[t * 3 + 2] = [tri[2], tri[0]];
        }
    }
    buf.unmap();
    g.edges = Some((buf, (tris * 3) as u32));
    true
}

/// Base (non-scalar) geometry bind group for a mesh.
pub fn ensure_mesh_bg(ctx: &UploadCtx, g: &mut MeshGpu) {
    if g.base_bg.is_none() {
        g.base_bg = Some(geom_bind_group(ctx, &ctx.defaults.dummy_storage, g.pos.as_ref()));
    }
}

/// Lazily build GPU buffers for `scene.armature_segments()` when `--armature` is enabled.
pub fn ensure_armature<'a>(ctx: &UploadCtx, sg: &'a mut SceneGpu, scene: &Scene) -> Option<&'a ArmatureGpu> {
    if sg.armature.is_none() {
        let segs = scene.armature_segments();
        if segs.is_empty() {
            sg.armature = Some(None);
        } else {
            let mut sum = [0.0f64; 3];
            for (a, b) in &segs {
                for k in 0..3 {
                    sum[k] += a[k] + b[k];
                }
            }
            let inv = 0.5 / segs.len() as f64;
            let origin = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            let mut positions: Vec<[f32; 3]> = Vec::with_capacity(segs.len() * 2);
            let mut pairs: Vec<[u32; 2]> = Vec::with_capacity(segs.len());
            for (i, (a, b)) in segs.iter().enumerate() {
                let pa = [(a[0] - origin[0]) as f32, (a[1] - origin[1]) as f32, (a[2] - origin[2]) as f32];
                let pb = [(b[0] - origin[0]) as f32, (b[1] - origin[1]) as f32, (b[2] - origin[2]) as f32];
                positions.push(pa);
                positions.push(pb);
                let base = (i * 2) as u32;
                pairs.push([base, base + 1]);
            }
            let pos_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("armature positions"),
                contents: bytemuck::cast_slice(&positions),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let seg_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("armature segments"),
                contents: bytemuck::cast_slice(&pairs),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let bg = geom_bind_group(ctx, &ctx.defaults.dummy_storage, Some(&pos_buf));
            sg.armature =
                Some(Some(ArmatureGpu { origin, segs: seg_buf, count: pairs.len() as u32, _pos: pos_buf, bg }));
        }
    }
    sg.armature.as_ref().and_then(|o| o.as_ref())
}

/// Per-vertex scalar values for one component (or magnitude); invalid values become a large negative sentinel.
/// For [`ColorComponent::Direct`] each value is a packed colour, see [`direct_values`].
pub fn scalar_values(arr: &igv_scene::ScalarArray, comp: ColorComponent) -> Vec<f32> {
    if comp == ColorComponent::Direct {
        return direct_values(arr);
    }
    let n = arr.components.max(1) as usize;
    arr.values
        .chunks_exact(n)
        .map(|t| {
            let v = match comp.index() {
                Some(c) => t[(c as usize).min(n - 1)],
                None if n == 1 => t[0],
                None => t.iter().map(|x| x * x).sum::<f32>().sqrt(),
            };
            if v.is_finite() { v } else { -3.4e38 }
        })
        .collect()
}

/// Direct scalars (F3D `--coloring-component=-2`): 1 to 4 components are L, LA, RGB and RGBA, and the first
/// three channels are used (alpha is ignored). VTK takes unsigned-char arrays as 0..255 and floating-point arrays
/// as 0..1; the scene keeps no element type, so an array whose largest value exceeds 1 counts as 0..255.
/// Each colour is packed as `0x3F000000 | b << 16 | g << 8 | r` and stored as the bits of an `f32`
/// (a normal float in [0.5, 2), so the GPU cannot flush or canonicalise it). Invalid tuples get the sentinel.
pub fn direct_values(arr: &igv_scene::ScalarArray) -> Vec<f32> {
    let n = arr.components.max(1) as usize;
    let peak = arr.values.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max);
    let scale = if peak > 1.0 { 1.0 } else { 255.0 };
    let byte = |v: f32| (v * scale).round().clamp(0.0, 255.0) as u32;
    arr.values
        .chunks_exact(n)
        .map(|t| {
            let (r, g, b) = match n {
                1 | 2 => (t[0], t[0], t[0]),
                _ => (t[0], t[1], t[2]),
            };
            if !(r.is_finite() && g.is_finite() && b.is_finite()) || n > 4 {
                return -3.4e38;
            }
            f32::from_bits(0x3F00_0000 | byte(b) << 16 | byte(g) << 8 | byte(r))
        })
        .collect()
}

/// The array named `name` on this geometry, on the requested field first and on the other one if it is not there.
/// The caller resolves default names globally (`igv_scene::coloring::resolve`) so every geometry agrees.
pub fn find_array<'a>(
    arrays: &'a [igv_scene::ScalarArray],
    name: &str,
    by_cells: bool,
) -> Option<&'a igv_scene::ScalarArray> {
    let want = if by_cells { ScalarLocation::Cell } else { ScalarLocation::Point };
    arrays.iter().find(|a| a.name == name && a.location == want).or_else(|| arrays.iter().find(|a| a.name == name))
}

/// Upload scalar data for a mesh; returns false if the mesh has no usable array.
pub fn upload_mesh_scalars(
    ctx: &UploadCtx,
    g: &mut MeshGpu,
    m: &MeshData,
    name: &str,
    by_cells: bool,
    comp: ColorComponent,
) -> bool {
    g.scalar = None;
    let Some(arr) = find_array(&m.scalars, name, by_cells) else { return false };
    let vals = scalar_values(arr, comp);
    match arr.location {
        ScalarLocation::Point => {
            if vals.len() < m.positions.len() || (vals.len() * 4) as u64 > ctx.max_storage_binding {
                return false;
            }
            let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vertex scalars"),
                contents: bytemuck::cast_slice(&vals),
                usage: wgpu::BufferUsages::STORAGE,
            });
            ensure_pos_buffer(ctx, g, m);
            let bg = geom_bind_group(ctx, &buf, g.pos.as_ref());
            g.scalar = Some(MeshScalar { _buf: buf, bg, expanded: None });
            true
        }
        ScalarLocation::Cell => {
            let tris = g.icount as usize / 3;
            if vals.len() < tris || tris == 0 {
                return false;
            }
            let vbytes = (tris * 3 * size_of::<Vertex>()) as u64;
            if vbytes > ctx.max_buffer || (tris * 3 * 4) as u64 > ctx.max_storage_binding {
                log::warn!("mesh '{}' is too large for per-cell scalar colouring on this device", m.name);
                return false;
            }
            let clean = sanitized_indices(&m.indices, g.vcount, 3);
            if clean.is_some() {
                // Cell ids would no longer line up with the filtered triangle list.
                return false;
            }
            let vbuf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("expanded vertices"),
                size: vbytes,
                usage: wgpu::BufferUsages::VERTEX,
                mapped_at_creation: true,
            });
            let mut per_vertex = Vec::with_capacity(tris * 3);
            {
                let mut view = vbuf.slice(..).get_mapped_range_mut();
                let verts: &mut [Vertex] = bytemuck::cast_slice_mut(&mut view);
                for t in 0..tris {
                    for k in 0..3 {
                        let vi = m.indices[t * 3 + k] as usize;
                        verts[t * 3 + k] = build_vertex(m, vi);
                        per_vertex.push(vals[t]);
                    }
                }
            }
            vbuf.unmap();
            let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cell scalars"),
                contents: bytemuck::cast_slice(&per_vertex),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let bg = geom_bind_group(ctx, &buf, g.pos.as_ref());
            g.scalar = Some(MeshScalar { _buf: buf, bg, expanded: Some(Expanded { vbuf, count: (tris * 3) as u32 }) });
            true
        }
    }
}

pub fn upload_point_scalars(
    ctx: &UploadCtx,
    g: &mut PointsGpu,
    p: &PointData,
    name: &str,
    by_cells: bool,
    comp: ColorComponent,
) -> bool {
    for c in &mut g.chunks {
        c.scalar = None;
    }
    let Some(arr) = find_array(&p.scalars, name, by_cells) else { return false };
    let vals = scalar_values(arr, comp);
    if vals.len() < p.positions.len() {
        return false;
    }
    let mut start = 0usize;
    for c in &mut g.chunks {
        let end = start + c.count as usize;
        let buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("point scalars"),
            contents: bytemuck::cast_slice(&vals[start..end]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg = geom_bind_group(ctx, &buf, Some(&c.buf));
        c.scalar = Some((buf, bg));
        start = end;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A circle of radius `r` traversed `turns` times at speed `speed`, as segments, with its integration time.
    fn looping(r: f32, turns: usize, speed: f32) -> (Vec<[f32; 3]>, Vec<u32>, Vec<f32>) {
        let n = 64 * turns;
        let step = std::f32::consts::TAU / 64.0;
        let pos: Vec<[f32; 3]> =
            (0..=n).map(|i| [r * (i as f32 * step).cos(), r * (i as f32 * step).sin(), 0.0]).collect();
        let chord = 2.0 * r * (step / 2.0).sin();
        let time: Vec<f32> = (0..=n).map(|i| i as f32 * chord / speed).collect();
        let lines = (0..n as u32).flat_map(|i| [i, i + 1]).collect();
        (pos, lines, time)
    }

    #[test]
    fn default_flow_spacing_follows_the_geometry() {
        let diag = 3.0;
        let (pos, lines, t1) = looping(1.0, 1, 2.0);
        let (pos10, lines10, t10) = looping(1.0, 10, 2.0);
        // integration time per unit length is 1 / speed, however often the line loops
        let r1 = flow_param_rate(&pos, &lines, &t1).unwrap();
        let r10 = flow_param_rate(&pos10, &lines10, &t10).unwrap();
        assert!((r1 - 0.5).abs() < 1e-5 && (r10 - 0.5).abs() < 1e-5, "{r1} {r10}");
        let range = |t: &[f32]| (t[0], *t.last().unwrap());
        let s1 = flow_spacing(None, Some(r1), range(&t1), diag);
        let s10 = flow_spacing(None, Some(r10), range(&t10), diag);
        // a dash period is diag / 30 of arc length in both, where a twentieth of the range grew tenfold
        assert!((s1 - 0.05).abs() < 1e-5 && (s10 - 0.05).abs() < 1e-5, "{s1} {s10}");
        assert!(range(&t10).1 / 20.0 > 10.0 * s10);
        // an explicit spacing is kept as it is; without a rate or diagonal it falls back to the range, then to 1
        assert_eq!(flow_spacing(Some(0.4), Some(r10), range(&t10), diag), 0.4);
        assert_eq!(flow_spacing(Some(-1.0), None, (0.0, 2.0), diag), 0.1);
        assert_eq!(flow_spacing(None, Some(0.5), (0.0, 2.0), f64::NAN), 0.1);
        assert_eq!(flow_spacing(None, None, (1.0, 1.0), diag), 1.0);
        // arc length has rate 1; constant or broken parameters have none
        let arc: Vec<f32> = (0..pos.len()).map(|i| i as f32 * 2.0 * (std::f32::consts::TAU / 128.0).sin()).collect();
        assert!((flow_param_rate(&pos, &lines, &arc).unwrap() - 1.0).abs() < 1e-5);
        assert_eq!(flow_param_rate(&pos, &lines, &vec![3.0; pos.len()]), None);
        assert_eq!(flow_param_rate(&pos, &[0, 9999], &t1), None);
        assert_eq!(flow_param_rate(&pos, &[], &t1), None);
    }
}
