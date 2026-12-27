//! Static GPU representation of a scene: packed vertex/index buffers, textures, point AABBs and BLAS per geometry.
//! Rebuilt only when the scene's geometry cache key changes.

use crate::accel::{Accel, BlasGeom, build_blas_batch_with_options, record_refit_blas_batch};
use crate::env::upload_to_image;
use crate::vkctx::Buffer;
use crate::vkctx::{DevShared, Image, upload_buffer};
use ash::vk;
use gpu_allocator::MemoryLocation;
use igv_scene::{Aabb, RenderError, Scene};
use std::sync::Arc;

pub const MF_HAS_NORMALS: u32 = 1;
pub const MF_HAS_UV: u32 = 2;
pub const MF_HAS_COLORS: u32 = 4;
pub const MF_HAS_TANGENTS: u32 = 8;
pub const VERTEX_STRIDE: u64 = 64;

pub struct MeshGpu {
    pub vertex_base: u32,
    pub vertex_count: u32,
    pub index_base: u32,
    pub flags: u32,
    pub tris: u32,
    pub bounds: Aabb,
    pub blas: Option<Accel>,
}

pub struct PointsGpu {
    pub aabb_base: u32,
    pub count: u32,
    pub has_colors: bool,
    pub bounds: Aabb,
    pub blas: Option<Accel>,
}

pub struct SplatsGpu {
    pub base: u32,
    pub count: u32,
    pub bounds: Aabb,
    pub blas: Option<Accel>,
}

/// What the cached geometry was built from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeomKey {
    pub revision: u64,
    pub meshes: usize,
    pub points: usize,
    pub splats: usize,
    pub textures: usize,
    pub vertices: usize,
    pub indices: usize,
    pub point_count: usize,
    pub splat_count: usize,
    pub checksum: u64,
    pub point_size_bits: u32,
}

fn fnv_step(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0000_0100_0000_01b3)
}

impl GeomKey {
    pub fn of(scene: &Scene, point_size: f32) -> GeomKey {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut vertices = 0;
        let mut indices = 0;
        for m in &scene.meshes {
            vertices += m.positions.len();
            indices += m.indices.len();
            let stride = (m.positions.len() / 128).max(1);
            for p in m.positions.iter().step_by(stride) {
                for c in p {
                    h = fnv_step(h, u64::from(c.to_bits()));
                }
            }
            let stride = (m.indices.len() / 128).max(1);
            for i in m.indices.iter().step_by(stride) {
                h = fnv_step(h, u64::from(*i));
            }
            for c in m.origin {
                h = fnv_step(h, c.to_bits());
            }
            h = fnv_step(
                h,
                u64::from(m.normals.is_some()) | u64::from(m.uvs.is_some()) << 1 | u64::from(m.colors.is_some()) << 2,
            );
        }
        let mut point_count = 0;
        for p in &scene.points {
            point_count += p.positions.len();
            let stride = (p.positions.len() / 128).max(1);
            for q in p.positions.iter().step_by(stride) {
                for c in q {
                    h = fnv_step(h, u64::from(c.to_bits()));
                }
            }
            h = fnv_step(h, u64::from(p.colors.is_some()));
        }
        let mut splat_count = 0;
        for sp in &scene.splats {
            let n = sp
                .positions
                .len()
                .min(sp.scales.len())
                .min(sp.rotations.len())
                .min(sp.opacities.len())
                .min(sp.colors.len());
            splat_count += n;
            let stride = (n / 128).max(1);
            for i in (0..n).step_by(stride) {
                for c in sp.positions[i].into_iter().chain(sp.scales[i]).chain(sp.rotations[i]).chain(sp.colors[i]) {
                    h = fnv_step(h, u64::from(c.to_bits()));
                }
                h = fnv_step(h, u64::from(sp.opacities[i].to_bits()));
            }
            for c in sp.origin {
                h = fnv_step(h, c.to_bits());
            }
        }
        for t in &scene.textures {
            h = fnv_step(h, u64::from(t.width) << 32 | u64::from(t.height));
            h = fnv_step(h, t.rgba8.len() as u64);
            let stride = (t.rgba8.len() / 256).max(1);
            for b in t.rgba8.iter().step_by(stride) {
                h = fnv_step(h, u64::from(*b));
            }
            h = fnv_step(h, u64::from(t.srgb));
        }
        GeomKey {
            revision: scene.content_revision,
            meshes: scene.meshes.len(),
            points: scene.points.len(),
            splats: scene.splats.len(),
            textures: scene.textures.len(),
            vertices,
            indices,
            point_count,
            splat_count,
            checksum: h,
            point_size_bits: point_size.to_bits(),
        }
    }
}

pub struct GpuGeometry {
    pub key: GeomKey,
    pub verts: Buffer,
    pub indices: Buffer,
    pub aabbs: Buffer,
    pub pcolors: Buffer,
    pub splat_data: Buffer,
    pub meshes: Vec<MeshGpu>,
    pub points: Vec<PointsGpu>,
    pub splats: Vec<SplatsGpu>,
    /// Index 0 is a 1x1 white dummy; scene texture `i` is at `i + 1`.
    pub textures: Vec<Image>,
    /// Human-readable notes about data that had to be repaired or skipped.
    pub notes: Vec<String>,
    /// True when mesh BLASes were built with `ALLOW_UPDATE` so deformed vertex frames can refit in place.
    pub updatable: bool,
    topology_hash: u64,
    update_scratch: Option<Buffer>,
    verts_staging: Option<Buffer>,
}

fn mesh_flags(m: &igv_scene::MeshData) -> u32 {
    let has = |n: Option<usize>| n == Some(m.positions.len());
    let mut flags = 0;
    if has(m.normals.as_ref().map(Vec::len)) {
        flags |= MF_HAS_NORMALS;
    }
    if has(m.uvs.as_ref().map(Vec::len)) {
        flags |= MF_HAS_UV;
    }
    if has(m.colors.as_ref().map(Vec::len)) {
        flags |= MF_HAS_COLORS;
    }
    if has(m.tangents.as_ref().map(Vec::len)) {
        flags |= MF_HAS_TANGENTS;
    }
    flags
}

/// Fingerprint of everything that must stay identical for an in-place mesh BLAS refit (`UPDATE` mode):
/// mesh counts, per-mesh vertex/index counts, attribute presence flags, index buffers, points, splats, textures, and `point_size`.
fn mesh_topology_hash(scene: &Scene, point_size: f32) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = fnv_step(h, scene.meshes.len() as u64);
    for m in &scene.meshes {
        h = fnv_step(h, m.positions.len() as u64);
        h = fnv_step(h, m.indices.len() as u64);
        h = fnv_step(h, u64::from(mesh_flags(m)));
        for &idx in &m.indices {
            h = fnv_step(h, u64::from(idx));
        }
    }
    h = fnv_step(h, scene.points.len() as u64);
    for p in &scene.points {
        h = fnv_step(h, p.positions.len() as u64);
        let stride = (p.positions.len() / 128).max(1);
        for q in p.positions.iter().step_by(stride) {
            for c in q {
                h = fnv_step(h, u64::from(c.to_bits()));
            }
        }
        h = fnv_step(h, u64::from(p.colors.is_some()));
    }
    h = fnv_step(h, scene.splats.len() as u64);
    for sp in &scene.splats {
        let n = sp
            .positions
            .len()
            .min(sp.scales.len())
            .min(sp.rotations.len())
            .min(sp.opacities.len())
            .min(sp.colors.len());
        h = fnv_step(h, n as u64);
        let stride = (n / 128).max(1);
        for i in (0..n).step_by(stride) {
            for c in sp.positions[i].into_iter().chain(sp.scales[i]).chain(sp.rotations[i]).chain(sp.colors[i]) {
                h = fnv_step(h, u64::from(c.to_bits()));
            }
            h = fnv_step(h, u64::from(sp.opacities[i].to_bits()));
        }
        for c in sp.origin {
            h = fnv_step(h, c.to_bits());
        }
    }
    h = fnv_step(h, scene.textures.len() as u64);
    for t in &scene.textures {
        h = fnv_step(h, u64::from(t.width) << 32 | u64::from(t.height));
        h = fnv_step(h, t.rgba8.len() as u64);
        let stride = (t.rgba8.len() / 256).max(1);
        for b in t.rgba8.iter().step_by(stride) {
            h = fnv_step(h, u64::from(*b));
        }
        h = fnv_step(h, u64::from(t.srgb));
    }
    fnv_step(h, u64::from(point_size.to_bits()))
}

fn pack_vertex(out: &mut [u8], v: [f32; 16]) {
    out.copy_from_slice(bytemuck::cast_slice(&v));
}

fn pack_all_mesh_vertices(scene: &Scene, meshes: &[MeshGpu], dst: &mut [u8]) {
    for (m, g) in scene.meshes.iter().zip(meshes) {
        if g.tris == 0 {
            continue;
        }
        let base = g.vertex_base as usize * VERTEX_STRIDE as usize;
        for (i, p) in m.positions.iter().enumerate() {
            let n = if g.flags & MF_HAS_NORMALS != 0 { m.normals.as_ref().unwrap()[i] } else { [0.0; 3] };
            let uv = if g.flags & MF_HAS_UV != 0 { m.uvs.as_ref().unwrap()[i] } else { [0.0; 2] };
            let t = if g.flags & MF_HAS_TANGENTS != 0 { m.tangents.as_ref().unwrap()[i] } else { [0.0; 4] };
            let c = if g.flags & MF_HAS_COLORS != 0 { m.colors.as_ref().unwrap()[i] } else { [1.0; 4] };
            let o = base + i * VERTEX_STRIDE as usize;
            pack_vertex(
                &mut dst[o..o + 64],
                [p[0], p[1], p[2], uv[0], n[0], n[1], n[2], uv[1], t[0], t[1], t[2], t[3], c[0], c[1], c[2], c[3]],
            );
        }
    }
}

impl GpuGeometry {
    pub fn build_with_update(
        dev: &Arc<DevShared>,
        scene: &Scene,
        point_size: f32,
        allow_update: bool,
    ) -> Result<GpuGeometry, RenderError> {
        let key = GeomKey::of(scene, point_size);
        let topology_hash = mesh_topology_hash(scene, point_size);
        let mut notes = Vec::new();

        // ---- meshes ----
        let mut meshes: Vec<MeshGpu> = Vec::with_capacity(scene.meshes.len());
        let mut total_v: u64 = 0;
        let mut total_i: u64 = 0;
        for m in &scene.meshes {
            let usable = m.indices.len() >= 3 && !m.positions.is_empty();
            let (vb, ib) = (total_v, total_i);
            if usable {
                total_v += m.positions.len() as u64;
                total_i += (m.indices.len() / 3 * 3) as u64;
            }
            if total_v > u64::from(u32::MAX) / 2 || total_i > u64::from(u32::MAX) / 2 {
                return Err(RenderError::Unsupported("scene exceeds 2^31 vertices or indices".into()));
            }
            let flags = mesh_flags(m);
            meshes.push(MeshGpu {
                vertex_base: vb as u32,
                vertex_count: if usable { m.positions.len() as u32 } else { 0 },
                index_base: ib as u32,
                flags,
                tris: if usable { (m.indices.len() / 3) as u32 } else { 0 },
                bounds: m.bounds(),
                blas: None,
            });
        }
        let vbytes = total_v * VERTEX_STRIDE;
        let ibytes = total_i * 4;
        if vbytes > dev.info.max_storage_range || ibytes > dev.info.max_storage_range {
            return Err(RenderError::Unsupported(format!(
                "scene geometry ({} MiB vertices, {} MiB indices) exceeds the device storage buffer limit ({} MiB)",
                vbytes >> 20,
                ibytes >> 20,
                dev.info.max_storage_range >> 20
            )));
        }

        let mut repaired = 0usize;
        let verts = upload_buffer(
            dev,
            vbytes.max(16),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            "vertices",
            16,
            |dst| pack_all_mesh_vertices(scene, &meshes, dst),
        )?;
        let indices = upload_buffer(
            dev,
            ibytes.max(16),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            "indices",
            16,
            |dst| {
                for (m, g) in scene.meshes.iter().zip(&meshes) {
                    if g.tris == 0 {
                        continue;
                    }
                    let nv = m.positions.len() as u32;
                    let base = g.index_base as usize * 4;
                    for (k, &idx) in m.indices[..g.tris as usize * 3].iter().enumerate() {
                        let v = if idx < nv {
                            idx
                        } else {
                            repaired += 1;
                            0
                        };
                        dst[base + k * 4..base + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            },
        )?;
        if repaired > 0 {
            notes.push(format!("{repaired} out-of-range triangle indices were replaced by vertex 0"));
        }

        // ---- points ----
        let mut points: Vec<PointsGpu> = Vec::with_capacity(scene.points.len());
        let mut total_p: u64 = 0;
        let mut any_colors = false;
        for p in &scene.points {
            let has_colors = p.colors.as_ref().map(Vec::len) == Some(p.positions.len());
            any_colors |= has_colors && !p.positions.is_empty();
            points.push(PointsGpu {
                aabb_base: total_p as u32,
                count: p.positions.len() as u32,
                has_colors,
                bounds: p.bounds(),
                blas: None,
            });
            total_p += p.positions.len() as u64;
            if total_p > u64::from(u32::MAX) / 8 {
                return Err(RenderError::Unsupported("point sets exceed 2^29 points".into()));
            }
        }
        let aabb_bytes = total_p * 24;
        if aabb_bytes > dev.info.max_storage_range {
            return Err(RenderError::Unsupported(format!(
                "point sets ({} MiB of AABBs) exceed the device storage buffer limit ({} MiB)",
                aabb_bytes >> 20,
                dev.info.max_storage_range >> 20
            )));
        }
        let aabbs = upload_buffer(
            dev,
            aabb_bytes.max(24),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            "point aabbs",
            16,
            |dst| {
                for (p, g) in scene.points.iter().zip(&points) {
                    if p.positions.is_empty() {
                        continue;
                    }
                    let mut lo = [f32::INFINITY; 3];
                    let mut hi = [f32::NEG_INFINITY; 3];
                    for q in &p.positions {
                        for k in 0..3 {
                            lo[k] = lo[k].min(q[k]);
                            hi[k] = hi[k].max(q[k]);
                        }
                    }
                    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
                    let diag = if diag.is_finite() && diag > 0.0 { diag } else { 1.0 };
                    let r = (0.4 * diag / (p.positions.len() as f32).sqrt() * (point_size.max(0.5) / 10.0))
                        .clamp(diag * 1e-5, diag * 0.05);
                    let base = g.aabb_base as usize * 24;
                    for (i, q) in p.positions.iter().enumerate() {
                        let a = [q[0] - r, q[1] - r, q[2] - r, q[0] + r, q[1] + r, q[2] + r];
                        dst[base + i * 24..base + i * 24 + 24].copy_from_slice(bytemuck::cast_slice(&a));
                    }
                }
            },
        )?;
        let pc_bytes = if any_colors { total_p * 16 } else { 16 };
        let pcolors = upload_buffer(dev, pc_bytes, vk::BufferUsageFlags::STORAGE_BUFFER, "point colours", 16, |dst| {
            if !any_colors {
                dst.fill(0);
                return;
            }
            for (p, g) in scene.points.iter().zip(&points) {
                if !g.has_colors {
                    // Fill white for point sets without colours.
                    let base = g.aabb_base as usize * 16;
                    for i in 0..g.count as usize {
                        dst[base + i * 16..base + i * 16 + 16].copy_from_slice(bytemuck::cast_slice(&[1.0f32; 4]));
                    }
                    continue;
                }
                let cols = p.colors.as_ref().unwrap();
                let base = g.aabb_base as usize * 16;
                for (i, c) in cols.iter().enumerate() {
                    dst[base + i * 16..base + i * 16 + 16].copy_from_slice(bytemuck::cast_slice(c));
                }
            }
        })?;

        // ---- splats (ellipsoid AABB BLAS for secondary rays & shadows) ----
        let mut splats: Vec<SplatsGpu> = Vec::with_capacity(scene.splats.len());
        let mut total_sp: u64 = 0;
        for sp in &scene.splats {
            let n = sp
                .positions
                .len()
                .min(sp.scales.len())
                .min(sp.rotations.len())
                .min(sp.opacities.len())
                .min(sp.colors.len());
            splats.push(SplatsGpu { base: total_sp as u32, count: n as u32, bounds: sp.bounds(), blas: None });
            total_sp += n as u64;
        }
        let splat_data = upload_buffer(
            dev,
            (total_sp * 64).max(64),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            "splat data",
            16,
            |dst| {
                if total_sp == 0 {
                    dst.fill(0);
                    return;
                }
                for (sp, g) in scene.splats.iter().zip(&splats) {
                    let base = g.base as usize * 64;
                    for i in 0..g.count as usize {
                        let p = sp.positions[i];
                        let op = if sp.opacities[i].is_finite() { sp.opacities[i].clamp(0.0, 1.0) } else { 0.0 };
                        let sc = sp.scales[i].map(|v| if v.is_finite() { v.abs().max(1e-6) } else { 1e-6 });
                        let k = if op > 0.004 { (2.0 * (op / 0.004).ln()).sqrt().clamp(0.5, 3.0) } else { 0.0 };
                        let q = sp.rotations[i];
                        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                        let q = if qn.is_finite() && qn > 1e-8 { q.map(|c| c / qn) } else { [1.0, 0.0, 0.0, 0.0] };
                        let col = sp.colors[i].map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
                        let rec: [f32; 16] = [
                            p[0], p[1], p[2], op, sc[0], sc[1], sc[2], k, q[0], q[1], q[2], q[3], col[0], col[1],
                            col[2], 0.0,
                        ];
                        dst[base + i * 64..base + i * 64 + 64].copy_from_slice(bytemuck::cast_slice(&rec));
                    }
                }
            },
        )?;
        let splat_aabbs = upload_buffer(
            dev,
            (total_sp * 24).max(24),
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            "splat aabbs",
            16,
            |dst| {
                if total_sp == 0 {
                    dst.fill(0);
                    return;
                }
                for (sp, g) in scene.splats.iter().zip(&splats) {
                    let base = g.base as usize * 24;
                    for i in 0..g.count as usize {
                        let p = sp.positions[i];
                        let op = if sp.opacities[i].is_finite() { sp.opacities[i].clamp(0.0, 1.0) } else { 0.0 };
                        let sc = sp.scales[i].map(|v| if v.is_finite() { v.abs().max(1e-6) } else { 1e-6 });
                        let k = if op > 0.004 { (2.0 * (op / 0.004).ln()).sqrt().clamp(0.5, 3.0) } else { 0.0 };
                        let q = sp.rotations[i];
                        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                        let [r, x, y, z] =
                            if qn.is_finite() && qn > 1e-8 { q.map(|c| c / qn) } else { [1.0, 0.0, 0.0, 0.0] };
                        // Tight AABB of rotated ellipsoid: half-extent along each axis is Euclidean norm of row of R * diag(k * sc).
                        let row0 = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y)];
                        let row1 = [2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x)];
                        let row2 = [2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y)];
                        let ext = |row: [f32; 3]| {
                            k * ((row[0] * sc[0]).powi(2) + (row[1] * sc[1]).powi(2) + (row[2] * sc[2]).powi(2)).sqrt()
                        };
                        let (hx, hy, hz) = (ext(row0), ext(row1), ext(row2));
                        let a = [p[0] - hx, p[1] - hy, p[2] - hz, p[0] + hx, p[1] + hy, p[2] + hz];
                        dst[base + i * 24..base + i * 24 + 24].copy_from_slice(bytemuck::cast_slice(&a));
                    }
                }
            },
        )?;

        // ---- textures ----
        let mut textures: Vec<Image> = Vec::with_capacity(scene.textures.len() + 1);
        let mk = |w: u32, h: u32, srgb: bool, data: &[u8], name: &str| -> Result<Image, RenderError> {
            let fmt = if srgb { vk::Format::R8G8B8A8_SRGB } else { vk::Format::R8G8B8A8_UNORM };
            let img =
                Image::new(dev, w, h, fmt, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST, name)?;
            upload_to_image(dev, &img, data)?;
            Ok(img)
        };
        textures.push(mk(1, 1, false, &[255, 255, 255, 255], "dummy texture")?);
        for t in &scene.textures {
            let ok = t.width > 0
                && t.height > 0
                && t.width.max(t.height) <= dev.info.max_image_dim
                && t.rgba8.len() == (t.width as usize) * (t.height as usize) * 4;
            if ok {
                textures.push(mk(t.width, t.height, t.srgb, &t.rgba8, &t.name)?);
            } else {
                notes.push(format!(
                    "texture '{}' is invalid ({}x{}, {} bytes); replaced by white",
                    t.name,
                    t.width,
                    t.height,
                    t.rgba8.len()
                ));
                textures.push(mk(1, 1, false, &[255, 255, 255, 255], "invalid texture")?);
            }
        }

        // ---- BLAS ----
        let mut inputs: Vec<BlasGeom> = Vec::new();
        enum Slot {
            Mesh(usize),
            Points(usize),
            Splats(usize),
        }
        let mut slots: Vec<Slot> = Vec::new();
        for (i, g) in meshes.iter().enumerate() {
            if g.tris > 0 {
                inputs.push(BlasGeom::Triangles {
                    vertex_addr: verts.addr + u64::from(g.vertex_base) * VERTEX_STRIDE,
                    vertex_count: scene.meshes[i].positions.len() as u32,
                    vertex_stride: VERTEX_STRIDE,
                    index_addr: indices.addr + u64::from(g.index_base) * 4,
                    tri_count: g.tris,
                });
                slots.push(Slot::Mesh(i));
            }
        }
        for (i, g) in points.iter().enumerate() {
            if g.count > 0 {
                inputs.push(BlasGeom::Aabbs {
                    addr: aabbs.addr + u64::from(g.aabb_base) * 24,
                    count: g.count,
                    opaque: true,
                });
                slots.push(Slot::Points(i));
            }
        }
        for (i, g) in splats.iter().enumerate() {
            if g.count > 0 {
                inputs.push(BlasGeom::Aabbs {
                    addr: splat_aabbs.addr + u64::from(g.base) * 24,
                    count: g.count,
                    opaque: false,
                });
                slots.push(Slot::Splats(i));
            }
        }
        let (built, update_scratch) = build_blas_batch_with_options(dev, &inputs, allow_update)?;
        for (slot, a) in slots.into_iter().zip(built) {
            match slot {
                Slot::Mesh(i) => meshes[i].blas = Some(a),
                Slot::Points(i) => points[i].blas = Some(a),
                Slot::Splats(i) => splats[i].blas = Some(a),
            }
        }
        let verts_staging = if allow_update && vbytes > 0 {
            Some(Buffer::new(
                dev,
                vbytes.max(16),
                vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::CpuToGpu,
                "vertices refit staging",
                16,
            )?)
        } else {
            None
        };
        Ok(GpuGeometry {
            key,
            verts,
            indices,
            aabbs,
            pcolors,
            splat_data,
            meshes,
            points,
            splats,
            textures,
            notes,
            updatable: allow_update,
            topology_hash,
            update_scratch,
            verts_staging,
        })
    }

    /// True when `scene` has at least one triangle mesh and the exact same mesh topology, point/splat/texture layout,
    /// and `point_size` as this cached geometry (only mesh vertex positions/normals/attributes changed).
    pub fn matches_mesh_topology(&self, scene: &Scene, point_size: f32) -> bool {
        if scene.meshes.is_empty() || self.meshes.len() != scene.meshes.len() {
            return false;
        }
        if !self.meshes.iter().any(|m| m.tris > 0) {
            return false;
        }
        mesh_topology_hash(scene, point_size) == self.topology_hash
    }

    /// Upload deformed mesh vertices and refit all mesh BLASes in place (`UPDATE` mode) in one GPU submission with
    /// zero buffer allocations.
    pub fn refit_meshes(&mut self, dev: &Arc<DevShared>, scene: &Scene, new_key: GeomKey) -> Result<(), RenderError> {
        let staging = self.verts_staging.as_mut().expect("verts_staging allocated when updatable");
        let scratch = self.update_scratch.as_ref().expect("update_scratch allocated when updatable");
        {
            let dst = staging.mapped_mut()?;
            pack_all_mesh_vertices(scene, &self.meshes, dst);
        }
        let mut items: Vec<(vk::AccelerationStructureKHR, BlasGeom)> = Vec::new();
        for (m, g) in scene.meshes.iter().zip(self.meshes.iter_mut()) {
            g.bounds = m.bounds();
            if g.tris > 0
                && let Some(blas) = &g.blas
            {
                items.push((
                    blas.handle,
                    BlasGeom::Triangles {
                        vertex_addr: self.verts.addr + u64::from(g.vertex_base) * VERTEX_STRIDE,
                        vertex_count: g.vertex_count,
                        vertex_stride: VERTEX_STRIDE,
                        index_addr: self.indices.addr + u64::from(g.index_base) * 4,
                        tri_count: g.tris,
                    },
                ));
            }
        }
        let copy_size = staging.size.min(self.verts.size);
        let staging_buf = staging.buf;
        let verts_buf = self.verts.buf;
        dev.one_shot(|cb| {
            unsafe {
                dev.device.cmd_copy_buffer(
                    cb,
                    staging_buf,
                    verts_buf,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: copy_size }],
                );
                let b = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                dev.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::DependencyFlags::empty(),
                    &[b],
                    &[],
                    &[],
                );
            }
            record_refit_blas_batch(dev, cb, &items, scratch);
            Ok(())
        })?;
        self.key = new_key;
        Ok(())
    }
}
