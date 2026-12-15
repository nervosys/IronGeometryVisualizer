//! Shared bounded decoders and scene builders for regular 2D/3D image-volume readers (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`).

use flate2::read::{GzDecoder, ZlibDecoder};
use igv_scene::{ImageVolume, LoadError, MeshData, PbrMaterial, ScalarArray, ScalarLocation, Scene, Texture};
use std::io::Read;
use std::path::{Component, Path};

pub(crate) const MAX_VOXELS: usize = 64_000_000;
pub(crate) const MAX_COMPONENTS: usize = 16;
pub(crate) const MAX_RAW_BYTES: usize = 512 * 1024 * 1024;
const MAX_SHELL_FACE_DIV: usize = 128;
const MAX_2D_MESH_DIM: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl ScalarType {
    pub fn byte_size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

pub(crate) fn decode_raw(bytes: &[u8], ty: ScalarType, big_endian: bool, count: usize) -> Result<Vec<f32>, String> {
    let elem = ty.byte_size();
    let need = count.checked_mul(elem).ok_or_else(|| "scalar array byte size overflows".to_string())?;
    if need > MAX_RAW_BYTES {
        return Err(format!("scalar array ({need} bytes) exceeds {} MiB limit", MAX_RAW_BYTES >> 20));
    }
    if bytes.len() < need {
        return Err(format!("truncated scalar data: need {need} bytes, got {}", bytes.len()));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| "scalar array allocation failed".to_string())?;
    let src = &bytes[..need];
    match ty {
        ScalarType::I8 => {
            for &b in src {
                out.push(f32::from(b as i8));
            }
        }
        ScalarType::U8 => {
            for &b in src {
                out.push(f32::from(b));
            }
        }
        ScalarType::I16 => {
            for c in src.as_chunks::<2>().0 {
                let v = if big_endian { i16::from_be_bytes([c[0], c[1]]) } else { i16::from_le_bytes([c[0], c[1]]) };
                out.push(f32::from(v));
            }
        }
        ScalarType::U16 => {
            for c in src.as_chunks::<2>().0 {
                let v = if big_endian { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) };
                out.push(f32::from(v));
            }
        }
        ScalarType::I32 => {
            for c in src.as_chunks::<4>().0 {
                let b = [c[0], c[1], c[2], c[3]];
                let v = if big_endian { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) };
                out.push(v as f32);
            }
        }
        ScalarType::U32 => {
            for c in src.as_chunks::<4>().0 {
                let b = [c[0], c[1], c[2], c[3]];
                let v = if big_endian { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) };
                out.push(v as f32);
            }
        }
        ScalarType::I64 => {
            for c in src.as_chunks::<8>().0 {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                let v = if big_endian { i64::from_be_bytes(b) } else { i64::from_le_bytes(b) };
                out.push(v as f32);
            }
        }
        ScalarType::U64 => {
            for c in src.as_chunks::<8>().0 {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                let v = if big_endian { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) };
                out.push(v as f32);
            }
        }
        ScalarType::F32 => {
            for c in src.as_chunks::<4>().0 {
                let b = [c[0], c[1], c[2], c[3]];
                out.push(if big_endian { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) });
            }
        }
        ScalarType::F64 => {
            for c in src.as_chunks::<8>().0 {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                let v = if big_endian { f64::from_be_bytes(b) } else { f64::from_le_bytes(b) };
                out.push(v as f32);
            }
        }
    }
    Ok(out)
}

pub(crate) fn decode_raw_f64(bytes: &[u8], ty: ScalarType, big_endian: bool, count: usize) -> Result<Vec<f64>, String> {
    let elem = ty.byte_size();
    let need = count.checked_mul(elem).ok_or_else(|| "coordinate array byte size overflows".to_string())?;
    if need > MAX_RAW_BYTES {
        return Err(format!("coordinate array ({need} bytes) exceeds {} MiB limit", MAX_RAW_BYTES >> 20));
    }
    if bytes.len() < need {
        return Err(format!("truncated coordinate data: need {need} bytes, got {}", bytes.len()));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| "coordinate array allocation failed".to_string())?;
    let src = &bytes[..need];
    match ty {
        ScalarType::I8 => src.iter().for_each(|&b| out.push(f64::from(b as i8))),
        ScalarType::U8 => src.iter().for_each(|&b| out.push(f64::from(b))),
        ScalarType::I16 => {
            for c in src.as_chunks::<2>().0 {
                let v = if big_endian { i16::from_be_bytes([c[0], c[1]]) } else { i16::from_le_bytes([c[0], c[1]]) };
                out.push(f64::from(v));
            }
        }
        ScalarType::U16 => {
            for c in src.as_chunks::<2>().0 {
                let v = if big_endian { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) };
                out.push(f64::from(v));
            }
        }
        ScalarType::I32 => {
            for c in src.as_chunks::<4>().0 {
                let b = [c[0], c[1], c[2], c[3]];
                out.push(f64::from(if big_endian { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) }));
            }
        }
        ScalarType::U32 => {
            for c in src.as_chunks::<4>().0 {
                let b = [c[0], c[1], c[2], c[3]];
                out.push(f64::from(if big_endian { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }));
            }
        }
        ScalarType::I64 => {
            for c in src.as_chunks::<8>().0 {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                out.push((if big_endian { i64::from_be_bytes(b) } else { i64::from_le_bytes(b) }) as f64);
            }
        }
        ScalarType::U64 => {
            for c in src.as_chunks::<8>().0 {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                out.push((if big_endian { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) }) as f64);
            }
        }
        ScalarType::F32 => {
            for c in src.as_chunks::<4>().0 {
                let b = [c[0], c[1], c[2], c[3]];
                out.push(f64::from(if big_endian { f32::from_be_bytes(b) } else { f32::from_le_bytes(b) }));
            }
        }
        ScalarType::F64 => {
            for c in src.as_chunks::<8>().0 {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                out.push(if big_endian { f64::from_be_bytes(b) } else { f64::from_le_bytes(b) });
            }
        }
    }
    Ok(out)
}

pub(crate) fn decode_ascii_f64(text: &str, count: usize) -> Result<Vec<f64>, String> {
    if count > MAX_VOXELS.saturating_mul(MAX_COMPONENTS) {
        return Err("ASCII coordinate array exceeds element limit".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| "ASCII coordinate allocation failed".to_string())?;
    for tok in text.split_ascii_whitespace().take(count) {
        let v = tok.parse::<f64>().map_err(|_| format!("invalid ASCII number '{tok}'"))?;
        out.push(v);
    }
    if out.len() < count {
        return Err(format!("truncated ASCII coordinate data: need {count} values, got {}", out.len()));
    }
    Ok(out)
}

pub(crate) fn decode_ascii_floats(text: &str, count: usize) -> Result<Vec<f32>, String> {
    if count > MAX_VOXELS.saturating_mul(MAX_COMPONENTS) {
        return Err("ASCII scalar array exceeds element limit".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| "ASCII scalar allocation failed".to_string())?;
    for tok in text.split_ascii_whitespace().take(count) {
        let v = tok.parse::<f64>().map_err(|_| format!("invalid ASCII number '{tok}'"))?;
        out.push(v as f32);
    }
    if out.len() < count {
        return Err(format!("truncated ASCII scalar data: need {count} values, got {}", out.len()));
    }
    Ok(out)
}

pub(crate) fn decompress_zlib_bounded(bytes: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut dec = ZlibDecoder::new(bytes).take(max_out as u64 + 1);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(|e| format!("zlib decompression failed: {e}"))?;
    if out.len() > max_out {
        return Err(format!("zlib payload exceeds {} MiB safety limit", max_out >> 20));
    }
    Ok(out)
}

pub(crate) fn decompress_gzip_bounded(bytes: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut dec = GzDecoder::new(bytes).take(max_out as u64 + 1);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(|e| format!("gzip decompression failed: {e}"))?;
    if out.len() > max_out {
        return Err(format!("gzip payload exceeds {} MiB safety limit", max_out >> 20));
    }
    Ok(out)
}

struct BoundedWriter {
    out: Vec<u8>,
    limit: usize,
}

impl std::io::Write for BoundedWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.out.len().saturating_add(buf.len()) > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("xz payload exceeds {} MiB safety limit", self.limit >> 20),
            ));
        }
        self.out.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn decompress_xz_bounded(bytes: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut writer = BoundedWriter { out: Vec::new(), limit: max_out };
    let mut cursor = std::io::Cursor::new(bytes);
    lzma_rs::xz_decompress(&mut cursor, &mut writer).map_err(|e| format!("xz/LZMA decompression failed: {e}"))?;
    Ok(writer.out)
}

/// Decode standard Base64, supporting VTK XML's concatenated `[base64(header)][base64(body)]` format where `=`
/// padding can terminate a 4-char quantum in the middle of the stream.
pub(crate) fn decode_base64_stream(text: &str, max_out: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut q = [0u8; 4];
    let mut qlen = 0usize;
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            b'=' => Some(64),
            _ => None,
        }
    };
    for b in text.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let v = val(b).ok_or_else(|| format!("invalid base64 byte 0x{b:02x}"))?;
        q[qlen] = v;
        qlen += 1;
        if qlen == 4 {
            if q[0] == 64 || q[1] == 64 {
                return Err("misplaced base64 padding".into());
            }
            let emit = if q[2] == 64 {
                if q[3] != 64 {
                    return Err("invalid base64 padding".into());
                }
                1
            } else if q[3] == 64 {
                2
            } else {
                3
            };
            if out.len().saturating_add(emit) > max_out {
                return Err(format!("base64 payload exceeds {} MiB safety limit", max_out >> 20));
            }
            let b0 = (q[0] << 2) | (q[1] >> 4);
            out.push(b0);
            if emit >= 2 {
                let b1 = (q[1] << 4) | (q[2] >> 2);
                out.push(b1);
            }
            if emit == 3 {
                let b2 = (q[2] << 6) | q[3];
                out.push(b2);
            }
            qlen = 0;
        }
    }
    if qlen != 0 {
        // Tolerate trailing unpadded valid 2- or 3-char groups.
        if qlen >= 2 && q[0] < 64 && q[1] < 64 && out.len() < max_out {
            out.push((q[0] << 2) | (q[1] >> 4));
            if qlen == 3 && q[2] < 64 && out.len() < max_out {
                out.push((q[1] << 4) | (q[2] >> 2));
            }
        } else {
            return Err("truncated base64 stream".into());
        }
    }
    Ok(out)
}

/// Safely read a sibling data file referenced by a `.mhd` or `.nhdr` header (blocks path traversal).
pub(crate) fn read_sibling_data(header_path: &Path, rel: &str, max_bytes: usize) -> Result<Vec<u8>, LoadError> {
    let rel = rel.trim();
    if rel.is_empty() {
        return Err(LoadError::Parse("empty external data filename".into()));
    }
    let p = Path::new(rel);
    if !p.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
        return Err(LoadError::Parse(format!("disallowed external data path '{rel}'")));
    }
    let base = header_path.parent().unwrap_or_else(|| Path::new(""));
    let full = base.join(p);
    let meta = std::fs::metadata(&full).map_err(|e| crate::map_io(&e, &full))?;
    if meta.len() as usize > max_bytes {
        return Err(LoadError::Parse(format!(
            "external data file '{}' ({} MiB) exceeds {} MiB limit",
            full.display(),
            meta.len() >> 20,
            max_bytes >> 20
        )));
    }
    std::fs::read(&full).map_err(|e| crate::map_io(&e, &full))
}

/// Build an [`igv_scene::Scene`] from a regular 2D or 3D image volume.
///
/// - For 3D volumes (`dims >= [2, 2, 2]`): attaches an [`ImageVolume`] for direct zero-resampling GPU volume
///   rendering (`-v`) AND builds a 6-face outer boundary surface mesh (`shell_mesh = Some(0)`) carrying all point and
///   cell arrays (automatically hidden while `-v` is active).
/// - For 2D images (`dims[2] == 1`, `dims[0] >= 2`, `dims[1] >= 2`): builds an XY planar mesh with point/cell arrays
///   and, when the first point array is 3- or 4-component colour data, attaches an unlit RGBA8 texture so default
///   viewing shows the RGB image while `-s` colormaps the scalar array.
pub(crate) fn build_volume_scene(
    stem: &str,
    format_name: &str,
    dims: [u32; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    scalars: Vec<ScalarArray>,
    provenance_line: String,
) -> Result<Scene, LoadError> {
    if dims[0] < 2 || dims[1] < 2 || dims[2] == 0 {
        return Err(LoadError::Parse(format!("{format_name}: unsupported grid dimensions {dims:?}")));
    }
    if spacing.iter().any(|&s| !s.is_finite() || s <= 0.0) || origin.iter().any(|&o| !o.is_finite()) {
        return Err(LoadError::Parse(format!("{format_name}: non-finite or non-positive origin/spacing")));
    }

    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), format_name.into());
    scene.metadata.insert("dimensions".into(), format!("{}x{}x{}", dims[0], dims[1], dims[2]));
    scene.provenance.push(provenance_line);

    if dims[2] == 1 {
        build_2d_scene(&mut scene, stem, [dims[0], dims[1]], origin, spacing, scalars);
    } else {
        let shell = build_3d_shell(stem, dims, origin, spacing, &scalars);
        let shell_mesh = if !shell.positions.is_empty() && !shell.indices.is_empty() {
            scene.add_mesh(shell, None);
            Some(0)
        } else {
            None
        };
        scene.add_image_volume(ImageVolume { name: stem.to_string(), dims, origin, spacing, scalars, shell_mesh });
    }
    scene.touch();
    Ok(scene)
}

fn build_2d_scene(
    scene: &mut Scene,
    stem: &str,
    dims: [u32; 2],
    origin: [f64; 3],
    spacing: [f64; 3],
    scalars: Vec<ScalarArray>,
) {
    let (nx, ny) = (dims[0] as usize, dims[1] as usize);
    let max_x = origin[0] + spacing[0] * (nx - 1) as f64;
    let max_y = origin[1] + spacing[1] * (ny - 1) as f64;
    let center = [0.5 * (origin[0] + max_x), 0.5 * (origin[1] + max_y), origin[2]];

    // If the primary point array has 3 or 4 channels, bake an unlit RGBA8 texture so default viewing renders the RGB image.
    let mut material_idx = None;
    if let Some(first) =
        scalars.iter().find(|s| s.location == ScalarLocation::Point && (s.components == 3 || s.components == 4))
    {
        let c = first.components as usize;
        if first.values.len() == nx * ny * c {
            let peak = first.values.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max);
            let scale = if peak > 1.0 { 1.0 } else { 255.0 };
            let byte = |v: f32| (v * scale).round().clamp(0.0, 255.0) as u8;
            let mut rgba8 = Vec::with_capacity(nx * ny * 4);
            for j in 0..ny {
                let sj = ny - 1 - j;
                for i in 0..nx {
                    let base = (i + nx * sj) * c;
                    rgba8.push(byte(first.values[base]));
                    rgba8.push(byte(first.values[base + 1]));
                    rgba8.push(byte(first.values[base + 2]));
                    rgba8.push(if c == 4 { byte(first.values[base + 3]) } else { 255 });
                }
            }
            scene.textures.push(Texture { name: stem.into(), width: dims[0], height: dims[1], srgb: true, rgba8 });
            scene.materials.push(PbrMaterial {
                name: stem.into(),
                base_color: [1.0; 4],
                base_color_texture: Some(0),
                double_sided: true,
                unlit: true,
                ..Default::default()
            });
            material_idx = Some(0);
        }
    }

    // Build a planar mesh (strided if huge) carrying all point & cell arrays.
    let step_x = (nx - 1).div_ceil(MAX_2D_MESH_DIM).max(1);
    let step_y = (ny - 1).div_ceil(MAX_2D_MESH_DIM).max(1);
    let xs = sample_indices(nx, step_x);
    let ys = sample_indices(ny, step_y);
    let (mx, my) = (xs.len(), ys.len());

    let mut positions = Vec::with_capacity(mx * my);
    let mut uvs = Vec::with_capacity(mx * my);
    for &j in &ys {
        let y_world = origin[1] + spacing[1] * j as f64;
        let v_tex = 1.0 - j as f32 / (ny - 1) as f32;
        for &i in &xs {
            let x_world = origin[0] + spacing[0] * i as f64;
            let u_tex = i as f32 / (nx - 1) as f32;
            positions.push([(x_world - center[0]) as f32, (y_world - center[1]) as f32, 0.0]);
            uvs.push([u_tex, v_tex]);
        }
    }
    let mut indices = Vec::with_capacity((mx - 1) * (my - 1) * 6);
    for bj in 0..my - 1 {
        for bi in 0..mx - 1 {
            let a = (bi + mx * bj) as u32;
            let b = a + 1;
            let c = b + mx as u32;
            let d = c - 1;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let mut mesh_scalars = Vec::new();
    for arr in &scalars {
        let comps = arr.components.max(1) as usize;
        match arr.location {
            ScalarLocation::Point if arr.values.len() == nx * ny * comps => {
                let mut vals = Vec::with_capacity(mx * my * comps);
                for &j in &ys {
                    for &i in &xs {
                        let src = (i + nx * j) * comps;
                        vals.extend_from_slice(&arr.values[src..src + comps]);
                    }
                }
                mesh_scalars.push(ScalarArray { values: vals, ..arr.clone() });
            }
            ScalarLocation::Cell if arr.values.len() == (nx - 1) * (ny - 1) * comps => {
                let mut vals = Vec::with_capacity((mx - 1) * (my - 1) * 2 * comps);
                for &yj in ys.iter().take(my - 1) {
                    let cj = yj.min(ny - 2);
                    for &xi in xs.iter().take(mx - 1) {
                        let ci = xi.min(nx - 2);
                        let src = (ci + (nx - 1) * cj) * comps;
                        vals.extend_from_slice(&arr.values[src..src + comps]);
                        vals.extend_from_slice(&arr.values[src..src + comps]);
                    }
                }
                mesh_scalars.push(ScalarArray { values: vals, ..arr.clone() });
            }
            _ => {}
        }
    }

    let mesh = MeshData {
        name: stem.into(),
        origin: center,
        positions,
        normals: Some(vec![[0.0, 0.0, 1.0]; mx * my]),
        uvs: Some(uvs),
        indices,
        scalars: mesh_scalars,
        ..Default::default()
    };
    scene.add_mesh(mesh, material_idx);
}

fn sample_indices(n: usize, step: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..n).step_by(step).collect();
    if out.last().copied() != Some(n - 1) {
        out.push(n - 1);
    }
    out
}

/// Build one merged 6-face outer boundary mesh for a 3D regular grid (`dims >= [2, 2, 2]`) carrying all point and
/// cell scalar arrays.
fn build_3d_shell(
    stem: &str,
    dims: [u32; 3],
    origin: [f64; 3],
    spacing: [f64; 3],
    scalars: &[ScalarArray],
) -> MeshData {
    let d = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
    let center: [f64; 3] = std::array::from_fn(|a| origin[a] + 0.5 * spacing[a] * (d[a] - 1) as f64);
    let pos_of = |p: [usize; 3]| -> [f32; 3] {
        std::array::from_fn(|a| (origin[a] + spacing[a] * p[a] as f64 - center[a]) as f32)
    };
    let pt_idx = |p: [usize; 3]| p[0] + d[0] * (p[1] + d[1] * p[2]);
    let cell_idx = |c: [usize; 3]| c[0] + (d[0] - 1) * (c[1] + (d[1] - 1) * c[2]);

    let point_arrays: Vec<&ScalarArray> = scalars
        .iter()
        .filter(|s| {
            s.location == ScalarLocation::Point && s.values.len() == d[0] * d[1] * d[2] * s.components.max(1) as usize
        })
        .collect();
    let cell_arrays: Vec<&ScalarArray> = scalars
        .iter()
        .filter(|s| {
            s.location == ScalarLocation::Cell
                && s.values.len() == (d[0] - 1) * (d[1] - 1) * (d[2] - 1) * s.components.max(1) as usize
        })
        .collect();

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut point_vals: Vec<Vec<f32>> = point_arrays.iter().map(|_| Vec::new()).collect();
    let mut cell_vals: Vec<Vec<f32>> = cell_arrays.iter().map(|_| Vec::new()).collect();

    for axis in 0..3 {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        let su = (d[u] - 1).div_ceil(MAX_SHELL_FACE_DIV).max(1);
        let sv = (d[v] - 1).div_ceil(MAX_SHELL_FACE_DIV).max(1);
        let us = sample_indices(d[u], su);
        let vs = sample_indices(d[v], sv);
        let (nu, nv) = (us.len(), vs.len());

        for &side in &[0usize, d[axis] - 1] {
            let min_face = side == 0;
            let mut nrm = [0.0f32; 3];
            nrm[axis] = if min_face { -1.0 } else { 1.0 };
            let vbase = positions.len() as u32;

            for &jv in &vs {
                for &iu in &us {
                    let mut p = [0usize; 3];
                    p[axis] = side;
                    p[u] = iu;
                    p[v] = jv;
                    positions.push(pos_of(p));
                    normals.push(nrm);
                    let pi = pt_idx(p);
                    for (arr, dst) in point_arrays.iter().zip(point_vals.iter_mut()) {
                        let comps = arr.components.max(1) as usize;
                        dst.extend_from_slice(&arr.values[pi * comps..pi * comps + comps]);
                    }
                }
            }

            let cell_side = if min_face { 0 } else { d[axis] - 2 };
            for (bj, &vj) in vs.iter().enumerate().take(nv - 1) {
                let cv = vj.min(d[v] - 2);
                for (bi, &ui) in us.iter().enumerate().take(nu - 1) {
                    let cu = ui.min(d[u] - 2);
                    let a = vbase + (bi + nu * bj) as u32;
                    let b = a + 1;
                    let c = b + nu as u32;
                    let q = c - 1;
                    let tris = if min_face { [a, q, c, a, c, b] } else { [a, b, c, a, c, q] };
                    indices.extend_from_slice(&tris);

                    if !cell_arrays.is_empty() {
                        let mut cp = [0usize; 3];
                        cp[axis] = cell_side;
                        cp[u] = cu;
                        cp[v] = cv;
                        let ci = cell_idx(cp);
                        for (arr, dst) in cell_arrays.iter().zip(cell_vals.iter_mut()) {
                            let comps = arr.components.max(1) as usize;
                            let slice = &arr.values[ci * comps..ci * comps + comps];
                            dst.extend_from_slice(slice);
                            dst.extend_from_slice(slice);
                        }
                    }
                }
            }
        }
    }

    let mut out_scalars = Vec::with_capacity(point_arrays.len() + cell_arrays.len());
    for (arr, values) in point_arrays.into_iter().zip(point_vals) {
        out_scalars.push(ScalarArray { values, ..arr.clone() });
    }
    for (arr, values) in cell_arrays.into_iter().zip(cell_vals) {
        out_scalars.push(ScalarArray { values, ..arr.clone() });
    }

    MeshData {
        name: format!("{stem} surface"),
        origin: center,
        positions,
        normals: Some(normals),
        indices,
        scalars: out_scalars,
        ..Default::default()
    }
}
