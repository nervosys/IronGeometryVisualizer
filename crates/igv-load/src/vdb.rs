//! Pure-Rust OpenVDB (`.vdb`) reader supporting volumetric float/half-float grids and `PointDataGrid`.
//!
//! Decodes OpenVDB v220–v224+ 5-4-3 trees directly without external C++ or Blosc dependencies:
//! - Grid metadata, `UniformScaleMap` / `UniformScaleTranslateMap` / `ScaleMap` / `AffineMap` transforms
//! - Active-mask sparse compression (`COMPRESS_ACTIVE_MASK`, modes 0–6 including level-set interior sign masks),
//!   zlib (`COMPRESS_ZIP` via `flate2`), and pure-Rust Blosc (`COMPRESS_BLOSC`: LZ4, BloscLZ, memcpy, byte-unshuffle)
//! - Float / HalfFloat (`f16`) volumetric & level-set grids (e.g. `icosahedron.vdb`) into [`igv_scene::ImageVolume`]
//!   with `VDB.downsampling_factor` reader option support
//! - `PointDataGrid` (`Tree_ptdataidx32_5_4_3`, e.g. `sphere_points.vdb`) with Blosc-LZ4 voxel offset tables and
//!   `fxpt16` / `fxpt8` / `null` (`vec3s`) position arrays into [`igv_scene::PointData`]

use crate::vol_common::{MAX_RAW_BYTES, MAX_VOXELS, build_volume_scene};
use flate2::read::ZlibDecoder;
use glam::{DMat4, DVec3};
use igv_scene::{Aabb, Geometry, Instance, LoadError, PointData, ScalarArray, ScalarLocation, Scene};
use std::io::Read;
use std::path::Path;

const VDB_MAGIC: &[u8; 8] = b" BDV\x00\x00\x00\x00";
const COMP_ZIP: u32 = 0x1;
const COMP_ACTIVE_MASK: u32 = 0x2;
const COMP_BLOSC: u32 = 0x4;
const MAX_GRIDS: usize = 64;
const MAX_LEAVES: usize = 500_000;
const MAX_POINTS: usize = 20_000_000;

/// True when `path` has the `.vdb` extension.
pub(crate) fn is_vdb_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vdb"))
}

/// True when `hint` names the OpenVDB format (`vdb`, `openvdb`).
pub(crate) fn is_vdb_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("vdb") || h.eq_ignore_ascii_case("openvdb")
}

/// True when `bytes` starts with the OpenVDB 8-byte signature.
pub(crate) fn looks_like_vdb(bytes: &[u8]) -> bool {
    bytes.len() >= 64 && &bytes[0..8] == VDB_MAGIC
}

// ---------------------------------------------------------------------------
// Low-level readers & IEEE-754 f16 conversion
// ---------------------------------------------------------------------------

fn read_u16(b: &[u8], p: &mut usize) -> Result<u16, LoadError> {
    let s = b.get(*p..*p + 2).ok_or_else(|| LoadError::Parse("truncated VDB u16".into()))?;
    *p += 2;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(b: &[u8], p: &mut usize) -> Result<u32, LoadError> {
    let s = b.get(*p..*p + 4).ok_or_else(|| LoadError::Parse("truncated VDB u32".into()))?;
    *p += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32(b: &[u8], p: &mut usize) -> Result<i32, LoadError> {
    Ok(read_u32(b, p)? as i32)
}

fn read_u64(b: &[u8], p: &mut usize) -> Result<u64, LoadError> {
    let s = b.get(*p..*p + 8).ok_or_else(|| LoadError::Parse("truncated VDB u64".into()))?;
    *p += 8;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_i64(b: &[u8], p: &mut usize) -> Result<i64, LoadError> {
    Ok(read_u64(b, p)? as i64)
}

fn read_f32(b: &[u8], p: &mut usize) -> Result<f32, LoadError> {
    Ok(f32::from_bits(read_u32(b, p)?))
}

fn read_f64(b: &[u8], p: &mut usize) -> Result<f64, LoadError> {
    Ok(f64::from_bits(read_u64(b, p)?))
}

fn read_bytes<'a>(b: &'a [u8], p: &mut usize, n: usize) -> Result<&'a [u8], LoadError> {
    let end = p
        .checked_add(n)
        .filter(|&e| e <= b.len())
        .ok_or_else(|| LoadError::Parse("truncated VDB byte block".into()))?;
    let s = &b[*p..end];
    *p = end;
    Ok(s)
}

fn read_string(b: &[u8], p: &mut usize) -> Result<String, LoadError> {
    let len = read_u32(b, p)? as usize;
    if len > 65_536 {
        return Err(LoadError::Parse(format!("VDB string length {len} exceeds limit")));
    }
    let s = read_bytes(b, p, len)?;
    Ok(String::from_utf8_lossy(s).into_owned())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half float
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}

fn popcount_mask(mask: &[u8]) -> usize {
    mask.iter().map(|b| b.count_ones() as usize).sum()
}

fn for_each_set_bit(mask: &[u8], mut f: impl FnMut(usize)) {
    for (byte_i, &val) in mask.iter().enumerate() {
        let mut v = val;
        while v != 0 {
            let bit = v.trailing_zeros() as usize;
            f(byte_i * 8 + bit);
            v &= v - 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Blosc (LZ4 / BloscLZ / Zlib / memcpy + byte-unshuffle)
// ---------------------------------------------------------------------------

fn lz4_decompress_block(src: &[u8], max_out: usize) -> Result<Vec<u8>, LoadError> {
    let mut out = Vec::with_capacity(max_out.min(65_536));
    let mut i = 0usize;
    let n = src.len();
    while i < n {
        let token = src[i];
        i += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let ext = *src.get(i).ok_or_else(|| LoadError::Parse("truncated LZ4 literal length".into()))?;
                i += 1;
                lit_len = lit_len.saturating_add(ext as usize);
                if ext != 255 {
                    break;
                }
            }
        }
        let lit_end = i
            .checked_add(lit_len)
            .filter(|&e| e <= n)
            .ok_or_else(|| LoadError::Parse("truncated LZ4 literals".into()))?;
        if out.len().saturating_add(lit_len) > max_out {
            return Err(LoadError::Parse("LZ4 output exceeds expected block size".into()));
        }
        out.extend_from_slice(&src[i..lit_end]);
        i = lit_end;
        if i >= n {
            break;
        }
        if i + 2 > n {
            return Err(LoadError::Parse("truncated LZ4 match offset".into()));
        }
        let off = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
        i += 2;
        if off == 0 || off > out.len() {
            return Err(LoadError::Parse("invalid LZ4 match offset".into()));
        }
        let mut match_len = (token & 0x0F) as usize + 4;
        if (token & 0x0F) == 15 {
            loop {
                let ext = *src.get(i).ok_or_else(|| LoadError::Parse("truncated LZ4 match length".into()))?;
                i += 1;
                match_len = match_len.saturating_add(ext as usize);
                if ext != 255 {
                    break;
                }
            }
        }
        if out.len().saturating_add(match_len) > max_out {
            return Err(LoadError::Parse("LZ4 match exceeds expected block size".into()));
        }
        let start = out.len() - off;
        for k in 0..match_len {
            let b = out[start + k];
            out.push(b);
        }
    }
    Ok(out)
}

fn blosclz_decompress_block(src: &[u8], max_out: usize) -> Result<Vec<u8>, LoadError> {
    let mut out = Vec::with_capacity(max_out.min(65_536));
    let mut i = 0usize;
    let n = src.len();
    if n == 0 {
        return Ok(out);
    }
    while i < n {
        let ctrl = src[i] as usize;
        i += 1;
        if ctrl < 32 {
            let lit_len = ctrl + 1;
            let end = i
                .checked_add(lit_len)
                .filter(|&e| e <= n)
                .ok_or_else(|| LoadError::Parse("truncated BloscLZ literal run".into()))?;
            if out.len().saturating_add(lit_len) > max_out {
                return Err(LoadError::Parse("BloscLZ output overflow".into()));
            }
            out.extend_from_slice(&src[i..end]);
            i = end;
        } else {
            let mut len = ctrl >> 5;
            let mut ofs = (ctrl & 0x1F) << 8;
            if len == 7 {
                let ext = *src.get(i).ok_or_else(|| LoadError::Parse("truncated BloscLZ len".into()))? as usize;
                i += 1;
                len += ext;
            }
            let lo = *src.get(i).ok_or_else(|| LoadError::Parse("truncated BloscLZ ofs".into()))? as usize;
            i += 1;
            ofs += lo;
            if ofs == 0x1FFF {
                // Extended 16-bit offset (BloscLZ level 2)
                if i + 2 > n {
                    return Err(LoadError::Parse("truncated BloscLZ extended offset".into()));
                }
                ofs += u16::from_le_bytes([src[i], src[i + 1]]) as usize;
                i += 2;
            }
            let dist = ofs + 1;
            let match_len = len + 2;
            if dist > out.len() || out.len().saturating_add(match_len) > max_out {
                return Err(LoadError::Parse("invalid BloscLZ back-reference".into()));
            }
            let start = out.len() - dist;
            for k in 0..match_len {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
    Ok(out)
}

fn decompress_blosc_stream(codec: u8, src: &[u8], expected: usize) -> Result<Vec<u8>, LoadError> {
    if src.len() == expected {
        return Ok(src.to_vec());
    }
    match codec {
        0 => blosclz_decompress_block(src, expected),
        1 | 2 => lz4_decompress_block(src, expected),
        4 => {
            let dec = ZlibDecoder::new(src);
            let mut out = Vec::with_capacity(expected.min(65_536));
            dec.take(expected as u64 + 1)
                .read_to_end(&mut out)
                .map_err(|e| LoadError::Parse(format!("Blosc zlib decode error: {e}")))?;
            Ok(out)
        }
        other => Err(LoadError::Parse(format!("unsupported Blosc codec id {other}"))),
    }
}

fn blosc_decompress(block: &[u8]) -> Result<Vec<u8>, LoadError> {
    if block.len() < 16 {
        return Err(LoadError::Parse("truncated Blosc header".into()));
    }
    let flags = block[2];
    let typesize = (block[3] as usize).max(1);
    let nbytes = u32::from_le_bytes([block[4], block[5], block[6], block[7]]) as usize;
    let bsize = (u32::from_le_bytes([block[8], block[9], block[10], block[11]]) as usize).max(1);
    let cbytes = u32::from_le_bytes([block[12], block[13], block[14], block[15]]) as usize;
    if nbytes > MAX_RAW_BYTES || cbytes > block.len() {
        return Err(LoadError::Parse("Blosc block size out of bounds".into()));
    }
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    if (flags & 0x02) != 0 {
        // BLOSC_MEMCPYED (uncompressed)
        let end = (16 + nbytes).min(block.len());
        return Ok(block[16..end].to_vec());
    }
    let do_shuffle = (flags & 0x01) != 0;
    let split = (flags & 0x10) == 0;
    let codec = (flags >> 5) & 0x7;
    let nblocks = nbytes.div_ceil(bsize);
    if 16 + nblocks * 4 > block.len() {
        return Err(LoadError::Parse("truncated Blosc bstarts table".into()));
    }

    let mut out = Vec::with_capacity(nbytes);
    for bi in 0..nblocks {
        let bs = u32::from_le_bytes([
            block[16 + bi * 4],
            block[16 + bi * 4 + 1],
            block[16 + bi * 4 + 2],
            block[16 + bi * 4 + 3],
        ]) as usize;
        let expected_blk = bsize.min(nbytes - bi * bsize);
        let nelems = expected_blk / typesize;
        let rem = expected_blk % typesize;
        if split && nelems > 0 {
            let mut pos = bs;
            let mut streams = Vec::with_capacity(typesize);
            for _ in 0..typesize {
                if pos + 4 > block.len() {
                    return Err(LoadError::Parse("truncated Blosc stream size".into()));
                }
                let csz = i32::from_le_bytes([block[pos], block[pos + 1], block[pos + 2], block[pos + 3]]);
                pos += 4;
                if csz == 0 {
                    streams.push(vec![0u8; nelems]);
                } else if csz < 0 {
                    let run_len = (-csz) as usize;
                    if pos + run_len > block.len() {
                        return Err(LoadError::Parse("truncated Blosc negative stream".into()));
                    }
                    let mut s = vec![0u8; nelems];
                    s[..run_len.min(nelems)].copy_from_slice(&block[pos..pos + run_len.min(nelems)]);
                    pos += run_len;
                    streams.push(s);
                } else {
                    let csz = csz as usize;
                    if pos + csz > block.len() {
                        return Err(LoadError::Parse("truncated Blosc compressed stream".into()));
                    }
                    let dec = decompress_blosc_stream(codec, &block[pos..pos + csz], nelems)?;
                    pos += csz;
                    streams.push(dec);
                }
            }
            if do_shuffle {
                for e in 0..nelems {
                    for s in &streams {
                        out.push(*s.get(e).unwrap_or(&0));
                    }
                }
            } else {
                for s in &streams {
                    out.extend_from_slice(s);
                }
            }
            if rem > 0 && pos + rem <= block.len() {
                out.extend_from_slice(&block[pos..pos + rem]);
            }
        } else {
            if bs + 4 > block.len() {
                return Err(LoadError::Parse("truncated Blosc block size".into()));
            }
            let csz = u32::from_le_bytes([block[bs], block[bs + 1], block[bs + 2], block[bs + 3]]) as usize;
            let start = bs + 4;
            if start + csz > block.len() {
                return Err(LoadError::Parse("truncated Blosc non-split payload".into()));
            }
            let raw = decompress_blosc_stream(codec, &block[start..start + csz], expected_blk)?;
            if do_shuffle && nelems > 0 {
                for e in 0..nelems {
                    for s in 0..typesize {
                        out.push(*raw.get(s * nelems + e).unwrap_or(&0));
                    }
                }
                if rem > 0 && nelems * typesize + rem <= raw.len() {
                    out.extend_from_slice(&raw[nelems * typesize..nelems * typesize + rem]);
                }
            } else {
                out.extend_from_slice(&raw);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// OpenVDB metadata, transform, and compressed value buffer helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum VdbMeta {
    Str(String),
    Vec3i([i32; 3]),
    Bool(bool),
    Other,
}

fn read_meta_map(b: &[u8], p: &mut usize) -> Result<Vec<(String, VdbMeta)>, LoadError> {
    let count = read_u32(b, p)? as usize;
    if count > 4096 {
        return Err(LoadError::Parse(format!("VDB metadata count {count} exceeds limit")));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let key = read_string(b, p)?;
        let ty = read_string(b, p)?;
        let sz = read_u32(b, p)? as usize;
        let raw = read_bytes(b, p, sz)?;
        let val = match ty.as_str() {
            "string" => VdbMeta::Str(String::from_utf8_lossy(raw).into_owned()),
            "vec3i" if raw.len() >= 12 => VdbMeta::Vec3i([
                i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                i32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            ]),
            "bool" if !raw.is_empty() => VdbMeta::Bool(raw[0] != 0),
            _ => VdbMeta::Other,
        };
        out.push((key, val));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct VdbTransform {
    voxel_size: [f64; 3],
    translation: [f64; 3],
    matrix: DMat4,
}

impl Default for VdbTransform {
    fn default() -> Self {
        Self { voxel_size: [1.0; 3], translation: [0.0; 3], matrix: DMat4::IDENTITY }
    }
}

fn read_vdb_transform(b: &[u8], p: &mut usize) -> Result<VdbTransform, LoadError> {
    let name = read_string(b, p)?;
    match name.as_str() {
        "UniformScaleMap" | "ScaleMap" => {
            // mScaleValues(3d), mVoxelSize(3d), mScaleValuesInverse(3d), mInvScaleSqr(3d), mInvTwiceScale(3d) = 15 f64
            let sx = read_f64(b, p)?;
            let sy = read_f64(b, p)?;
            let sz = read_f64(b, p)?;
            let _ = read_bytes(b, p, 12 * 8)?;
            let m = DMat4::from_scale(DVec3::new(sx, sy, sz));
            Ok(VdbTransform { voxel_size: [sx, sy, sz], translation: [0.0; 3], matrix: m })
        }
        "UniformScaleTranslateMap" | "ScaleTranslateMap" => {
            let sx = read_f64(b, p)?;
            let sy = read_f64(b, p)?;
            let sz = read_f64(b, p)?;
            let _ = read_bytes(b, p, 12 * 8)?;
            // mTranslation(3d)
            let tx = read_f64(b, p)?;
            let ty = read_f64(b, p)?;
            let tz = read_f64(b, p)?;
            let m = DMat4::from_translation(DVec3::new(tx, ty, tz)) * DMat4::from_scale(DVec3::new(sx, sy, sz));
            Ok(VdbTransform { voxel_size: [sx, sy, sz], translation: [tx, ty, tz], matrix: m })
        }
        "TranslationMap" => {
            let tx = read_f64(b, p)?;
            let ty = read_f64(b, p)?;
            let tz = read_f64(b, p)?;
            let m = DMat4::from_translation(DVec3::new(tx, ty, tz));
            Ok(VdbTransform { voxel_size: [1.0; 3], translation: [tx, ty, tz], matrix: m })
        }
        "AffineMap" | "UnitaryMap" => {
            // OpenVDB Mat4d is row-vector (translation in row 3 = cols array directly in glam!)
            let mut arr = [0.0f64; 16];
            for v in &mut arr {
                *v = read_f64(b, p)?;
            }
            let m = DMat4::from_cols_array(&arr);
            let vs = [m.x_axis.truncate().length(), m.y_axis.truncate().length(), m.z_axis.truncate().length()];
            let tr = [m.w_axis.x, m.w_axis.y, m.w_axis.z];
            Ok(VdbTransform { voxel_size: vs, translation: tr, matrix: m })
        }
        other => Err(LoadError::Parse(format!("unsupported OpenVDB transform '{other}'"))),
    }
}

/// Read a single compressed or uncompressed value array payload (`COMP_BLOSC`, `COMP_ZIP`, or raw).
fn read_vdb_payload(b: &[u8], p: &mut usize, raw_bytes: usize, comp: u32) -> Result<Vec<u8>, LoadError> {
    if (comp & COMP_BLOSC) != 0 {
        let sz = read_i64(b, p)?;
        if sz < 0 {
            let n = (-sz) as usize;
            Ok(read_bytes(b, p, n)?.to_vec())
        } else {
            let blk = read_bytes(b, p, sz as usize)?;
            blosc_decompress(blk)
        }
    } else if (comp & COMP_ZIP) != 0 {
        let sz = read_i64(b, p)?;
        if sz < 0 {
            let n = (-sz) as usize;
            Ok(read_bytes(b, p, n)?.to_vec())
        } else {
            let blk = read_bytes(b, p, sz as usize)?;
            let dec = ZlibDecoder::new(blk);
            let mut out = Vec::with_capacity(raw_bytes.min(65_536));
            dec.take(MAX_RAW_BYTES as u64 + 1)
                .read_to_end(&mut out)
                .map_err(|e| LoadError::Parse(format!("VDB zlib error: {e}")))?;
            Ok(out)
        }
    } else {
        Ok(read_bytes(b, p, raw_bytes)?.to_vec())
    }
}

/// Decoded inactive/active buffer from OpenVDB's `readCompressedValues`.
struct DecodedFloatBlock {
    /// When `Some`, full `count` values; otherwise only active values aligned to `value_mask`.
    all_values: Option<Vec<f32>>,
    active_values: Vec<f32>,
    /// Optional mask of inactive voxels that take `neg_inactive` (e.g. `-bg` inside a level set).
    selection_mask: Option<Vec<u8>>,
    inactive_a: f32,
    inactive_b: f32,
}

#[allow(clippy::too_many_arguments)]
fn read_compressed_float_values(
    b: &[u8],
    p: &mut usize,
    count: usize,
    value_mask: &[u8],
    bg: f32,
    comp: u32,
    half_float: bool,
    full_val_sz: usize,
) -> Result<DecodedFloatBlock, LoadError> {
    let stored_sz = if half_float { 2 } else { full_val_sz };
    let mask_bytes = count / 8;
    let meta = if (comp & COMP_ACTIVE_MASK) != 0 { read_bytes(b, p, 1)?[0] } else { 6 };

    let read_full_f32 = |b: &[u8], p: &mut usize| -> Result<f32, LoadError> {
        if full_val_sz == 8 { Ok(read_f64(b, p)? as f32) } else { read_f32(b, p) }
    };

    let (inactive_a, inactive_b) = match meta {
        0 => (bg, bg),
        1 => (-bg, -bg),
        2 => {
            let v = read_full_f32(b, p)?;
            (v, v)
        }
        // OpenVDB MASK_AND_NO_INACTIVE_VALS (3): bit 1 = +bg (exterior), bit 0 = -bg (interior).
        3 => (-bg, bg),
        4 => {
            let v = read_full_f32(b, p)?;
            (v, bg)
        }
        5 => {
            let v0 = read_full_f32(b, p)?;
            let v1 = read_full_f32(b, p)?;
            (v0, v1)
        }
        _ => (bg, bg),
    };

    let selection_mask = if matches!(meta, 3..=5) { Some(read_bytes(b, p, mask_bytes)?.to_vec()) } else { None };

    let decode_floats = |raw: &[u8]| -> Vec<f32> {
        if half_float {
            raw.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
        } else if full_val_sz == 8 {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect()
        } else {
            raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        }
    };

    if meta == 6 {
        let raw = read_vdb_payload(b, p, count * stored_sz, comp)?;
        Ok(DecodedFloatBlock {
            all_values: Some(decode_floats(&raw)),
            active_values: Vec::new(),
            selection_mask,
            inactive_a,
            inactive_b,
        })
    } else {
        let n_active = popcount_mask(value_mask);
        let raw = read_vdb_payload(b, p, n_active * stored_sz, comp)?;
        Ok(DecodedFloatBlock {
            all_values: None,
            active_values: decode_floats(&raw),
            selection_mask,
            inactive_a,
            inactive_b,
        })
    }
}

fn skip_compressed_values(
    b: &[u8],
    p: &mut usize,
    count: usize,
    value_mask: &[u8],
    comp: u32,
    val_sz: usize,
) -> Result<(), LoadError> {
    let meta = if (comp & COMP_ACTIVE_MASK) != 0 { read_bytes(b, p, 1)?[0] } else { 6 };
    match meta {
        2 | 4 => {
            let _ = read_bytes(b, p, val_sz)?;
        }
        5 => {
            let _ = read_bytes(b, p, val_sz * 2)?;
        }
        _ => {}
    }
    if matches!(meta, 3..=5) {
        let _ = read_bytes(b, p, count / 8)?;
    }
    let n = if meta == 6 { count } else { popcount_mask(value_mask) };
    let _ = read_vdb_payload(b, p, n * val_sz, comp)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Volumetric float/half-float grid loader
// ---------------------------------------------------------------------------

struct TileBox {
    min: [i32; 3],
    dim: i32,
    value: f32,
}

#[allow(clippy::too_many_arguments)]
fn load_float_grid(
    b: &[u8],
    grid_name: &str,
    tree_start: usize,
    blks_pos: usize,
    comp: u32,
    half_float: bool,
    full_val_sz: usize,
    is_level_set: bool,
    bbox_meta: Option<([i32; 3], [i32; 3])>,
    xform: &VdbTransform,
    downsampling: Option<f64>,
) -> Result<Scene, LoadError> {
    let mut p = tree_start;
    let _buf_cnt = read_u32(b, &mut p)?;
    let bg = if full_val_sz == 8 { read_f64(b, &mut p)? as f32 } else { read_f32(b, &mut p)? };
    let ntiles = read_u32(b, &mut p)? as usize;
    let nchildren = read_u32(b, &mut p)? as usize;

    let mut tiles: Vec<TileBox> = Vec::new();
    for _ in 0..ntiles {
        let ox = read_i32(b, &mut p)?;
        let oy = read_i32(b, &mut p)?;
        let oz = read_i32(b, &mut p)?;
        let val = if full_val_sz == 8 { read_f64(b, &mut p)? as f32 } else { read_f32(b, &mut p)? };
        let active = read_bytes(b, &mut p, 1)?[0] != 0;
        if active || (is_level_set && val < 0.0) {
            tiles.push(TileBox { min: [ox, oy, oz], dim: 4096, value: val });
        }
    }

    let mut leaf_origins: Vec<[i32; 3]> = Vec::new();
    for _ in 0..nchildren {
        let ox = read_i32(b, &mut p)?;
        let oy = read_i32(b, &mut p)?;
        let oz = read_i32(b, &mut p)?;
        let cm5 = read_bytes(b, &mut p, 4096)?;
        let vm5 = read_bytes(b, &mut p, 4096)?;
        let blk5 = read_compressed_float_values(b, &mut p, 32768, vm5, bg, comp, half_float, full_val_sz)?;
        collect_internal_tiles(&blk5, cm5, vm5, [ox, oy, oz], 5, 128, is_level_set, bg, &mut tiles);

        for_each_set_bit(cm5, |idx5| {
            let _ = idx5;
        });
        // Walk child InternalNode<4> in exact set-bit order.
        for (byte_i, &cm5_byte) in cm5.iter().enumerate().take(4096) {
            let mut m = cm5_byte;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx5 = byte_i * 8 + bit;
                let (ix5, iy5, iz5) = ((idx5 >> 10) & 31, (idx5 >> 5) & 31, idx5 & 31);
                let o4 = [ox + ((ix5 as i32) << 7), oy + ((iy5 as i32) << 7), oz + ((iz5 as i32) << 7)];

                let cm4 = read_bytes(b, &mut p, 512)?;
                let vm4 = read_bytes(b, &mut p, 512)?;
                let blk4 = read_compressed_float_values(b, &mut p, 4096, vm4, bg, comp, half_float, full_val_sz)?;
                collect_internal_tiles(&blk4, cm4, vm4, o4, 4, 8, is_level_set, bg, &mut tiles);

                for (b4, &cm4_byte) in cm4.iter().enumerate().take(512) {
                    let mut m4 = cm4_byte;
                    while m4 != 0 {
                        let bit4 = m4.trailing_zeros() as usize;
                        m4 &= m4 - 1;
                        let idx4 = b4 * 8 + bit4;
                        let (ix4, iy4, iz4) = ((idx4 >> 8) & 15, (idx4 >> 4) & 15, idx4 & 15);
                        let lorig =
                            [o4[0] + ((ix4 as i32) << 3), o4[1] + ((iy4 as i32) << 3), o4[2] + ((iz4 as i32) << 3)];
                        let _lvm = read_bytes(b, &mut p, 64)?;
                        if leaf_origins.len() >= MAX_LEAVES {
                            return Err(LoadError::Parse("VDB leaf count exceeds limit".into()));
                        }
                        leaf_origins.push(lorig);
                    }
                }
            }
        }
    }

    if leaf_origins.is_empty() && tiles.is_empty() {
        return Err(LoadError::Parse("VDB float grid contains no active voxels".into()));
    }

    // Determine index-space bounding box.
    let (bmin, bmax) = if let Some((mn, mx)) = bbox_meta {
        (mn, mx)
    } else {
        let mut mn = [i32::MAX; 3];
        let mut mx = [i32::MIN; 3];
        for o in &leaf_origins {
            for k in 0..3 {
                mn[k] = mn[k].min(o[k]);
                mx[k] = mx[k].max(o[k] + 7);
            }
        }
        (mn, mx)
    };
    let raw_dims = [
        (bmax[0] - bmin[0] + 1).max(1) as usize,
        (bmax[1] - bmin[1] + 1).max(1) as usize,
        (bmax[2] - bmin[2] + 1).max(1) as usize,
    ];

    // Apply `VDB.downsampling_factor` (if specified in (0, 1)) or auto-cap to keep grid <= 256^3.
    let mut scale_f = downsampling.filter(|&f| f.is_finite() && f > 0.0 && f <= 1.0).unwrap_or(1.0);
    let max_axis = raw_dims[0].max(raw_dims[1]).max(raw_dims[2]) as f64;
    if max_axis * scale_f > 256.0 {
        scale_f = 256.0 / max_axis;
    }
    let dims = [
        ((raw_dims[0] as f64 * scale_f).round() as usize).clamp(2, 256),
        ((raw_dims[1] as f64 * scale_f).round() as usize).clamp(2, 256),
        ((raw_dims[2] as f64 * scale_f).round() as usize).clamp(2, 256),
    ];
    let nvox = dims[0] * dims[1] * dims[2];
    if nvox > MAX_VOXELS {
        return Err(LoadError::Parse("VDB resampled grid exceeds voxel limit".into()));
    }

    let step =
        [raw_dims[0] as f64 / dims[0] as f64, raw_dims[1] as f64 / dims[1] as f64, raw_dims[2] as f64 / dims[2] as f64];
    let mut grid = vec![bg; nvox];
    let to_grid = |v: [i32; 3]| -> Option<(usize, usize, usize)> {
        let gx = ((v[0] - bmin[0]) as f64 / step[0]).floor() as isize;
        let gy = ((v[1] - bmin[1]) as f64 / step[1]).floor() as isize;
        let gz = ((v[2] - bmin[2]) as f64 / step[2]).floor() as isize;
        if gx >= 0
            && gy >= 0
            && gz >= 0
            && (gx as usize) < dims[0]
            && (gy as usize) < dims[1]
            && (gz as usize) < dims[2]
        {
            Some((gx as usize, gy as usize, gz as usize))
        } else {
            None
        }
    };

    // Paint interior/active tiles (e.g. -bg interior of level sets).
    for tile in &tiles {
        let lo = [
            (((tile.min[0] - bmin[0]).max(0) as f64) / step[0]).floor() as usize,
            (((tile.min[1] - bmin[1]).max(0) as f64) / step[1]).floor() as usize,
            (((tile.min[2] - bmin[2]).max(0) as f64) / step[2]).floor() as usize,
        ];
        let hi = [
            ((((tile.min[0] + tile.dim - bmin[0]).max(0) as f64) / step[0]).ceil() as usize).min(dims[0]),
            ((((tile.min[1] + tile.dim - bmin[1]).max(0) as f64) / step[1]).ceil() as usize).min(dims[1]),
            ((((tile.min[2] + tile.dim - bmin[2]).max(0) as f64) / step[2]).ceil() as usize).min(dims[2]),
        ];
        for k in lo[2]..hi[2] {
            for j in lo[1]..hi[1] {
                let row = dims[0] * (j + dims[1] * k);
                for i in lo[0]..hi[0] {
                    grid[row + i] = tile.value;
                }
            }
        }
    }

    // Leaf data pass starting at `blks_pos`.
    let mut q = blks_pos;
    for lorig in &leaf_origins {
        let lvm = read_bytes(b, &mut q, 64)?;
        let blk = read_compressed_float_values(b, &mut q, 512, lvm, bg, comp, half_float, full_val_sz)?;

        if let Some(all) = &blk.all_values {
            for (vi, &val) in all.iter().enumerate().take(512) {
                let (lx, ly, lz) = ((vi >> 6) & 7, (vi >> 3) & 7, vi & 7);
                if let Some((gx, gy, gz)) = to_grid([lorig[0] + lx as i32, lorig[1] + ly as i32, lorig[2] + lz as i32])
                {
                    grid[gx + dims[0] * (gy + dims[1] * gz)] = val;
                }
            }
        } else {
            // Fill inactive voxels inside this leaf (respecting interior sign mask for level sets).
            if let Some(sel) = &blk.selection_mask {
                for vi in 0..512 {
                    let is_act = (lvm[vi / 8] & (1 << (vi & 7))) != 0;
                    if !is_act {
                        let sel_bit = (sel[vi / 8] & (1 << (vi & 7))) != 0;
                        let val = if sel_bit { blk.inactive_b } else { blk.inactive_a };
                        let (lx, ly, lz) = ((vi >> 6) & 7, (vi >> 3) & 7, vi & 7);
                        if let Some((gx, gy, gz)) =
                            to_grid([lorig[0] + lx as i32, lorig[1] + ly as i32, lorig[2] + lz as i32])
                        {
                            grid[gx + dims[0] * (gy + dims[1] * gz)] = val;
                        }
                    }
                }
            } else if blk.inactive_a != bg {
                for vi in 0..512 {
                    let is_act = (lvm[vi / 8] & (1 << (vi & 7))) != 0;
                    if !is_act {
                        let (lx, ly, lz) = ((vi >> 6) & 7, (vi >> 3) & 7, vi & 7);
                        if let Some((gx, gy, gz)) =
                            to_grid([lorig[0] + lx as i32, lorig[1] + ly as i32, lorig[2] + lz as i32])
                        {
                            grid[gx + dims[0] * (gy + dims[1] * gz)] = blk.inactive_a;
                        }
                    }
                }
            }
            let mut ai = 0usize;
            for_each_set_bit(lvm, |vi| {
                if let Some(&val) = blk.active_values.get(ai) {
                    let (lx, ly, lz) = ((vi >> 6) & 7, (vi >> 3) & 7, vi & 7);
                    if let Some((gx, gy, gz)) =
                        to_grid([lorig[0] + lx as i32, lorig[1] + ly as i32, lorig[2] + lz as i32])
                    {
                        grid[gx + dims[0] * (gy + dims[1] * gz)] = val;
                    }
                }
                ai += 1;
            });
        }
    }

    let origin = [
        xform.translation[0] + bmin[0] as f64 * xform.voxel_size[0],
        xform.translation[1] + bmin[1] as f64 * xform.voxel_size[1],
        xform.translation[2] + bmin[2] as f64 * xform.voxel_size[2],
    ];
    let spacing = [xform.voxel_size[0] * step[0], xform.voxel_size[1] * step[1], xform.voxel_size[2] * step[2]];
    let scalar = ScalarArray {
        name: grid_name.to_string(),
        location: ScalarLocation::Point,
        components: 1,
        values: grid,
        units: None,
    };
    build_volume_scene(
        grid_name,
        "OpenVDB",
        [dims[0] as u32, dims[1] as u32, dims[2] as u32],
        origin,
        spacing,
        vec![scalar],
        String::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn collect_internal_tiles(
    blk: &DecodedFloatBlock,
    child_mask: &[u8],
    value_mask: &[u8],
    node_origin: [i32; 3],
    log2_dim: usize,
    child_span: i32,
    is_level_set: bool,
    bg: f32,
    tiles: &mut Vec<TileBox>,
) {
    let side = 1usize << log2_dim;
    let total = side * side * side;
    let shift_x = log2_dim * 2;
    let shift_y = log2_dim;
    let mask_axis = side - 1;
    let coords = |idx: usize| -> [i32; 3] {
        let ix = (idx >> shift_x) & mask_axis;
        let iy = (idx >> shift_y) & mask_axis;
        let iz = idx & mask_axis;
        [
            node_origin[0] + ix as i32 * child_span,
            node_origin[1] + iy as i32 * child_span,
            node_origin[2] + iz as i32 * child_span,
        ]
    };

    if let Some(sel) = &blk.selection_mask {
        for idx in 0..total {
            let is_ch = (child_mask[idx / 8] & (1 << (idx & 7))) != 0;
            let is_act = (value_mask[idx / 8] & (1 << (idx & 7))) != 0;
            if !is_ch && !is_act {
                let sel_bit = (sel[idx / 8] & (1 << (idx & 7))) != 0;
                let val = if sel_bit { blk.inactive_b } else { blk.inactive_a };
                if val != bg {
                    tiles.push(TileBox { min: coords(idx), dim: child_span, value: val });
                }
            }
        }
    } else if blk.inactive_a != bg && is_level_set {
        for idx in 0..total {
            let is_ch = (child_mask[idx / 8] & (1 << (idx & 7))) != 0;
            let is_act = (value_mask[idx / 8] & (1 << (idx & 7))) != 0;
            if !is_ch && !is_act {
                tiles.push(TileBox { min: coords(idx), dim: child_span, value: blk.inactive_a });
            }
        }
    }

    let mut ai = 0usize;
    for_each_set_bit(value_mask, |idx| {
        let is_ch = (child_mask[idx / 8] & (1 << (idx & 7))) != 0;
        let val =
            blk.all_values.as_ref().and_then(|v| v.get(idx).copied()).or_else(|| blk.active_values.get(ai).copied());
        if !is_ch
            && let Some(v) = val
            && v != bg
        {
            tiles.push(TileBox { min: coords(idx), dim: child_span, value: v });
        }
        ai += 1;
    });
}

// ---------------------------------------------------------------------------
// PointDataGrid (`Tree_ptdataidx32_5_4_3`) loader
// ---------------------------------------------------------------------------

fn load_point_data_grid(
    b: &[u8],
    grid_name: &str,
    tree_start: usize,
    blks_pos: usize,
    end_pos: usize,
    comp: u32,
    xform: &VdbTransform,
) -> Result<Scene, LoadError> {
    let mut p = tree_start;
    let _buf_cnt = read_u32(b, &mut p)?;
    let _bg = read_u32(b, &mut p)?;
    let ntiles = read_u32(b, &mut p)? as usize;
    let nchildren = read_u32(b, &mut p)? as usize;
    for _ in 0..ntiles {
        let _ = read_bytes(b, &mut p, 12 + 4 + 1)?;
    }

    let mut leaf_origins: Vec<[i32; 3]> = Vec::new();
    for _ in 0..nchildren {
        let ox = read_i32(b, &mut p)?;
        let oy = read_i32(b, &mut p)?;
        let oz = read_i32(b, &mut p)?;
        let cm5 = read_bytes(b, &mut p, 4096)?;
        let vm5 = read_bytes(b, &mut p, 4096)?;
        skip_compressed_values(b, &mut p, 32768, vm5, comp, 4)?;
        for (byte_i, &cm5_byte) in cm5.iter().enumerate().take(4096) {
            let mut m = cm5_byte;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx5 = byte_i * 8 + bit;
                let (ix5, iy5, iz5) = ((idx5 >> 10) & 31, (idx5 >> 5) & 31, idx5 & 31);
                let o4 = [ox + ((ix5 as i32) << 7), oy + ((iy5 as i32) << 7), oz + ((iz5 as i32) << 7)];
                let cm4 = read_bytes(b, &mut p, 512)?;
                let vm4 = read_bytes(b, &mut p, 512)?;
                skip_compressed_values(b, &mut p, 4096, vm4, comp, 4)?;
                for (b4, &cm4_byte) in cm4.iter().enumerate().take(512) {
                    let mut m4 = cm4_byte;
                    while m4 != 0 {
                        let bit4 = m4.trailing_zeros() as usize;
                        m4 &= m4 - 1;
                        let idx4 = b4 * 8 + bit4;
                        let (ix4, iy4, iz4) = ((idx4 >> 8) & 15, (idx4 >> 4) & 15, idx4 & 15);
                        let lorig =
                            [o4[0] + ((ix4 as i32) << 3), o4[1] + ((iy4 as i32) << 3), o4[2] + ((iz4 as i32) << 3)];
                        let _lvm = read_bytes(b, &mut p, 64)?;
                        if leaf_origins.len() >= MAX_LEAVES {
                            return Err(LoadError::Parse("VDB PointData leaf count exceeds limit".into()));
                        }
                        leaf_origins.push(lorig);
                    }
                }
            }
        }
    }

    let n_leaves = leaf_origins.len();
    if n_leaves == 0 {
        return Err(LoadError::Parse("VDB PointDataGrid contains zero leaves".into()));
    }

    // Parse PointDataGrid paged buffer section at `blks_pos`.
    let mut q = blks_pos;
    let _page_meta = read_u16(b, &mut q)?;
    let mut off_cbytes = Vec::with_capacity(n_leaves);
    for _ in 0..n_leaves {
        off_cbytes.push(read_u16(b, &mut q)? as usize);
    }

    // Shared AttributeSet::Descriptor (1 byte descriptor count / version, u64 num_attrs).
    let _desc_ver = read_bytes(b, &mut q, 1)?[0];
    let num_attrs = read_u64(b, &mut q)? as usize;
    if num_attrs == 0 || num_attrs > 256 {
        return Err(LoadError::Parse(format!("unsupported VDB PointData attribute count {num_attrs}")));
    }
    let mut p_attr_idx = None;
    let mut p_codec = String::new();
    for ai in 0..num_attrs {
        let val_type = read_string(b, &mut q)?;
        let codec = read_string(b, &mut q)?;
        if val_type == "vec3s" && p_attr_idx.is_none() {
            p_attr_idx = Some(ai);
            p_codec = codec;
        }
    }
    // Attribute names + empty metadata/group maps.
    for ai in 0..num_attrs {
        let aname = read_string(b, &mut q)?;
        if aname == "P" {
            p_attr_idx = Some(ai);
        }
    }
    let _meta_map = read_meta_map(b, &mut q)?;
    let num_groups = read_u64(b, &mut q)? as usize;
    for _ in 0..num_groups {
        let _gname = read_string(b, &mut q)?;
        let _gid = read_u64(b, &mut q)?;
    }
    // Skip Descriptor trailing reserved/padding bytes (8 bytes: group offset + 0)
    let _ = read_bytes(b, &mut q, 8)?;

    // Read per-leaf AttributeArray headers: for each leaf and each attribute: (u64 memUsage, u8 flags, u8 stride_flags, u32 size).
    let mut leaf_pt_counts = Vec::with_capacity(n_leaves);
    let mut leaf_attr_sizes: Vec<Vec<(u64, u32)>> = Vec::with_capacity(n_leaves);
    for _ in 0..n_leaves {
        let mut attrs = Vec::with_capacity(num_attrs);
        let mut pt_cnt = 0usize;
        for ai in 0..num_attrs {
            let mem_bytes = read_u64(b, &mut q)?;
            let _f1 = read_bytes(b, &mut q, 1)?[0];
            let _f2 = read_bytes(b, &mut q, 1)?[0];
            let count = read_u32(b, &mut q)?;
            if Some(ai) == p_attr_idx {
                pt_cnt = count as usize;
            }
            attrs.push((mem_bytes, count));
        }
        leaf_pt_counts.push(pt_cnt);
        leaf_attr_sizes.push(attrs);
    }

    // 4-byte page/sentinel header before leaf masks & Blosc offset tables.
    let _sentinel = read_u32(b, &mut q)?;

    // Decode each leaf's 512 cumulative `u32` voxel point-end offsets.
    let mut leaf_offsets: Vec<Vec<u32>> = Vec::with_capacity(n_leaves);
    for (li, &expected_cb) in off_cbytes.iter().enumerate() {
        let _lvm = read_bytes(b, &mut q, 64)?;
        let cb = read_u16(b, &mut q)? as usize;
        let use_cb = if cb > 0 { cb } else { expected_cb };
        let blk = read_bytes(b, &mut q, use_cb)?;
        let raw_offs = if use_cb >= 16 && blk[0] == 2 { blosc_decompress(blk)? } else { blk.to_vec() };
        let offs: Vec<u32> =
            raw_offs.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if offs.len() < 512 {
            return Err(LoadError::Parse(format!("VDB PointData leaf {li} decoded {} offsets (< 512)", offs.len())));
        }
        leaf_offsets.push(offs);
    }

    // Decode `"P"` attribute payloads sequentially from `q..end_pos`.
    let elem_bytes = match p_codec.as_str() {
        "fxpt16" => 6usize,
        "fxpt8" => 3usize,
        _ => 12usize,
    };
    let mut world_pts: Vec<[f64; 3]> = Vec::new();
    let mut p_cursor = q;
    let p_limit = end_pos.min(b.len());

    for (li, lorig) in leaf_origins.iter().enumerate() {
        let offs = &leaf_offsets[li];
        let npts = offs[511] as usize;
        if npts == 0 {
            continue;
        }
        if world_pts.len().saturating_add(npts) > MAX_POINTS {
            break;
        }
        let need =
            npts.checked_mul(elem_bytes).ok_or_else(|| LoadError::Parse("VDB PointData byte count overflow".into()))?;
        let raw_p: Vec<u8> = if p_cursor + need <= p_limit {
            let s = &b[p_cursor..p_cursor + need];
            p_cursor += need;
            s.to_vec()
        } else {
            break;
        };

        let mut prev = 0usize;
        for (vi, &end_u32) in offs.iter().take(512).enumerate() {
            let end = (end_u32 as usize).min(npts);
            let (lx, ly, lz) = ((vi >> 6) & 7, (vi >> 3) & 7, vi & 7);
            let base_i = [lorig[0] + lx as i32, lorig[1] + ly as i32, lorig[2] + lz as i32];
            for pi in prev..end {
                let off = pi * elem_bytes;
                let local = match p_codec.as_str() {
                    "fxpt16" => {
                        let ux = u16::from_le_bytes([raw_p[off], raw_p[off + 1]]) as f64 / 65535.0 - 0.5;
                        let uy = u16::from_le_bytes([raw_p[off + 2], raw_p[off + 3]]) as f64 / 65535.0 - 0.5;
                        let uz = u16::from_le_bytes([raw_p[off + 4], raw_p[off + 5]]) as f64 / 65535.0 - 0.5;
                        [ux, uy, uz]
                    }
                    "fxpt8" => [
                        raw_p[off] as f64 / 255.0 - 0.5,
                        raw_p[off + 1] as f64 / 255.0 - 0.5,
                        raw_p[off + 2] as f64 / 255.0 - 0.5,
                    ],
                    _ => [
                        f32::from_le_bytes([raw_p[off], raw_p[off + 1], raw_p[off + 2], raw_p[off + 3]]) as f64,
                        f32::from_le_bytes([raw_p[off + 4], raw_p[off + 5], raw_p[off + 6], raw_p[off + 7]]) as f64,
                        f32::from_le_bytes([raw_p[off + 8], raw_p[off + 9], raw_p[off + 10], raw_p[off + 11]]) as f64,
                    ],
                };
                let idx_pt =
                    DVec3::new(base_i[0] as f64 + local[0], base_i[1] as f64 + local[1], base_i[2] as f64 + local[2]);
                world_pts.push(xform.matrix.transform_point3(idx_pt).to_array());
            }
            prev = end;
        }
        let _ = (&leaf_pt_counts, &leaf_attr_sizes);
    }

    if world_pts.is_empty() {
        return Err(LoadError::Parse("VDB PointDataGrid decoded zero points".into()));
    }

    let mut bounds = Aabb::EMPTY;
    for &pt in &world_pts {
        bounds.grow(pt);
    }
    let origin = bounds.center().to_array();
    let positions: Vec<[f32; 3]> = world_pts
        .iter()
        .map(|pt| [(pt[0] - origin[0]) as f32, (pt[1] - origin[1]) as f32, (pt[2] - origin[2]) as f32])
        .collect();

    let mut scene = Scene::new(grid_name);
    scene.points.push(PointData {
        name: grid_name.to_string(),
        origin,
        positions,
        normals: None,
        colors: None,
        scalars: Vec::new(),
        sweeps: Vec::new(),
    });
    scene.instances.push(Instance {
        name: grid_name.to_string(),
        geometry: Geometry::Points(0),
        material: None,
        transform: DMat4::IDENTITY.to_cols_array(),
        visible: true,
        source_id: 1,
    });
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Top-level `.vdb` entry point
// ---------------------------------------------------------------------------

/// Load an OpenVDB (`.vdb`) file from pre-read bytes.
pub(crate) fn load(
    path: &Path,
    bytes: &[u8],
    forced: Option<&str>,
    downsampling_factor: Option<f64>,
) -> Result<Scene, LoadError> {
    if !looks_like_vdb(bytes) {
        return Err(LoadError::Parse(format!("{}: not a valid OpenVDB file", path.display())));
    }
    let mut p = 8usize;
    let file_ver = read_u32(bytes, &mut p)?;
    let _lib_maj = read_u32(bytes, &mut p)?;
    let _lib_min = read_u32(bytes, &mut p)?;
    let has_offsets = read_bytes(bytes, &mut p, 1)?[0] != 0;
    if !has_offsets {
        return Err(LoadError::Parse(format!("{}: OpenVDB file lacks grid offsets", path.display())));
    }
    let _uuid = read_bytes(bytes, &mut p, 36)?;
    let _file_meta = read_meta_map(bytes, &mut p)?;
    let num_grids = read_u32(bytes, &mut p)? as usize;
    if num_grids == 0 || num_grids > MAX_GRIDS {
        return Err(LoadError::Parse(format!("{}: invalid OpenVDB grid count {num_grids}", path.display())));
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vdb").to_string();
    let mut combined = Scene::new(&stem);
    combined.metadata.insert("format".into(), "OpenVDB".into());

    for _ in 0..num_grids {
        let gname = read_string(bytes, &mut p)?;
        let gtype = read_string(bytes, &mut p)?;
        if file_ver >= 222 {
            let _inst_parent = read_string(bytes, &mut p)?;
        }
        let grid_pos = read_u64(bytes, &mut p)? as usize;
        let blks_pos = read_u64(bytes, &mut p)? as usize;
        let end_pos = read_u64(bytes, &mut p)? as usize;
        if grid_pos >= bytes.len() || blks_pos >= bytes.len() || end_pos > bytes.len() {
            return Err(LoadError::Parse(format!("{}: OpenVDB grid '{gname}' offsets out of bounds", path.display())));
        }

        let mut gp = grid_pos;
        let comp = read_u32(bytes, &mut gp)?;
        let meta = read_meta_map(bytes, &mut gp)?;
        let xform = read_vdb_transform(bytes, &mut gp)?;

        let mut is_level_set = false;
        let mut is_half = gtype.contains("HalfFloat");
        let mut bmin = None;
        let mut bmax = None;
        for (k, v) in &meta {
            match (k.as_str(), v) {
                ("class", VdbMeta::Str(s)) => is_level_set = s.eq_ignore_ascii_case("level set"),
                ("is_saved_as_half_float", VdbMeta::Bool(b)) => is_half = *b,
                ("file_bbox_min", VdbMeta::Vec3i(mn)) => bmin = Some(*mn),
                ("file_bbox_max", VdbMeta::Vec3i(mx)) => bmax = Some(*mx),
                _ => {}
            }
        }
        let bbox_meta = bmin.zip(bmax);
        let label = if gname.is_empty() { stem.as_str() } else { gname.as_str() };

        let sub = if gtype.contains("ptdataidx") {
            load_point_data_grid(bytes, label, gp, blks_pos, end_pos, comp, &xform)?
        } else if gtype.contains("float") || gtype.contains("double") {
            let full_sz = if gtype.contains("double") { 8 } else { 4 };
            load_float_grid(
                bytes,
                label,
                gp,
                blks_pos,
                comp,
                is_half,
                full_sz,
                is_level_set,
                bbox_meta,
                &xform,
                downsampling_factor,
            )?
        } else {
            p = end_pos;
            continue;
        };

        let mesh_base = combined.meshes.len();
        let pt_base = combined.points.len();
        let mat_base = combined.materials.len();
        combined.meshes.extend(sub.meshes);
        combined.points.extend(sub.points);
        combined.image_volumes.extend(sub.image_volumes);
        combined.materials.extend(sub.materials);
        for mut inst in sub.instances {
            inst.geometry = match inst.geometry {
                Geometry::Mesh(i) => Geometry::Mesh(mesh_base + i),
                Geometry::Points(i) => Geometry::Points(pt_base + i),
                Geometry::Splats(i) => Geometry::Splats(i),
                Geometry::Field(i) => Geometry::Field(i),
            };
            inst.material = inst.material.map(|m| mat_base + m);
            inst.source_id = combined.instances.len() as u64 + 1;
            combined.instances.push(inst);
        }
        p = end_pos;
    }

    if combined.meshes.is_empty() && combined.points.is_empty() && combined.image_volumes.is_empty() {
        return Err(LoadError::Parse(format!("{}: OpenVDB produced no displayable grids", path.display())));
    }
    combined.provenance.push(match forced {
        Some(h) => format!("loaded {} as OpenVDB (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as OpenVDB v{file_ver} ({} image volume(s), {} point cloud(s))",
            path.display(),
            combined.image_volumes.len(),
            combined.points.len()
        ),
    });
    combined.touch();
    Ok(combined)
}
