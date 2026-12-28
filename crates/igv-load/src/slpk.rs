//! Native Esri Scene Layer Package (`.slpk`, I3S PointCloud + LEPCC) reader.
//!
//! Reads I3S `.slpk` ZIP archives directly using a minimal pure-Rust ZIP central-directory parser
//! and `flate2` (zero new dependencies), decoding:
//! - `3dSceneLayer.json[.gz]` metadata, spatial reference, and `attributeStorageInfo`
//! - Esri LEPCC v1 point geometry (`nodes/*/geometries/*.bin.pccxyz`, 8-section `BitStuffer2`
//!   quantized Y-row / X-delta / Z arrays)
//! - Esri LEPCC intensity (`*.bin.pccint`) and raw/gzipped scalar attributes (`CLASS_CODE`,
//!   `GPS_TIME`, `SCAN_ANGLE`, `RETURNS`, `POINT_SRC_ID`, etc.) plus optional RGB vertex colors

use flate2::read::{DeflateDecoder, GzDecoder};
use igv_scene::{Aabb, Geometry, Instance, LoadError, PointData, ScalarArray, ScalarLocation, Scene, srgb_to_linear};
use serde_json::Value;
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

const MAX_ZIP_ENTRIES: usize = 65_536;
const MAX_ENTRY_UNCOMPRESSED: usize = 128 * 1024 * 1024;
const MAX_TOTAL_POINTS: usize = 20_000_000;

/// True when `path` has the `.slpk` extension.
pub(crate) fn is_slpk_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("slpk"))
}

/// True when `hint` names the Esri SLPK format (`slpk`, `i3s`).
pub(crate) fn is_slpk_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("slpk") || h.eq_ignore_ascii_case("i3s")
}

/// True when `bytes` looks like a ZIP-packaged I3S `.slpk` archive.
pub(crate) fn looks_like_slpk(bytes: &[u8]) -> bool {
    if bytes.len() < 30 || &bytes[0..4] != b"PK\x03\x04" {
        return false;
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
    head.contains("3dSceneLayer.json") || head.contains("nodepages/") || head.contains(".pccxyz")
}

pub(crate) struct ZipEntry {
    method: u16,
    comp_size: usize,
    uncomp_size: usize,
    local_header_off: usize,
}

pub(crate) struct ZipArchive<'a> {
    buf: &'a [u8],
    pub(crate) entries: HashMap<String, ZipEntry>,
}

impl<'a> ZipArchive<'a> {
    pub(crate) fn open(buf: &'a [u8]) -> Result<Self, LoadError> {
        if buf.len() < 22 {
            return Err(LoadError::Parse("truncated SLPK ZIP archive".into()));
        }
        // Locate End-Of-Central-Directory (PK\x05\x06) scanning backwards from EOF.
        let search_start = buf.len().saturating_sub(65_557);
        let eocd = (search_start..=buf.len() - 22)
            .rev()
            .find(|&i| &buf[i..i + 4] == b"PK\x05\x06")
            .ok_or_else(|| LoadError::Parse("SLPK archive missing ZIP end-of-central-directory".into()))?;

        let mut total_entries = read_u16(buf, eocd + 10)? as u64;
        let mut cd_size = read_u32(buf, eocd + 12)? as u64;
        let mut cd_off = read_u32(buf, eocd + 16)? as u64;
        // Handle ZIP64 EOCD locator (`PK\x06\x07`, 20 bytes immediately preceding EOCD).
        if eocd >= 20 && &buf[eocd - 20..eocd - 16] == b"PK\x06\x07" {
            let z64_off = read_u64(buf, eocd - 12)? as usize;
            if z64_off.checked_add(56).is_some_and(|e| e <= buf.len()) && &buf[z64_off..z64_off + 4] == b"PK\x06\x06" {
                total_entries = read_u64(buf, z64_off + 32)?;
                cd_size = read_u64(buf, z64_off + 40)?;
                cd_off = read_u64(buf, z64_off + 48)?;
            }
        }
        if total_entries > MAX_ZIP_ENTRIES as u64 {
            return Err(LoadError::Parse(format!("SLPK ZIP entry count {total_entries} exceeds limit")));
        }
        let cd_off_u = usize::try_from(cd_off).map_err(|_| LoadError::Parse("SLPK CD offset overflow".into()))?;
        let cd_size_u = usize::try_from(cd_size).map_err(|_| LoadError::Parse("SLPK CD size overflow".into()))?;
        let cd_end = cd_off_u
            .checked_add(cd_size_u)
            .filter(|&e| e <= buf.len())
            .ok_or_else(|| LoadError::Parse("SLPK ZIP central directory out of bounds".into()))?;

        let mut entries = HashMap::with_capacity((total_entries as usize).min(1024));
        let mut p = cd_off_u;
        for _ in 0..total_entries {
            if p + 46 > cd_end || &buf[p..p + 4] != b"PK\x01\x02" {
                return Err(LoadError::Parse("corrupt SLPK ZIP central directory header".into()));
            }
            let method = read_u16(buf, p + 10)?;
            let mut comp_size = read_u32(buf, p + 20)? as u64;
            let mut uncomp_size = read_u32(buf, p + 24)? as u64;
            let name_len = read_u16(buf, p + 28)? as usize;
            let extra_len = read_u16(buf, p + 30)? as usize;
            let comment_len = read_u16(buf, p + 32)? as usize;
            let mut local_header_off = read_u32(buf, p + 42)? as u64;

            let name_start = p + 46;
            let name_end = name_start
                .checked_add(name_len)
                .filter(|&e| e <= cd_end)
                .ok_or_else(|| LoadError::Parse("SLPK ZIP filename out of bounds".into()))?;
            let name = String::from_utf8_lossy(&buf[name_start..name_end]).replace('\\', "/");
            let extra_end = name_end
                .checked_add(extra_len)
                .filter(|&e| e <= cd_end)
                .ok_or_else(|| LoadError::Parse("SLPK ZIP extra field out of bounds".into()))?;
            // Parse ZIP64 Extended Information Extra Field (header ID 0x0001).
            let mut ep = name_end;
            while ep + 4 <= extra_end {
                let tag = read_u16(buf, ep)?;
                let sz = read_u16(buf, ep + 2)? as usize;
                let es = ep + 4;
                let ee = es.saturating_add(sz).min(extra_end);
                if tag == 0x0001 {
                    let mut zp = es;
                    if uncomp_size == u32::MAX as u64 && zp + 8 <= ee {
                        uncomp_size = read_u64(buf, zp)?;
                        zp += 8;
                    }
                    if comp_size == u32::MAX as u64 && zp + 8 <= ee {
                        comp_size = read_u64(buf, zp)?;
                        zp += 8;
                    }
                    if local_header_off == u32::MAX as u64 && zp + 8 <= ee {
                        local_header_off = read_u64(buf, zp)?;
                    }
                }
                ep = ee;
            }
            p = extra_end.checked_add(comment_len).ok_or_else(|| LoadError::Parse("SLPK ZIP entry overflow".into()))?;
            entries.insert(
                name,
                ZipEntry {
                    method,
                    comp_size: usize::try_from(comp_size).unwrap_or(usize::MAX),
                    uncomp_size: usize::try_from(uncomp_size).unwrap_or(usize::MAX),
                    local_header_off: usize::try_from(local_header_off).unwrap_or(usize::MAX),
                },
            );
        }
        Ok(Self { buf, entries })
    }

    pub(crate) fn read_entry(&self, name: &str) -> Result<Vec<u8>, LoadError> {
        let entry = self.entries.get(name).ok_or_else(|| LoadError::Parse(format!("missing SLPK entry '{name}'")))?;
        if entry.uncomp_size > MAX_ENTRY_UNCOMPRESSED {
            return Err(LoadError::Parse(format!("SLPK entry '{name}' exceeds size limit")));
        }
        let lh = entry.local_header_off;
        if lh.checked_add(30).is_none_or(|e| e > self.buf.len()) || &self.buf[lh..lh + 4] != b"PK\x03\x04" {
            return Err(LoadError::Parse(format!("corrupt local header for SLPK entry '{name}'")));
        }
        let fname_len = read_u16(self.buf, lh + 26)? as usize;
        let extra_len = read_u16(self.buf, lh + 28)? as usize;
        let data_start = lh
            .checked_add(30)
            .and_then(|x| x.checked_add(fname_len))
            .and_then(|x| x.checked_add(extra_len))
            .ok_or_else(|| LoadError::Parse("SLPK local header overflow".into()))?;
        let data_end = data_start
            .checked_add(entry.comp_size)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| LoadError::Parse(format!("truncated SLPK entry '{name}'")))?;
        let comp = &self.buf[data_start..data_end];
        match entry.method {
            0 => Ok(comp.to_vec()),
            8 => {
                let dec = DeflateDecoder::new(comp);
                let mut out = Vec::with_capacity(entry.uncomp_size.min(1024 * 1024));
                dec.take(MAX_ENTRY_UNCOMPRESSED as u64 + 1)
                    .read_to_end(&mut out)
                    .map_err(|e| LoadError::Parse(format!("SLPK deflate error in '{name}': {e}")))?;
                if out.len() > MAX_ENTRY_UNCOMPRESSED {
                    return Err(LoadError::Parse(format!("SLPK inflated entry '{name}' exceeds limit")));
                }
                Ok(out)
            }
            m => Err(LoadError::Parse(format!("unsupported ZIP compression method {m} in SLPK"))),
        }
    }

    fn read_maybe_gz(&self, base_name: &str) -> Result<Option<Vec<u8>>, LoadError> {
        if self.entries.contains_key(base_name) {
            let raw = self.read_entry(base_name)?;
            return Ok(Some(maybe_gunzip(raw)?));
        }
        let gz_name = format!("{base_name}.gz");
        if self.entries.contains_key(&gz_name) {
            let raw = self.read_entry(&gz_name)?;
            return Ok(Some(maybe_gunzip(raw)?));
        }
        Ok(None)
    }
}

fn maybe_gunzip(raw: Vec<u8>) -> Result<Vec<u8>, LoadError> {
    if raw.len() >= 2 && raw[0] == 0x1F && raw[1] == 0x8B {
        let gz = GzDecoder::new(raw.as_slice());
        let mut out = Vec::new();
        gz.take(MAX_ENTRY_UNCOMPRESSED as u64 + 1)
            .read_to_end(&mut out)
            .map_err(|e| LoadError::Parse(format!("SLPK gzip decode error: {e}")))?;
        if out.len() > MAX_ENTRY_UNCOMPRESSED {
            return Err(LoadError::Parse("SLPK gunzipped entry exceeds limit".into()));
        }
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn read_u16(b: &[u8], off: usize) -> Result<u16, LoadError> {
    let s = b.get(off..off + 2).ok_or_else(|| LoadError::Parse("truncated u16".into()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, LoadError> {
    let s = b.get(off..off + 4).ok_or_else(|| LoadError::Parse("truncated u32".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64, LoadError> {
    let s = b.get(off..off + 8).ok_or_else(|| LoadError::Parse("truncated u64".into()))?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_i64(b: &[u8], off: usize) -> Result<i64, LoadError> {
    let s = b.get(off..off + 8).ok_or_else(|| LoadError::Parse("truncated i64".into()))?;
    Ok(i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_f64(b: &[u8], off: usize) -> Result<f64, LoadError> {
    let s = b.get(off..off + 8).ok_or_else(|| LoadError::Parse("truncated f64".into()))?;
    Ok(f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Decode one Esri LERC/LEPCC `BitStuffer2` unsigned integer array.
fn decode_bitstuffer2(buf: &[u8], pos: &mut usize) -> Result<Vec<u32>, LoadError> {
    let nb = *buf.get(*pos).ok_or_else(|| LoadError::Parse("truncated LEPCC BitStuffer2 header".into()))?;
    *pos += 1;
    let size_type = (nb >> 6) & 0x3;
    let num_bits = (nb & 0x3F) as usize;
    if num_bits > 32 {
        return Err(LoadError::Parse(format!("invalid LEPCC BitStuffer2 bit width {num_bits}")));
    }
    let count = match size_type {
        0 => {
            let n = read_u32(buf, *pos)? as usize;
            *pos += 4;
            n
        }
        1 => {
            let n = read_u16(buf, *pos)? as usize;
            *pos += 2;
            n
        }
        2 => {
            let n = *buf.get(*pos).ok_or_else(|| LoadError::Parse("truncated BitStuffer2 count".into()))? as usize;
            *pos += 1;
            n
        }
        _ => return Err(LoadError::Parse("invalid LEPCC BitStuffer2 size type".into())),
    };
    if count > MAX_TOTAL_POINTS {
        return Err(LoadError::Parse(format!("LEPCC BitStuffer2 count {count} exceeds limit")));
    }
    if num_bits == 0 || count == 0 {
        return Ok(vec![0u32; count]);
    }
    let total_bits =
        count.checked_mul(num_bits).ok_or_else(|| LoadError::Parse("LEPCC BitStuffer2 bit count overflow".into()))?;
    let nbytes = total_bits.div_ceil(8);
    let end = pos
        .checked_add(nbytes)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| LoadError::Parse("truncated LEPCC BitStuffer2 bitstream".into()))?;
    let raw = &buf[*pos..end];
    *pos = end;

    let nwords = nbytes.div_ceil(4);
    let mut words = vec![0u32; nwords + 1];
    for (i, chunk) in raw.chunks(4).enumerate() {
        let mut tmp = [0u8; 4];
        tmp[..chunk.len()].copy_from_slice(chunk);
        words[i] = u32::from_le_bytes(tmp);
    }

    let mask: u64 = if num_bits == 32 { u32::MAX as u64 } else { (1u64 << num_bits) - 1 };
    let mut out = Vec::with_capacity(count);
    let mut bit_pos = 0usize;
    for _ in 0..count {
        let wi = bit_pos / 32;
        let bi = bit_pos % 32;
        let mut v = (words[wi] as u64) >> bi;
        if bi + num_bits > 32 {
            v |= (words[wi + 1] as u64) << (32 - bi);
        }
        out.push((v & mask) as u32);
        bit_pos += num_bits;
    }
    Ok(out)
}

/// Reconstruct a sectioned `BitStuffer2` vector (`minPerSection` + `deltas`, section size = 128).
fn decode_sectioned_u32(buf: &[u8], pos: &mut usize) -> Result<Vec<u32>, LoadError> {
    const SECTION_SIZE: usize = 128;
    let mins = decode_bitstuffer2(buf, pos)?;
    let mut vals = decode_bitstuffer2(buf, pos)?;
    for (i, v) in vals.iter_mut().enumerate() {
        let sec = i / SECTION_SIZE;
        let m = mins.get(sec).copied().unwrap_or(0);
        *v = v.wrapping_add(m);
    }
    Ok(vals)
}

/// Decode Esri LEPCC v1 `pccxyz` point geometry into `[f64; 3]` world coordinates.
fn decode_lepcc_xyz(buf: &[u8]) -> Result<Vec<[f64; 3]>, LoadError> {
    if buf.len() < 104 || &buf[0..10] != b"LEPCC     " {
        return Err(LoadError::Parse("invalid LEPCC XYZ header".into()));
    }
    let _version = read_u16(buf, 10)?;
    let blob_size = read_i64(buf, 16)?;
    if blob_size < 104 || (blob_size as usize) > buf.len() {
        return Err(LoadError::Parse("truncated LEPCC XYZ blob".into()));
    }
    let ex_min = [read_f64(buf, 24)?, read_f64(buf, 32)?, read_f64(buf, 40)?];
    let ex_max = [read_f64(buf, 48)?, read_f64(buf, 56)?, read_f64(buf, 64)?];
    let max_err = [read_f64(buf, 72)?, read_f64(buf, 80)?, read_f64(buf, 88)?];
    let num_points = read_u32(buf, 96)? as usize;
    if num_points == 0 {
        return Ok(Vec::new());
    }
    if num_points > MAX_TOTAL_POINTS {
        return Err(LoadError::Parse(format!("LEPCC point count {num_points} exceeds limit")));
    }

    let mut pos = 104usize;
    let y_deltas = decode_sectioned_u32(buf, &mut pos)?;
    let pts_per_row = decode_sectioned_u32(buf, &mut pos)?;
    let x_deltas = decode_sectioned_u32(buf, &mut pos)?;
    let z_vals = decode_sectioned_u32(buf, &mut pos)?;

    if y_deltas.len() != pts_per_row.len() || x_deltas.len() < num_points || z_vals.len() < num_points {
        return Err(LoadError::Parse("LEPCC XYZ section length mismatch".into()));
    }

    let step = [2.0 * max_err[0], 2.0 * max_err[1], 2.0 * max_err[2]];
    let mut out = Vec::with_capacity(num_points);
    let mut qy: u64 = 0;
    let mut idx = 0usize;
    for (&dy, &row_cnt) in y_deltas.iter().zip(pts_per_row.iter()) {
        qy = qy.wrapping_add(dy as u64);
        let y = (ex_min[1] + (qy as f64) * step[1]).min(ex_max[1]);
        let mut qx: u64 = 0;
        for _ in 0..row_cnt {
            if idx >= num_points {
                break;
            }
            qx = qx.wrapping_add(x_deltas[idx] as u64);
            let x = (ex_min[0] + (qx as f64) * step[0]).min(ex_max[0]);
            let z = (ex_min[2] + (z_vals[idx] as f64) * step[2]).min(ex_max[2]);
            out.push([x, y, z]);
            idx += 1;
        }
    }
    Ok(out)
}

/// Decode Esri LEPCC `pccint` intensity stream (`Intensity `) into `f32` values.
fn decode_lepcc_intensity(buf: &[u8], expected: usize) -> Option<Vec<f32>> {
    if buf.len() < 32 || &buf[0..10] != b"Intensity " {
        return None;
    }
    let npts = read_u32(buf, 24).ok()? as usize;
    if npts != expected {
        return None;
    }
    let scale = read_u16(buf, 28).ok()?.max(1) as f32;
    let bpp = buf[30] as usize;
    let payload = &buf[32..];
    if bpp == 8 && payload.len() >= npts {
        return Some(payload[..npts].iter().map(|&b| f32::from(b) * scale).collect());
    }
    if bpp == 16 && payload.len() >= npts * 2 {
        return Some(
            payload[..npts * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) * scale)
                .collect(),
        );
    }
    let mut pos = 32usize;
    if let Ok(vals) = decode_bitstuffer2(buf, &mut pos)
        && vals.len() == npts
    {
        return Some(vals.into_iter().map(|v| (v as f32) * scale).collect());
    }
    None
}

#[derive(Debug, Clone)]
struct AttrMeta {
    key: String,
    name: String,
    value_type: String,
    values_per_elem: usize,
    encoding: String,
}

fn decode_raw_attr(bytes: &[u8], meta: &AttrMeta, count: usize) -> Option<Vec<f32>> {
    let n = count.checked_mul(meta.values_per_elem)?;
    match meta.value_type.as_str() {
        "UInt8" if bytes.len() >= n => Some(bytes[..n].iter().map(|&b| f32::from(b)).collect()),
        "Int8" if bytes.len() >= n => Some(bytes[..n].iter().map(|&b| f32::from(b as i8)).collect()),
        "UInt16" if bytes.len() >= n * 2 => Some(
            bytes[..n * 2].as_chunks::<2>().0.iter().map(|c| f32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        ),
        "Int16" if bytes.len() >= n * 2 => Some(
            bytes[..n * 2].as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes([c[0], c[1]]))).collect(),
        ),
        "UInt32" if bytes.len() >= n * 4 => Some(
            bytes[..n * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect(),
        ),
        "Int32" if bytes.len() >= n * 4 => Some(
            bytes[..n * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect(),
        ),
        "Float32" if bytes.len() >= n * 4 => Some(
            bytes[..n * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        ),
        "Float64" if bytes.len() >= n * 8 => Some(
            bytes[..n * 8]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect(),
        ),
        _ => None,
    }
}

/// Load an Esri `.slpk` I3S point cloud package from pre-read bytes.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let zip = ZipArchive::open(bytes)?;

    // Parse 3dSceneLayer.json[.gz] if present.
    let layer_json: Option<Value> =
        zip.read_maybe_gz("3dSceneLayer.json")?.and_then(|raw| serde_json::from_slice(&raw).ok());

    let wkid = layer_json
        .as_ref()
        .and_then(|v| v.pointer("/spatialReference/latestWkid").or_else(|| v.pointer("/spatialReference/wkid")))
        .and_then(Value::as_u64);
    let is_geographic = matches!(wkid, Some(4326 | 4269));

    let mut attrs_meta = Vec::new();
    if let Some(arr) = layer_json.as_ref().and_then(|v| v.get("attributeStorageInfo")).and_then(Value::as_array) {
        for item in arr {
            let key = item.get("key").and_then(Value::as_str).unwrap_or("").to_string();
            let name = item.get("name").and_then(Value::as_str).unwrap_or(&key).to_string();
            let encoding = item.get("encoding").and_then(Value::as_str).unwrap_or("").to_string();
            let av = item.get("attributeValues");
            let value_type = av.and_then(|a| a.get("valueType")).and_then(Value::as_str).unwrap_or("").to_string();
            let values_per_elem =
                av.and_then(|a| a.get("valuesPerElement")).and_then(Value::as_u64).unwrap_or(1) as usize;
            if !key.is_empty() && encoding != "embedded-elevation" {
                attrs_meta.push(AttrMeta { key, name, value_type, values_per_elem, encoding });
            }
        }
    }

    // Discover all geometry blobs under `nodes/<node_id>/geometries/`.
    let mut geom_nodes: Vec<(String, String)> = zip
        .entries
        .keys()
        .filter_map(|k| {
            let rest = k.strip_prefix("nodes/")?;
            let (node_id, tail) = rest.split_once("/geometries/")?;
            if tail.ends_with(".pccxyz") || tail.ends_with(".bin") || tail.ends_with(".bin.gz") {
                Some((node_id.to_string(), k.clone()))
            } else {
                None
            }
        })
        .collect();
    geom_nodes.sort_by(|a, b| {
        let an = a.0.parse::<u64>().unwrap_or(u64::MAX);
        let bn = b.0.parse::<u64>().unwrap_or(u64::MAX);
        an.cmp(&bn).then_with(|| a.0.cmp(&b.0))
    });
    geom_nodes.dedup_by(|a, b| a.0 == b.0);

    if geom_nodes.is_empty() {
        return Err(LoadError::Parse(format!("{}: SLPK contains no point cloud geometry nodes", path.display())));
    }

    let mut all_pts: Vec<[f64; 3]> = Vec::new();
    let mut all_colors: Vec<[f32; 4]> = Vec::new();
    let mut has_colors = false;
    let mut scalar_bufs: Vec<(String, usize, Vec<f32>)> = attrs_meta
        .iter()
        .filter(|a| !a.name.eq_ignore_ascii_case("RGB"))
        .map(|a| (a.name.clone(), a.values_per_elem, Vec::new()))
        .collect();

    for (node_id, geom_entry) in &geom_nodes {
        let raw_geom = maybe_gunzip(zip.read_entry(geom_entry)?)?;
        let node_pts = if raw_geom.starts_with(b"LEPCC     ") {
            decode_lepcc_xyz(&raw_geom)?
        } else if raw_geom.len() % 24 == 0 && !raw_geom.is_empty() {
            raw_geom
                .as_chunks::<24>()
                .0
                .iter()
                .map(|c| {
                    [
                        f64::from_le_bytes(c[0..8].try_into().unwrap()),
                        f64::from_le_bytes(c[8..16].try_into().unwrap()),
                        f64::from_le_bytes(c[16..24].try_into().unwrap()),
                    ]
                })
                .collect()
        } else {
            continue;
        };
        let n = node_pts.len();
        if n == 0 || all_pts.len().saturating_add(n) > MAX_TOTAL_POINTS {
            continue;
        }
        all_pts.extend_from_slice(&node_pts);

        // Read matching attribute files for this node.
        let mut s_idx = 0usize;
        for meta in &attrs_meta {
            let base = format!("nodes/{node_id}/attributes/{}.bin", meta.key);
            let pccint = format!("{base}.pccint");
            let raw_opt = if meta.encoding == "lepcc-intensity" && zip.entries.contains_key(&pccint) {
                Some((true, zip.read_entry(&pccint)?))
            } else {
                zip.read_maybe_gz(&base)?.map(|b| (false, b))
            };

            if meta.name.eq_ignore_ascii_case("RGB") {
                if let Some((_, raw)) = raw_opt
                    && raw.len() >= n * 3
                {
                    let stride = meta.values_per_elem.max(3);
                    if raw.len() >= n * stride {
                        has_colors = true;
                        for c in raw[..n * stride].chunks_exact(stride) {
                            all_colors.push([
                                srgb_to_linear(f64::from(c[0]) / 255.0) as f32,
                                srgb_to_linear(f64::from(c[1]) / 255.0) as f32,
                                srgb_to_linear(f64::from(c[2]) / 255.0) as f32,
                                1.0,
                            ]);
                        }
                    }
                }
                continue;
            }

            let decoded = raw_opt.and_then(|(is_lepcc_int, raw)| {
                if is_lepcc_int { decode_lepcc_intensity(&raw, n) } else { decode_raw_attr(&raw, meta, n) }
            });
            let expected_len = n * meta.values_per_elem;
            if let Some(vals) = decoded
                && vals.len() == expected_len
            {
                scalar_bufs[s_idx].2.extend_from_slice(&vals);
            } else if !scalar_bufs[s_idx].2.is_empty() {
                let new_len = scalar_bufs[s_idx].2.len() + expected_len;
                scalar_bufs[s_idx].2.resize(new_len, 0.0);
            }
            s_idx += 1;
        }
    }

    if all_pts.is_empty() {
        return Err(LoadError::Parse(format!("{}: SLPK decoded zero points", path.display())));
    }

    // Project geographic lon/lat degrees (WGS84 / NAD83) into local metric ENU so 3D geometry is proportional.
    let (origin, positions) = if is_geographic {
        let mut bounds = Aabb::EMPTY;
        for &p in &all_pts {
            bounds.grow(p);
        }
        let c = bounds.center();
        let cos_lat = c.y.to_radians().cos();
        let m_per_deg_lon = 111_320.0 * cos_lat;
        let m_per_deg_lat = 110_540.0;
        let pos: Vec<[f32; 3]> = all_pts
            .iter()
            .map(|p| {
                [((p[0] - c.x) * m_per_deg_lon) as f32, ((p[1] - c.y) * m_per_deg_lat) as f32, (p[2] - c.z) as f32]
            })
            .collect();
        ([0.0, 0.0, c.z], pos)
    } else {
        let mut bounds = Aabb::EMPTY;
        for &p in &all_pts {
            bounds.grow(p);
        }
        let origin = bounds.center().to_array();
        let pos: Vec<[f32; 3]> = all_pts
            .iter()
            .map(|p| [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32])
            .collect();
        (origin, pos)
    };

    let n_total = positions.len();
    let mut scalars = Vec::new();
    // Add Elevation scalar first (matches I3S default drawingInfo field).
    scalars.push(ScalarArray {
        name: "Elevation".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: all_pts.iter().map(|p| p[2] as f32).collect(),
        units: Some("m".into()),
    });
    for (name, comps, vals) in scalar_bufs {
        if vals.len() == n_total * comps {
            scalars.push(ScalarArray {
                name,
                location: ScalarLocation::Point,
                components: comps as u32,
                values: vals,
                units: None,
            });
        }
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("slpk").to_string();
    let mut scene = Scene::new(&stem);
    scene.metadata.insert("format".into(), "SLPK".into());
    scene.metadata.insert("up".into(), "+z".into());
    scene.points.push(PointData {
        name: stem.clone(),
        origin,
        positions,
        normals: None,
        colors: (has_colors && all_colors.len() == n_total).then_some(all_colors),
        scalars,
        sweeps: Vec::new(),
    });
    scene.instances.push(Instance {
        name: stem,
        geometry: Geometry::Points(0),
        material: None,
        transform: glam::DMat4::IDENTITY.to_cols_array(),
        visible: true,
        source_id: 1,
    });
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as Esri SLPK (forced by --force-reader={h})", path.display()),
        None => {
            format!("loaded {} as Esri SLPK ({n_total} points across {} node(s))", path.display(), geom_nodes.len())
        }
    });
    scene.touch();
    Ok(scene)
}
