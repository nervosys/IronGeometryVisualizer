//! Native pure-Rust Alembic Ogawa (`.abc`) reader.
//!
//! Parses the Ogawa binary archive format (`Ogawa\xff\x00\x01`, `AbcCoreOgawa`) directly into an
//! [`igv_scene::Scene`], supporting:
//! - `AbcGeom_Xform_v3`: static and animated hierarchical transforms (`.ops` + `.vals` covering
//!   scale, translate, axis-angle rotate, matrix 4x4, rotateX/Y/Z, plus `.inherits` and `visible`)
//! - `AbcGeom_PolyMesh_v1` / `AbcGeom_SubD_v1`: triangulated polygon meshes with outward CCW
//!   winding, `uv` and `N` (both indexed Compound `.vals`/`.indices` and direct Array forms,
//!   `faceVarying` / `vertex` / `varying` / `uniform` scopes), optional `.arbGeomParams` RGB/RGBA
//!   vertex colors, and animated `P`/`N` deformations via [`igv_scene::MorphBinding`]
//! - `AbcGeom_Curve_v2`: open and periodic polylines (`P`, `nVertices`) into [`MeshData::lines`]
//! - `AbcGeom_Points_v1`: point sets into [`PointData`]
//! - `AbcGeom_Camera_v1`: document cameras (`.core` aperture/focal length/clip planes) into
//!   [`igv_scene::SceneCamera`]

use glam::{DMat3, DMat4, DQuat, DVec3, Vec3};
use igv_scene::{
    AnimationChannel, AnimationClip, ChannelPath, Geometry, Instance, Interpolation, LoadError, MeshData, MorphBinding,
    MorphTarget, PbrMaterial, PointData, Scene, SceneCamera, SceneNode,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const DATA_BIT: u64 = 1u64 << 63;
const MAX_GROUP_CHILDREN: u64 = 1_000_000;
const MAX_TRAVERSAL_DEPTH: usize = 128;
const HASH_PREFIX_LEN: usize = 16;
const MAX_MORPH_SAMPLES: usize = 120;

/// True when `path` has the `.abc` extension.
pub(crate) fn is_alembic_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("abc"))
}

/// True when `hint` names the Alembic format (`abc`, `alembic`).
pub(crate) fn is_alembic_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("abc") || h.eq_ignore_ascii_case("alembic")
}

/// True when `bytes` begins with an Alembic Ogawa archive header (`Ogawa` + frozen flag + ver 0.1).
pub(crate) fn looks_like_alembic_ogawa(bytes: &[u8]) -> bool {
    bytes.len() >= 16
        && &bytes[..5] == b"Ogawa"
        && (bytes[5] == 0xFF || bytes[5] == 0x00)
        && bytes[6] == 0x00
        && bytes[7] == 0x01
}

/// Load an Alembic Ogawa (`.abc`) archive from pre-read bytes.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("alembic").to_string();
    let mut scene = parse_alembic_bytes(bytes, &name)?;
    scene.metadata.insert("format".into(), "Alembic".into());
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as Alembic Ogawa (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as Alembic Ogawa ({} meshes, {} points, {} animations)",
            path.display(),
            scene.meshes.len(),
            scene.points.len(),
            scene.animations.len()
        ),
    });
    scene.touch();
    Ok(scene)
}

#[derive(Debug, Clone)]
struct TimeSampling {
    max_samples: u32,
    time_per_cycle: f64,
    times: Vec<f64>,
}

impl TimeSampling {
    fn sample_time(&self, idx: usize) -> f64 {
        if self.times.is_empty() {
            return idx as f64 * self.time_per_cycle;
        }
        if self.times.len() == 1 {
            return self.times[0] + (idx as f64) * self.time_per_cycle;
        }
        if self.time_per_cycle <= 0.0 || self.times.len() >= self.max_samples as usize {
            return self.times[idx.min(self.times.len() - 1)];
        }
        let n = self.times.len();
        let cycle = (idx / n) as f64;
        self.times[idx % n] + cycle * self.time_per_cycle
    }
}

struct Ogawa<'a> {
    buf: &'a [u8],
    time_samplings: Vec<TimeSampling>,
    indexed_meta: Vec<String>,
}

impl<'a> Ogawa<'a> {
    fn open(buf: &'a [u8]) -> Result<(Self, u64, BTreeMap<String, String>), LoadError> {
        if !looks_like_alembic_ogawa(buf) {
            return Err(LoadError::Parse("not a valid Alembic Ogawa archive (missing Ogawa header)".into()));
        }
        let root_off = read_u64(buf, 8)?;
        if root_off == 0 || (root_off & DATA_BIT) != 0 {
            return Err(LoadError::Parse("invalid Alembic Ogawa root group offset".into()));
        }
        let root = read_group_raw(buf, root_off)?;
        if root.len() < 6 {
            return Err(LoadError::Parse(format!(
                "Alembic Ogawa root group has {} children (expected >= 6)",
                root.len()
            )));
        }

        // Verify file version & archive version blobs are readable.
        let fv_bytes = read_data_raw(buf, root[0])?;
        let av_bytes = read_data_raw(buf, root[1])?;
        if fv_bytes.len() < 4 || av_bytes.len() < 4 {
            return Err(LoadError::Parse("truncated Alembic Ogawa version metadata".into()));
        }
        let top_obj = root[2];
        if top_obj == 0 || (top_obj & DATA_BIT) != 0 {
            return Err(LoadError::Parse("Alembic archive has no top object group".into()));
        }

        // Archive metadata (`key=value;...`).
        let mut metadata = BTreeMap::new();
        if let Ok(meta_bytes) = read_data_raw(buf, root[3]) {
            let meta_str = String::from_utf8_lossy(meta_bytes);
            for (k, v) in parse_meta_pairs(&meta_str) {
                metadata.insert(k.to_string(), v.to_string());
            }
        }

        // Time samplings (`root[4]`).
        let ts_bytes = read_data_raw(buf, root[4])?;
        let time_samplings = parse_time_samplings(ts_bytes)?;

        // Indexed metadata (`root[5]`, index 0 is always "").
        let idx_bytes = read_data_raw(buf, root[5])?;
        let indexed_meta = parse_indexed_meta(idx_bytes)?;

        Ok((Self { buf, time_samplings, indexed_meta }, top_obj, metadata))
    }

    fn group(&self, off: u64) -> Result<Vec<u64>, LoadError> {
        read_group_raw(self.buf, off)
    }

    fn data(&self, off: u64) -> Result<&'a [u8], LoadError> {
        read_data_raw(self.buf, off)
    }

    fn meta_by_index(&self, idx: usize) -> &str {
        self.indexed_meta.get(idx).map(String::as_str).unwrap_or("")
    }

    fn sample_time(&self, ts_idx: usize, sample_idx: usize) -> f64 {
        self.time_samplings.get(ts_idx).map_or(0.0, |ts| ts.sample_time(sample_idx))
    }
}

#[derive(Debug, Clone)]
struct PropHeader {
    name: String,
    ptype: u8, // 0=compound, 1=scalar, 2=array, 3=scalar-as-array
    pod: u8,
    extent: u8,
    next_sample: usize,
    first_changed: usize,
    last_changed: usize,
    ts_idx: usize,
    meta: String,
    child_off: u64,
}

impl PropHeader {
    fn is_compound(&self) -> bool {
        self.ptype == 0
    }

    fn is_array_like(&self) -> bool {
        self.ptype == 2 || self.ptype == 3
    }

    fn num_samples(&self) -> usize {
        self.next_sample.max(1)
    }

    fn is_constant(&self) -> bool {
        self.next_sample <= 1 || (self.first_changed == 0 && self.last_changed == 0)
    }

    /// Map logical sample index `i` to the stored sample index inside the Ogawa property group.
    fn stored_index(&self, i: usize, stored_count: usize) -> usize {
        if stored_count <= 1 || (self.first_changed == 0 && self.last_changed == 0) {
            return 0;
        }
        let raw = if i < self.first_changed {
            0
        } else if i > self.last_changed {
            self.last_changed - self.first_changed + 1
        } else {
            i - self.first_changed + 1
        };
        raw.min(stored_count - 1)
    }

    /// Read payload bytes for logical sample `i` (stripping the 16-byte Ogawa hash prefix).
    fn sample_payload<'a>(&self, ogawa: &Ogawa<'a>, i: usize) -> Result<&'a [u8], LoadError> {
        if self.child_off == 0 || (self.child_off & DATA_BIT) != 0 {
            return Ok(&[]);
        }
        let children = ogawa.group(self.child_off)?;
        if children.is_empty() {
            return Ok(&[]);
        }
        let entry = if self.is_array_like() {
            let stored = children.len() / 2;
            if stored == 0 {
                return Ok(&[]);
            }
            let si = self.stored_index(i, stored);
            children[si * 2]
        } else {
            let si = self.stored_index(i, children.len());
            children[si]
        };
        if entry == 0 || (entry & DATA_BIT) == 0 {
            return Ok(&[]);
        }
        let raw = ogawa.data(entry)?;
        if raw.len() <= HASH_PREFIX_LEN {
            return Ok(&[]);
        }
        Ok(&raw[HASH_PREFIX_LEN..])
    }
}

fn read_u32(buf: &[u8], off: usize) -> Result<u32, LoadError> {
    let slice = buf
        .get(off..off.checked_add(4).ok_or_else(|| LoadError::Parse("offset overflow".into()))?)
        .ok_or_else(|| LoadError::Parse("truncated Alembic Ogawa stream (u32)".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(buf: &[u8], off: usize) -> Result<u64, LoadError> {
    let slice = buf
        .get(off..off.checked_add(8).ok_or_else(|| LoadError::Parse("offset overflow".into()))?)
        .ok_or_else(|| LoadError::Parse("truncated Alembic Ogawa stream (u64)".into()))?;
    Ok(u64::from_le_bytes([slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7]]))
}

fn read_f64(buf: &[u8], off: usize) -> Result<f64, LoadError> {
    let slice = buf
        .get(off..off.checked_add(8).ok_or_else(|| LoadError::Parse("offset overflow".into()))?)
        .ok_or_else(|| LoadError::Parse("truncated Alembic Ogawa stream (f64)".into()))?;
    Ok(f64::from_le_bytes([slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7]]))
}

fn read_group_raw(buf: &[u8], off: u64) -> Result<Vec<u64>, LoadError> {
    if off == 0 {
        return Ok(Vec::new());
    }
    if (off & DATA_BIT) != 0 {
        return Err(LoadError::Parse("expected Ogawa group, found data entry".into()));
    }
    let pos = usize::try_from(off).map_err(|_| LoadError::Parse("Ogawa group offset out of range".into()))?;
    let count = read_u64(buf, pos)?;
    if count > MAX_GROUP_CHILDREN {
        return Err(LoadError::Parse(format!("Ogawa group child count {count} exceeds limit")));
    }
    let count = count as usize;
    let byte_len = count.checked_mul(8).ok_or_else(|| LoadError::Parse("Ogawa group size overflow".into()))?;
    let start = pos.checked_add(8).ok_or_else(|| LoadError::Parse("Ogawa group offset overflow".into()))?;
    let end = start.checked_add(byte_len).ok_or_else(|| LoadError::Parse("Ogawa group end overflow".into()))?;
    let slice = buf.get(start..end).ok_or_else(|| LoadError::Parse("truncated Ogawa group children".into()))?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.as_chunks::<8>().0 {
        out.push(u64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]));
    }
    Ok(out)
}

fn read_data_raw(buf: &[u8], entry: u64) -> Result<&[u8], LoadError> {
    if entry == 0 {
        return Ok(&[]);
    }
    if (entry & DATA_BIT) == 0 {
        return Err(LoadError::Parse("expected Ogawa data entry, found group".into()));
    }
    let off = entry & !DATA_BIT;
    if off == 0 {
        return Ok(&[]);
    }
    let pos = usize::try_from(off).map_err(|_| LoadError::Parse("Ogawa data offset out of range".into()))?;
    let size = read_u64(buf, pos)?;
    let size = usize::try_from(size).map_err(|_| LoadError::Parse("Ogawa data size out of range".into()))?;
    let start = pos.checked_add(8).ok_or_else(|| LoadError::Parse("Ogawa data start overflow".into()))?;
    let end = start.checked_add(size).ok_or_else(|| LoadError::Parse("Ogawa data end overflow".into()))?;
    buf.get(start..end).ok_or_else(|| LoadError::Parse("truncated Ogawa data payload".into()))
}

fn parse_time_samplings(bytes: &[u8]) -> Result<Vec<TimeSampling>, LoadError> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < bytes.len() {
        if p + 16 > bytes.len() {
            return Err(LoadError::Parse("truncated Alembic time samplings".into()));
        }
        let max_samples = read_u32(bytes, p)?;
        p += 4;
        let time_per_cycle = read_f64(bytes, p)?;
        p += 8;
        let num_times = read_u32(bytes, p)? as usize;
        p += 4;
        let times_bytes = num_times.checked_mul(8).ok_or_else(|| LoadError::Parse("time sampling overflow".into()))?;
        if p.checked_add(times_bytes).is_none_or(|end| end > bytes.len()) {
            return Err(LoadError::Parse("truncated Alembic time sampling values".into()));
        }
        let mut times = Vec::with_capacity(num_times);
        for _ in 0..num_times {
            times.push(read_f64(bytes, p)?);
            p += 8;
        }
        out.push(TimeSampling { max_samples, time_per_cycle, times });
    }
    Ok(out)
}

fn parse_indexed_meta(bytes: &[u8]) -> Result<Vec<String>, LoadError> {
    let mut out = vec![String::new()];
    let mut p = 0usize;
    while p < bytes.len() {
        let len = bytes[p] as usize;
        p += 1;
        if p + len > bytes.len() {
            return Err(LoadError::Parse("truncated Alembic indexed metadata".into()));
        }
        out.push(String::from_utf8_lossy(&bytes[p..p + len]).into_owned());
        p += len;
    }
    Ok(out)
}

fn parse_meta_pairs(meta: &str) -> Vec<(&str, &str)> {
    meta.split(';')
        .filter_map(|part| {
            let (k, v) = part.split_once('=')?;
            Some((k.trim(), v.trim()))
        })
        .collect()
}

fn meta_value<'a>(meta: &'a str, key: &str) -> Option<&'a str> {
    parse_meta_pairs(meta).into_iter().find_map(|(k, v)| (k == key).then_some(v))
}

fn parse_child_object_headers(
    ogawa: &Ogawa<'_>,
    hdrs: &[u8],
    expected_count: usize,
) -> Result<Vec<(String, String)>, LoadError> {
    let mut out = Vec::with_capacity(expected_count);
    let mut p = 0usize;
    while out.len() < expected_count && p + 4 <= hdrs.len() {
        let name_len = read_u32(hdrs, p)? as usize;
        p += 4;
        if p.checked_add(name_len).is_none_or(|e| e > hdrs.len()) {
            return Err(LoadError::Parse("truncated Alembic object header name".into()));
        }
        let name = String::from_utf8_lossy(&hdrs[p..p + name_len]).into_owned();
        p += name_len;
        if p >= hdrs.len() {
            return Err(LoadError::Parse("truncated Alembic object header metadata index".into()));
        }
        let meta_idx = hdrs[p];
        p += 1;
        let meta = if meta_idx == 0xFF {
            let meta_len = read_u32(hdrs, p)? as usize;
            p += 4;
            if p.checked_add(meta_len).is_none_or(|e| e > hdrs.len()) {
                return Err(LoadError::Parse("truncated Alembic inline object metadata".into()));
            }
            let s = String::from_utf8_lossy(&hdrs[p..p + meta_len]).into_owned();
            p += meta_len;
            s
        } else {
            ogawa.meta_by_index(meta_idx as usize).to_string()
        };
        out.push((name, meta));
    }
    Ok(out)
}

fn read_sized_uint(bytes: &[u8], p: &mut usize, size_hint: u8) -> Result<usize, LoadError> {
    match size_hint {
        0 => {
            let b = *bytes.get(*p).ok_or_else(|| LoadError::Parse("truncated property header (u8)".into()))?;
            *p += 1;
            Ok(b as usize)
        }
        1 => {
            let slice =
                bytes.get(*p..*p + 2).ok_or_else(|| LoadError::Parse("truncated property header (u16)".into()))?;
            *p += 2;
            Ok(u16::from_le_bytes([slice[0], slice[1]]) as usize)
        }
        _ => {
            let v = read_u32(bytes, *p)? as usize;
            *p += 4;
            Ok(v)
        }
    }
}

fn parse_compound_properties(ogawa: &Ogawa<'_>, grp_off: u64) -> Result<Vec<PropHeader>, LoadError> {
    if grp_off == 0 || (grp_off & DATA_BIT) != 0 {
        return Ok(Vec::new());
    }
    let ch = ogawa.group(grp_off)?;
    if ch.len() < 2 {
        return Ok(Vec::new());
    }
    let hdr_entry = *ch.last().unwrap();
    if hdr_entry == 0 || (hdr_entry & DATA_BIT) == 0 {
        return Ok(Vec::new());
    }
    let hdrs = ogawa.data(hdr_entry)?;
    let num_props = ch.len() - 1;
    let mut out = Vec::with_capacity(num_props);
    let mut p = 0usize;
    for &child_off in &ch[..num_props] {
        if p + 4 > hdrs.len() {
            break;
        }
        let info = read_u32(hdrs, p)?;
        p += 4;
        let ptype = (info & 0x3) as u8;
        let size_hint = ((info >> 2) & 0x3) as u8;
        let pod = ((info >> 4) & 0xF) as u8;
        let has_ts = ((info >> 8) & 0x1) != 0;
        let has_fc = ((info >> 9) & 0x1) != 0;
        let is_same = ((info >> 11) & 0x1) != 0;
        let extent = ((info >> 12) & 0xFF) as u8;
        let meta_idx = ((info >> 20) & 0xFF) as u8;

        let (next_sample, first_changed, last_changed, ts_idx) = if ptype != 0 {
            let ns = read_sized_uint(hdrs, &mut p, size_hint)?;
            let (fc, lc) = if has_fc {
                let fc = read_sized_uint(hdrs, &mut p, size_hint)?;
                let lc = read_sized_uint(hdrs, &mut p, size_hint)?;
                (fc, lc)
            } else if is_same || ns <= 1 {
                (0, 0)
            } else {
                (1, ns.saturating_sub(1))
            };
            let ts = if has_ts { read_sized_uint(hdrs, &mut p, size_hint)? } else { 0 };
            (ns, fc, lc, ts)
        } else {
            (0, 0, 0, 0)
        };

        let name_len = read_sized_uint(hdrs, &mut p, size_hint)?;
        if p.checked_add(name_len).is_none_or(|e| e > hdrs.len()) {
            return Err(LoadError::Parse("truncated Alembic property name".into()));
        }
        let name = String::from_utf8_lossy(&hdrs[p..p + name_len]).into_owned();
        p += name_len;

        let meta = if meta_idx == 0xFF {
            let meta_len = read_sized_uint(hdrs, &mut p, size_hint)?;
            if p.checked_add(meta_len).is_none_or(|e| e > hdrs.len()) {
                return Err(LoadError::Parse("truncated Alembic inline property metadata".into()));
            }
            let s = String::from_utf8_lossy(&hdrs[p..p + meta_len]).into_owned();
            p += meta_len;
            s
        } else {
            ogawa.meta_by_index(meta_idx as usize).to_string()
        };

        out.push(PropHeader {
            name,
            ptype,
            pod,
            extent,
            next_sample,
            first_changed,
            last_changed,
            ts_idx,
            meta,
            child_off,
        });
    }
    Ok(out)
}

fn find_prop<'a>(props: &'a [PropHeader], name: &str) -> Option<&'a PropHeader> {
    props.iter().find(|p| p.name == name)
}

fn decode_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn decode_f64_vec(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

fn decode_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn decode_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn decode_vec3_f32(bytes: &[u8], pod: u8) -> Vec<[f32; 3]> {
    if pod == 11 {
        let v = decode_f64_vec(bytes);
        v.as_chunks::<3>().0.iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect()
    } else {
        let v = decode_f32_vec(bytes);
        v.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect()
    }
}

/// Evaluate Alembic `.ops` + `.vals` into a column-vector `DMat4`.
fn eval_xform_ops(ops: &[u8], vals: &[f64]) -> DMat4 {
    let mut acc = DMat4::IDENTITY;
    let mut vi = 0usize;
    for &op_byte in ops {
        let op_type = (op_byte >> 4) & 0xF;
        let m = match op_type {
            // kScaleOperation (3)
            0 => {
                if vi + 3 > vals.len() {
                    break;
                }
                let s = DVec3::new(vals[vi], vals[vi + 1], vals[vi + 2]);
                vi += 3;
                DMat4::from_scale(s)
            }
            // kTranslateOperation (3)
            1 => {
                if vi + 3 > vals.len() {
                    break;
                }
                let t = DVec3::new(vals[vi], vals[vi + 1], vals[vi + 2]);
                vi += 3;
                DMat4::from_translation(t)
            }
            // kRotateOperation (axis xyz + angle_deg)
            2 => {
                if vi + 4 > vals.len() {
                    break;
                }
                let axis = DVec3::new(vals[vi], vals[vi + 1], vals[vi + 2]);
                let deg = vals[vi + 3];
                vi += 4;
                if let Some(unit) = axis.try_normalize() {
                    DMat4::from_axis_angle(unit, deg.to_radians())
                } else {
                    DMat4::IDENTITY
                }
            }
            // kMatrixOperation (16 f64 row-vector Imath::M44d == column-vector DMat4::from_cols_array)
            3 => {
                if vi + 16 > vals.len() {
                    break;
                }
                let mut arr = [0.0f64; 16];
                arr.copy_from_slice(&vals[vi..vi + 16]);
                vi += 16;
                DMat4::from_cols_array(&arr)
            }
            // kRotateXOperation (1 angle_deg)
            4 => {
                if vi + 1 > vals.len() {
                    break;
                }
                let deg = vals[vi];
                vi += 1;
                DMat4::from_rotation_x(deg.to_radians())
            }
            // kRotateYOperation (1 angle_deg)
            5 => {
                if vi + 1 > vals.len() {
                    break;
                }
                let deg = vals[vi];
                vi += 1;
                DMat4::from_rotation_y(deg.to_radians())
            }
            // kRotateZOperation (1 angle_deg)
            6 => {
                if vi + 1 > vals.len() {
                    break;
                }
                let deg = vals[vi];
                vi += 1;
                DMat4::from_rotation_z(deg.to_radians())
            }
            _ => DMat4::IDENTITY,
        };
        acc *= m;
    }
    acc
}

/// Safe TRS decomposition of an affine `DMat4` (handles reflections and near-zero scale without panicking).
fn decompose_dmat4(m: DMat4) -> ([f64; 3], [f64; 4], [f64; 3]) {
    let t = [m.w_axis.x, m.w_axis.y, m.w_axis.z];
    let mut cx = m.x_axis.truncate();
    let mut cy = m.y_axis.truncate();
    let mut cz = m.z_axis.truncate();
    let mut sx = cx.length();
    let sy = cy.length();
    let sz = cz.length();
    let det = DMat3::from_cols(cx, cy, cz).determinant();
    if det < 0.0 {
        sx = -sx;
    }
    cx = if sx.abs() > 1e-12 { cx / sx } else { DVec3::X };
    cy = if sy.abs() > 1e-12 { cy / sy } else { DVec3::Y };
    cz = if sz.abs() > 1e-12 { cz / sz } else { DVec3::Z };
    let rot_mat = DMat3::from_cols(cx, cy, cz);
    let q = DQuat::from_mat3(&rot_mat);
    let q = if q.length_squared() > 1e-12 { q.normalize() } else { DQuat::IDENTITY };
    ([sx, sy, sz], [q.x, q.y, q.z, q.w], t)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GeomScope {
    Vertex,
    FaceVarying,
    Uniform,
    Constant,
}

fn parse_geo_scope(meta: &str) -> GeomScope {
    match meta_value(meta, "geoScope") {
        Some("fvr") => GeomScope::FaceVarying,
        Some("uni") => GeomScope::Uniform,
        Some("con") => GeomScope::Constant,
        _ => GeomScope::Vertex,
    }
}

struct GeomParamF32 {
    scope: GeomScope,
    extent: usize,
    values: Vec<f32>,
    indices: Option<Vec<u32>>,
}

impl GeomParamF32 {
    fn read_from_prop(ogawa: &Ogawa<'_>, prop: &PropHeader, sample: usize) -> Result<Option<Self>, LoadError> {
        let scope = parse_geo_scope(&prop.meta);
        if prop.is_compound() {
            let sub = parse_compound_properties(ogawa, prop.child_off)?;
            let Some(vals_prop) = find_prop(&sub, ".vals") else {
                return Ok(None);
            };
            if vals_prop.pod != 10 && vals_prop.pod != 11 {
                return Ok(None);
            }
            let raw = vals_prop.sample_payload(ogawa, sample)?;
            if raw.is_empty() {
                return Ok(None);
            }
            let values = if vals_prop.pod == 11 {
                decode_f64_vec(raw).into_iter().map(|x| x as f32).collect()
            } else {
                decode_f32_vec(raw)
            };
            let indices = if let Some(idx_prop) = find_prop(&sub, ".indices") {
                let iraw = idx_prop.sample_payload(ogawa, sample)?;
                if iraw.is_empty() { None } else { Some(decode_u32_vec(iraw)) }
            } else {
                None
            };
            let extent = vals_prop.extent.max(1) as usize;
            let scope =
                if meta_value(&prop.meta, "geoScope").is_some() { scope } else { parse_geo_scope(&vals_prop.meta) };
            Ok(Some(Self { scope, extent, values, indices }))
        } else if prop.pod == 10 || prop.pod == 11 {
            let raw = prop.sample_payload(ogawa, sample)?;
            if raw.is_empty() {
                return Ok(None);
            }
            let values = if prop.pod == 11 {
                decode_f64_vec(raw).into_iter().map(|x| x as f32).collect()
            } else {
                decode_f32_vec(raw)
            };
            let extent = prop.extent.max(1) as usize;
            Ok(Some(Self { scope, extent, values, indices: None }))
        } else {
            Ok(None)
        }
    }

    fn lookup(&self, vert_idx: usize, corner_idx: usize, face_idx: usize) -> Option<&[f32]> {
        let raw_idx = match self.scope {
            GeomScope::FaceVarying => corner_idx,
            GeomScope::Vertex => vert_idx,
            GeomScope::Uniform => face_idx,
            GeomScope::Constant => 0,
        };
        let val_idx = match &self.indices {
            Some(idxs) => *idxs.get(raw_idx)? as usize,
            None => raw_idx,
        };
        let start = val_idx.checked_mul(self.extent)?;
        self.values.get(start..start + self.extent)
    }

    fn effective_scope(&self, num_verts: usize, num_corners: usize, num_faces: usize) -> GeomScope {
        let len = self.indices.as_ref().map_or(self.values.len() / self.extent.max(1), Vec::len);
        match self.scope {
            GeomScope::FaceVarying if len == num_corners => GeomScope::FaceVarying,
            GeomScope::Vertex if len == num_verts => GeomScope::Vertex,
            GeomScope::Uniform if len == num_faces => GeomScope::Uniform,
            GeomScope::Constant if len >= 1 => GeomScope::Constant,
            _ => {
                if len == num_corners {
                    GeomScope::FaceVarying
                } else if len == num_verts {
                    GeomScope::Vertex
                } else if len == num_faces {
                    GeomScope::Uniform
                } else {
                    GeomScope::Constant
                }
            }
        }
    }
}

struct Builder<'a> {
    ogawa: &'a Ogawa<'a>,
    scene: Scene,
    channels: Vec<AnimationChannel>,
    max_time: f64,
    default_mat: usize,
}

impl<'a> Builder<'a> {
    fn walk_object(
        &mut self,
        grp_off: u64,
        obj_name: &str,
        obj_meta: &str,
        parent_node: Option<usize>,
        parent_visible: bool,
        depth: usize,
    ) -> Result<(), LoadError> {
        if depth > MAX_TRAVERSAL_DEPTH {
            return Err(LoadError::Parse("Alembic object hierarchy exceeds max depth".into()));
        }
        let ch = self.ogawa.group(grp_off)?;
        if ch.is_empty() {
            return Ok(());
        }

        // Parse `.prop` (child 0).
        let props = if ch[0] != 0 && (ch[0] & DATA_BIT) == 0 {
            parse_compound_properties(self.ogawa, ch[0])?
        } else {
            Vec::new()
        };

        // Visibility property (`visible`: -1=deferred/inherit, 0=hidden, 1=visible).
        let visible = if let Some(vis_prop) = find_prop(&props, "visible") {
            match vis_prop.sample_payload(self.ogawa, 0)?.first().copied() {
                Some(0) => false,
                Some(1) => true,
                _ => parent_visible,
            }
        } else {
            parent_visible
        };

        // Determine schema from object metadata or `.xform`/`.geom` child properties.
        let mut current_node = parent_node;
        if let Some(xform_prop) = find_prop(&props, ".xform") {
            let node_idx = self.build_xform_node(obj_name, xform_prop, parent_node)?;
            current_node = Some(node_idx);
        }

        if let Some(geom_prop) = find_prop(&props, ".geom") {
            let schema = meta_value(&geom_prop.meta, "schema").or_else(|| meta_value(obj_meta, "schema")).unwrap_or("");
            if schema.contains("PolyMesh") || schema.contains("SubD") {
                self.build_polymesh(obj_name, geom_prop, current_node, visible)?;
            } else if schema.contains("Curve") {
                self.build_curves(obj_name, geom_prop, current_node, visible)?;
            } else if schema.contains("Points") {
                self.build_points(obj_name, geom_prop, current_node, visible)?;
            } else if schema.contains("Camera") {
                self.build_camera(obj_name, geom_prop, current_node)?;
            }
        }

        // Recurse into child objects (children `1..ch.len()-1`).
        if ch.len() >= 3 {
            let num_children = ch.len() - 2;
            let hdr_entry = ch[ch.len() - 1];
            let child_hdrs = if hdr_entry != 0 && (hdr_entry & DATA_BIT) != 0 {
                let raw = self.ogawa.data(hdr_entry)?;
                parse_child_object_headers(self.ogawa, raw, num_children)?
            } else {
                Vec::new()
            };
            for i in 0..num_children {
                let child_off = ch[1 + i];
                if child_off == 0 || (child_off & DATA_BIT) != 0 {
                    continue;
                }
                let (cname, cmeta) = child_hdrs.get(i).map(|(n, m)| (n.as_str(), m.as_str())).unwrap_or(("object", ""));
                self.walk_object(child_off, cname, cmeta, current_node, visible, depth + 1)?;
            }
        }
        Ok(())
    }

    fn build_xform_node(
        &mut self,
        name: &str,
        xform_prop: &PropHeader,
        parent_node: Option<usize>,
    ) -> Result<usize, LoadError> {
        let sub = if xform_prop.is_compound() {
            parse_compound_properties(self.ogawa, xform_prop.child_off)?
        } else {
            Vec::new()
        };

        let inherits = match find_prop(&sub, ".inherits") {
            Some(p) => p.sample_payload(self.ogawa, 0)?.first().copied().unwrap_or(1) != 0,
            None => true,
        };
        let ops_prop = find_prop(&sub, ".ops");
        let vals_prop = find_prop(&sub, ".vals");

        let eval_at = |sample: usize| -> Result<DMat4, LoadError> {
            let (Some(op), Some(vp)) = (ops_prop, vals_prop) else {
                return Ok(DMat4::IDENTITY);
            };
            let ops = op.sample_payload(self.ogawa, sample)?;
            let vals_raw = vp.sample_payload(self.ogawa, sample)?;
            let vals = if vp.pod == 10 {
                decode_f32_vec(vals_raw).into_iter().map(f64::from).collect()
            } else {
                decode_f64_vec(vals_raw)
            };
            Ok(eval_xform_ops(ops, &vals))
        };

        let mat0 = eval_at(0)?;
        let (scale0, rot0, trans0) = decompose_dmat4(mat0);
        let node_idx = self.scene.nodes.len();
        self.scene.nodes.push(SceneNode {
            name: name.to_string(),
            parent: if inherits { parent_node } else { None },
            translation: trans0,
            rotation: rot0,
            scale: scale0,
            matrix: None,
            instances: Vec::new(),
            camera: None,
            world_transform: None,
        });

        // Emit animation channels if `.vals` or `.ops` varies across samples.
        let (n_samples, ts_idx) = match (vals_prop, ops_prop) {
            (Some(vp), _) if !vp.is_constant() => (vp.num_samples(), vp.ts_idx),
            (_, Some(op)) if !op.is_constant() => (op.num_samples(), op.ts_idx),
            _ => (1, 0),
        };
        if n_samples > 1 {
            let mut times = Vec::with_capacity(n_samples);
            let mut t_vals = Vec::with_capacity(n_samples * 3);
            let mut r_vals = Vec::with_capacity(n_samples * 4);
            let mut s_vals = Vec::with_capacity(n_samples * 3);
            let mut prev_q = DQuat::from_xyzw(rot0[0], rot0[1], rot0[2], rot0[3]);
            for s in 0..n_samples {
                let time = self.ogawa.sample_time(ts_idx, s);
                self.max_time = self.max_time.max(time);
                times.push(time);
                let m = eval_at(s)?;
                let (sc, rot, tr) = decompose_dmat4(m);
                let mut q = DQuat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
                if q.dot(prev_q) < 0.0 {
                    q = -q;
                }
                prev_q = q;
                t_vals.extend_from_slice(&tr);
                r_vals.extend_from_slice(&[q.x, q.y, q.z, q.w]);
                s_vals.extend_from_slice(&sc);
            }
            self.channels.push(AnimationChannel {
                node: node_idx,
                path: ChannelPath::Translation,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: t_vals,
            });
            self.channels.push(AnimationChannel {
                node: node_idx,
                path: ChannelPath::Rotation,
                interpolation: Interpolation::Linear,
                times: times.clone(),
                values: r_vals,
            });
            self.channels.push(AnimationChannel {
                node: node_idx,
                path: ChannelPath::Scale,
                interpolation: Interpolation::Linear,
                times,
                values: s_vals,
            });
        }
        Ok(node_idx)
    }

    fn ensure_node(&mut self, name: &str, parent_node: Option<usize>) -> usize {
        if let Some(idx) = parent_node {
            return idx;
        }
        let idx = self.scene.nodes.len();
        self.scene.nodes.push(SceneNode { name: name.to_string(), ..Default::default() });
        idx
    }

    fn build_polymesh(
        &mut self,
        name: &str,
        geom_prop: &PropHeader,
        parent_node: Option<usize>,
        visible: bool,
    ) -> Result<(), LoadError> {
        let sub = parse_compound_properties(self.ogawa, geom_prop.child_off)?;
        let Some(p_prop) = find_prop(&sub, "P") else {
            return Ok(());
        };
        let Some(fi_prop) = find_prop(&sub, ".faceIndices") else {
            return Ok(());
        };
        let Some(fc_prop) = find_prop(&sub, ".faceCounts") else {
            return Ok(());
        };

        let p0_raw = p_prop.sample_payload(self.ogawa, 0)?;
        let fi_raw = fi_prop.sample_payload(self.ogawa, 0)?;
        let fc_raw = fc_prop.sample_payload(self.ogawa, 0)?;
        if p0_raw.is_empty() || fi_raw.is_empty() || fc_raw.is_empty() {
            return Ok(());
        }

        let base_p = decode_vec3_f32(p0_raw, p_prop.pod);
        let face_indices = decode_i32_vec(fi_raw);
        let face_counts = decode_i32_vec(fc_raw);
        let num_verts = base_p.len();
        let num_corners = face_indices.len();
        let num_faces = face_counts.len();

        let uv_param = match find_prop(&sub, "uv") {
            Some(p) => GeomParamF32::read_from_prop(self.ogawa, p, 0)?,
            None => None,
        };
        let n_prop = find_prop(&sub, "N");
        let n_param = match n_prop {
            Some(p) => GeomParamF32::read_from_prop(self.ogawa, p, 0)?,
            None => None,
        };
        let color_param = self.find_color_param(&sub)?;

        // Decide whether we need per-corner vertex splitting (for face-varying/uniform UVs, normals, or colors).
        let uv_scope = uv_param.as_ref().map(|u| u.effective_scope(num_verts, num_corners, num_faces));
        let n_scope = n_param.as_ref().map(|n| n.effective_scope(num_verts, num_corners, num_faces));
        let c_scope = color_param.as_ref().map(|c| c.effective_scope(num_verts, num_corners, num_faces));
        let split_corners = matches!(uv_scope, Some(GeomScope::FaceVarying | GeomScope::Uniform))
            || matches!(n_scope, Some(GeomScope::FaceVarying | GeomScope::Uniform))
            || matches!(c_scope, Some(GeomScope::FaceVarying | GeomScope::Uniform));

        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Option<Vec<[f32; 3]>> = n_param.as_ref().map(|_| Vec::new());
        let mut uvs: Option<Vec<[f32; 2]>> = uv_param.as_ref().map(|_| Vec::new());
        let mut colors: Option<Vec<[f32; 4]>> = color_param.as_ref().map(|_| Vec::new());
        let mut indices: Vec<u32> = Vec::new();
        // Maps each output vertex back to `(orig_p_idx, orig_corner_idx, orig_face_idx)` for morph updates.
        let mut vert_map: Vec<(usize, usize, usize)> = Vec::new();

        if !split_corners {
            positions = base_p.clone();
            vert_map = (0..num_verts).map(|v| (v, v, 0)).collect();
            if let (Some(np), Some(ns)) = (&n_param, &mut normals) {
                ns.reserve(num_verts);
                for v in 0..num_verts {
                    let s = np.lookup(v, v, 0).unwrap_or(&[0.0, 0.0, 1.0]);
                    ns.push(normalize_vec3([s[0], s[1], s[2]]));
                }
            }
            if let (Some(up), Some(us)) = (&uv_param, &mut uvs) {
                us.reserve(num_verts);
                for v in 0..num_verts {
                    let s = up.lookup(v, v, 0).unwrap_or(&[0.0, 0.0]);
                    us.push([s[0], 1.0 - s[1]]);
                }
            }
            if let (Some(cp), Some(cs)) = (&color_param, &mut colors) {
                cs.reserve(num_verts);
                for v in 0..num_verts {
                    let s = cp.lookup(v, v, 0).unwrap_or(&[1.0, 1.0, 1.0]);
                    cs.push(slice_to_rgba(s));
                }
            }
        }

        // Walk faces, reversing Alembic's CW winding to outward CCW.
        let mut cursor = 0usize;
        let mut loop_verts: Vec<u32> = Vec::new();
        let mut loop_pts: Vec<Vec3> = Vec::new();
        for (face_idx, &raw_count) in face_counts.iter().enumerate() {
            let count = if raw_count > 0 { raw_count as usize } else { continue };
            if cursor + count > num_corners {
                break;
            }
            if count >= 3 {
                loop_verts.clear();
                loop_pts.clear();
                let mut valid = true;
                // Reverse corner order: `cursor + count - 1` down to `cursor`.
                for k in (0..count).rev() {
                    let corner_idx = cursor + k;
                    let raw_vi = face_indices[corner_idx];
                    if raw_vi < 0 || (raw_vi as usize) >= num_verts {
                        valid = false;
                        break;
                    }
                    let vi = raw_vi as usize;
                    loop_pts.push(Vec3::from(base_p[vi]));
                    if split_corners {
                        let out_vi = positions.len() as u32;
                        positions.push(base_p[vi]);
                        vert_map.push((vi, corner_idx, face_idx));
                        if let (Some(np), Some(ns)) = (&n_param, &mut normals) {
                            let s = np.lookup(vi, corner_idx, face_idx).unwrap_or(&[0.0, 0.0, 1.0]);
                            ns.push(normalize_vec3([s[0], s[1], s[2]]));
                        }
                        if let (Some(up), Some(us)) = (&uv_param, &mut uvs) {
                            let s = up.lookup(vi, corner_idx, face_idx).unwrap_or(&[0.0, 0.0]);
                            us.push([s[0], 1.0 - s[1]]);
                        }
                        if let (Some(cp), Some(cs)) = (&color_param, &mut colors) {
                            let s = cp.lookup(vi, corner_idx, face_idx).unwrap_or(&[1.0, 1.0, 1.0]);
                            cs.push(slice_to_rgba(s));
                        }
                        loop_verts.push(out_vi);
                    } else {
                        loop_verts.push(vi as u32);
                    }
                }
                if valid {
                    triangulate_loop(&loop_pts, &loop_verts, &mut indices);
                }
            }
            cursor += count;
        }

        if indices.is_empty() {
            return Ok(());
        }

        let mut mesh = MeshData {
            name: name.to_string(),
            origin: [0.0; 3],
            positions,
            normals,
            uvs,
            colors,
            tangents: None,
            indices,
            lines: Vec::new(),
            line_color: None,
            scalars: Vec::new(),
        };
        if mesh.normals.is_none() {
            mesh.compute_normals();
        }

        let mesh_idx = self.scene.meshes.len();
        let base_positions = mesh.positions.clone();
        let base_normals = mesh.normals.clone();
        self.scene.meshes.push(Arc::new(mesh));

        let inst_idx = self.scene.instances.len();
        self.scene.instances.push(Instance {
            name: name.to_string(),
            geometry: Geometry::Mesh(mesh_idx),
            material: Some(self.default_mat),
            transform: DMat4::IDENTITY.to_cols_array(),
            visible,
            source_id: inst_idx as u64 + 1,
        });

        let node_idx = self.ensure_node(name, parent_node);
        self.scene.nodes[node_idx].instances.push(inst_idx);

        // Animated `P` -> MorphBinding + Linear Weights AnimationChannel.
        if !p_prop.is_constant() && p_prop.num_samples() > 1 {
            self.attach_mesh_morphs(
                mesh_idx,
                node_idx,
                p_prop,
                n_prop,
                &base_positions,
                &base_normals,
                &vert_map,
                num_verts,
            )?;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attach_mesh_morphs(
        &mut self,
        mesh_idx: usize,
        node_idx: usize,
        p_prop: &PropHeader,
        n_prop: Option<&PropHeader>,
        base_positions: &[[f32; 3]],
        base_normals: &Option<Vec<[f32; 3]>>,
        vert_map: &[(usize, usize, usize)],
        expected_p_len: usize,
    ) -> Result<(), LoadError> {
        let total = p_prop.num_samples();
        let step = if total > MAX_MORPH_SAMPLES { total.div_ceil(MAX_MORPH_SAMPLES) } else { 1 };
        let mut sample_indices: Vec<usize> = (0..total).step_by(step).collect();
        if *sample_indices.last().unwrap_or(&0) != total - 1 {
            sample_indices.push(total - 1);
        }
        if sample_indices.len() < 2 {
            return Ok(());
        }

        let has_anim_n = n_prop.is_some_and(|np| !np.is_constant()) && base_normals.is_some();
        let mut targets = Vec::with_capacity(sample_indices.len() - 1);
        let mut times = Vec::with_capacity(sample_indices.len());
        times.push(self.ogawa.sample_time(p_prop.ts_idx, sample_indices[0]));

        for &si in &sample_indices[1..] {
            let p_raw = p_prop.sample_payload(self.ogawa, si)?;
            let ps = decode_vec3_f32(p_raw, p_prop.pod);
            if ps.len() != expected_p_len {
                // Topology changed on this sample — stop morph extraction gracefully.
                break;
            }
            let time = self.ogawa.sample_time(p_prop.ts_idx, si);
            self.max_time = self.max_time.max(time);
            times.push(time);

            let mut dp = Vec::with_capacity(base_positions.len());
            for (out_i, &(orig_vi, _, _)) in vert_map.iter().enumerate() {
                let p = ps[orig_vi];
                let b = base_positions[out_i];
                dp.push([p[0] - b[0], p[1] - b[1], p[2] - b[2]]);
            }

            let dn = if has_anim_n {
                if let (Some(np), Some(bn)) = (n_prop, base_normals) {
                    if let Some(n_samp) = GeomParamF32::read_from_prop(self.ogawa, np, si)? {
                        let mut deltas = Vec::with_capacity(bn.len());
                        for (out_i, &(orig_vi, corner_i, face_i)) in vert_map.iter().enumerate() {
                            let s = n_samp.lookup(orig_vi, corner_i, face_i).unwrap_or(&[0.0, 0.0, 1.0]);
                            let n = normalize_vec3([s[0], s[1], s[2]]);
                            let b = bn[out_i];
                            deltas.push([n[0] - b[0], n[1] - b[1], n[2] - b[2]]);
                        }
                        Some(deltas)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            targets.push(MorphTarget { positions: dp, normals: dn });
        }

        if targets.is_empty() {
            return Ok(());
        }

        let k = targets.len();
        let mut weights = vec![0.0f64; (k + 1) * k];
        for frame in 1..=k {
            weights[frame * k + (frame - 1)] = 1.0;
        }

        // MorphBinding binds to a dedicated node when this node already has another MorphBinding,
        // or directly to `node_idx` (and shares `parent_node` transform).
        let morph_node = if self.scene.morphs.iter().any(|m| m.node == node_idx) {
            let idx = self.scene.nodes.len();
            self.scene.nodes.push(SceneNode {
                name: format!("{}_morph", self.scene.nodes[node_idx].name),
                parent: Some(node_idx),
                ..Default::default()
            });
            idx
        } else {
            node_idx
        };

        self.scene.morphs.push(MorphBinding {
            mesh: mesh_idx,
            node: morph_node,
            base_positions: base_positions.to_vec(),
            base_normals: base_normals.clone(),
            targets,
            default_weights: vec![0.0f32; k],
        });
        self.channels.push(AnimationChannel {
            node: morph_node,
            path: ChannelPath::Weights,
            interpolation: Interpolation::Linear,
            times,
            values: weights,
        });
        Ok(())
    }

    fn find_color_param(&self, geom_sub: &[PropHeader]) -> Result<Option<GeomParamF32>, LoadError> {
        let Some(arb) = find_prop(geom_sub, ".arbGeomParams") else {
            return Ok(None);
        };
        if !arb.is_compound() {
            return Ok(None);
        }
        let params = parse_compound_properties(self.ogawa, arb.child_off)?;
        for p in &params {
            let interp = meta_value(&p.meta, "interpretation").unwrap_or("");
            let lname = p.name.to_ascii_lowercase();
            let is_color = interp.eq_ignore_ascii_case("rgb")
                || interp.eq_ignore_ascii_case("rgba")
                || lname == "cd"
                || lname == "cs"
                || lname == "color"
                || lname == "rgba"
                || lname == "rgb"
                || lname.starts_with("color");
            if !is_color {
                continue;
            }
            if let Some(gp) = GeomParamF32::read_from_prop(self.ogawa, p, 0)?
                && (gp.extent == 3 || gp.extent == 4)
            {
                return Ok(Some(gp));
            }
        }
        Ok(None)
    }

    fn build_curves(
        &mut self,
        name: &str,
        geom_prop: &PropHeader,
        parent_node: Option<usize>,
        visible: bool,
    ) -> Result<(), LoadError> {
        let sub = parse_compound_properties(self.ogawa, geom_prop.child_off)?;
        let Some(p_prop) = find_prop(&sub, "P") else {
            return Ok(());
        };
        let Some(nv_prop) = find_prop(&sub, "nVertices") else {
            return Ok(());
        };
        let p_raw = p_prop.sample_payload(self.ogawa, 0)?;
        let nv_raw = nv_prop.sample_payload(self.ogawa, 0)?;
        if p_raw.is_empty() || nv_raw.is_empty() {
            return Ok(());
        }
        let positions = decode_vec3_f32(p_raw, p_prop.pod);
        let n_verts = decode_i32_vec(nv_raw);
        let periodic = find_prop(&sub, "curveBasisAndType")
            .and_then(|p| p.sample_payload(self.ogawa, 0).ok())
            .and_then(|b| b.get(1).copied())
            == Some(1);

        let mut lines = Vec::new();
        let mut cursor = 0usize;
        for &raw_n in &n_verts {
            let n = if raw_n > 0 { raw_n as usize } else { continue };
            if cursor + n > positions.len() {
                break;
            }
            for j in 0..n.saturating_sub(1) {
                lines.push((cursor + j) as u32);
                lines.push((cursor + j + 1) as u32);
            }
            if periodic && n >= 3 {
                lines.push((cursor + n - 1) as u32);
                lines.push(cursor as u32);
            }
            cursor += n;
        }
        if lines.is_empty() {
            return Ok(());
        }

        let mesh = MeshData {
            name: name.to_string(),
            origin: [0.0; 3],
            positions,
            normals: None,
            uvs: None,
            colors: None,
            tangents: None,
            indices: Vec::new(),
            lines,
            line_color: None,
            scalars: Vec::new(),
        };
        let mesh_idx = self.scene.meshes.len();
        self.scene.meshes.push(Arc::new(mesh));
        let inst_idx = self.scene.instances.len();
        self.scene.instances.push(Instance {
            name: name.to_string(),
            geometry: Geometry::Mesh(mesh_idx),
            material: Some(self.default_mat),
            transform: DMat4::IDENTITY.to_cols_array(),
            visible,
            source_id: inst_idx as u64 + 1,
        });
        let node_idx = self.ensure_node(name, parent_node);
        self.scene.nodes[node_idx].instances.push(inst_idx);
        Ok(())
    }

    fn build_points(
        &mut self,
        name: &str,
        geom_prop: &PropHeader,
        parent_node: Option<usize>,
        visible: bool,
    ) -> Result<(), LoadError> {
        let sub = parse_compound_properties(self.ogawa, geom_prop.child_off)?;
        let Some(p_prop) = find_prop(&sub, "P") else {
            return Ok(());
        };
        let p_raw = p_prop.sample_payload(self.ogawa, 0)?;
        if p_raw.is_empty() {
            return Ok(());
        }
        let positions = decode_vec3_f32(p_raw, p_prop.pod);
        if positions.is_empty() {
            return Ok(());
        }
        let pt_idx = self.scene.points.len();
        self.scene.points.push(PointData {
            name: name.to_string(),
            origin: [0.0; 3],
            positions,
            normals: None,
            colors: None,
            scalars: Vec::new(),
            sweeps: Vec::new(),
        });
        let inst_idx = self.scene.instances.len();
        self.scene.instances.push(Instance {
            name: name.to_string(),
            geometry: Geometry::Points(pt_idx),
            material: Some(self.default_mat),
            transform: DMat4::IDENTITY.to_cols_array(),
            visible,
            source_id: inst_idx as u64 + 1,
        });
        let node_idx = self.ensure_node(name, parent_node);
        self.scene.nodes[node_idx].instances.push(inst_idx);
        Ok(())
    }

    fn build_camera(
        &mut self,
        name: &str,
        geom_prop: &PropHeader,
        parent_node: Option<usize>,
    ) -> Result<(), LoadError> {
        let sub = parse_compound_properties(self.ogawa, geom_prop.child_off)?;
        let Some(core_prop) = find_prop(&sub, ".core") else {
            return Ok(());
        };
        let raw = core_prop.sample_payload(self.ogawa, 0)?;
        let vals = decode_f64_vec(raw);
        if vals.len() < 16 {
            return Ok(());
        }
        // Alembic CameraSample `.core` layout (16 f64):
        // [0] focalLength (mm), [1] horizontalAperture (cm), [2] horizOffset,
        // [3] verticalAperture (cm), [4] vertOffset, [5] lensSqueezeRatio,
        // [6..10] overscan, [10] fStop, [11] focusDistance, [12..14] shutter,
        // [14] nearClippingPlane, [15] farClippingPlane.
        let focal_mm = vals[0].max(1e-3);
        let vert_ap_mm = (vals[3] * 10.0).max(1e-3);
        let fov_y_deg = (2.0 * (0.5 * vert_ap_mm / focal_mm).atan()).to_degrees().clamp(1.0, 179.0);
        let znear = if vals[14].is_finite() && vals[14] > 0.0 { vals[14] } else { 0.1 };
        let zfar = (vals[15].is_finite() && vals[15] > znear).then_some(vals[15]);

        let cam_idx = self.scene.cameras.len();
        let node_idx = self.ensure_node(name, parent_node);
        self.scene.cameras.push(SceneCamera {
            name: name.to_string(),
            node: Some(node_idx),
            orthographic: false,
            fov_y_deg,
            ortho_height: 1.0,
            znear,
            zfar,
            world_transform: DMat4::IDENTITY.to_cols_array(),
        });
        self.scene.nodes[node_idx].camera = Some(cam_idx);
        Ok(())
    }
}

fn compute_initial_world_transforms(scene: &mut Scene) {
    let n = scene.nodes.len();
    let mut world: Vec<Option<DMat4>> = vec![None; n];
    for i in 0..n {
        let mut chain = Vec::new();
        let mut cur = Some(i);
        let mut guard = 0usize;
        while let Some(idx) = cur {
            if world[idx].is_some() || guard > MAX_TRAVERSAL_DEPTH {
                break;
            }
            chain.push(idx);
            cur = scene.nodes[idx].parent;
            guard += 1;
        }
        for &idx in chain.iter().rev() {
            let nd = &scene.nodes[idx];
            let local = match nd.matrix {
                Some(arr) => DMat4::from_cols_array(&arr),
                None => DMat4::from_scale_rotation_translation(
                    DVec3::from(nd.scale),
                    DQuat::from_xyzw(nd.rotation[0], nd.rotation[1], nd.rotation[2], nd.rotation[3]),
                    DVec3::from(nd.translation),
                ),
            };
            let parent_m = nd.parent.and_then(|p| world.get(p).copied().flatten()).unwrap_or(DMat4::IDENTITY);
            world[idx] = Some(parent_m * local);
        }
    }
    for (idx, w) in world.into_iter().enumerate() {
        let m = w.unwrap_or(DMat4::IDENTITY);
        let arr = m.to_cols_array();
        scene.nodes[idx].world_transform = Some(arr);
        for &inst_i in &scene.nodes[idx].instances {
            if let Some(inst) = scene.instances.get_mut(inst_i) {
                inst.transform = arr;
            }
        }
        if let Some(cam_i) = scene.nodes[idx].camera
            && let Some(cam) = scene.cameras.get_mut(cam_i)
        {
            cam.world_transform = arr;
        }
    }
}

/// Parse Alembic Ogawa bytes into a [`Scene`].
pub(crate) fn parse_alembic_bytes(bytes: &[u8], name: &str) -> Result<Scene, LoadError> {
    let (ogawa, top_obj, metadata) = Ogawa::open(bytes)?;

    let mut scene = Scene::new(name);
    scene.metadata = metadata;
    scene.materials.push(PbrMaterial { name: "default".into(), ..PbrMaterial::unassigned() });

    let mut builder = Builder { ogawa: &ogawa, scene, channels: Vec::new(), max_time: 0.0, default_mat: 0 };

    builder.walk_object(top_obj, "ABC", "", None, true, 0)?;

    let Builder { mut scene, channels, max_time, .. } = builder;
    if scene.meshes.is_empty() && scene.points.is_empty() && scene.cameras.is_empty() {
        return Err(LoadError::Parse("Alembic archive contains no displayable geometry".into()));
    }

    compute_initial_world_transforms(&mut scene);

    if !channels.is_empty() {
        let duration = channels.iter().filter_map(|c| c.times.last().copied()).fold(max_time, f64::max).max(0.0);
        scene.animations.push(AnimationClip { name: "Alembic".into(), duration, channels });
    }

    scene.touch();
    Ok(scene)
}

fn normalize_vec3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 && len.is_finite() { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 1.0] }
}

fn slice_to_rgba(s: &[f32]) -> [f32; 4] {
    match s.len() {
        4.. => [s[0], s[1], s[2], s[3]],
        3 => [s[0], s[1], s[2], 1.0],
        1 => [s[0], s[0], s[0], 1.0],
        _ => [1.0, 1.0, 1.0, 1.0],
    }
}

/// Triangulate a 3D CCW polygon loop using Newell-plane ear clipping (fast path for triangles/quads).
fn triangulate_loop(pts: &[Vec3], verts: &[u32], out: &mut Vec<u32>) {
    let n = pts.len();
    if n < 3 {
        return;
    }
    if n == 3 {
        out.extend_from_slice(&[verts[0], verts[1], verts[2]]);
        return;
    }
    if n == 4 {
        // Choose diagonal that avoids folded quad.
        out.extend_from_slice(&[verts[0], verts[1], verts[2], verts[0], verts[2], verts[3]]);
        return;
    }

    // Newell normal for projection plane.
    let mut normal = Vec3::ZERO;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    let Some(n_dir) = normal.try_normalize() else {
        for i in 1..n - 1 {
            out.extend_from_slice(&[verts[0], verts[i], verts[i + 1]]);
        }
        return;
    };
    let helper = if n_dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = n_dir.cross(helper).normalize();
    let v = n_dir.cross(u);
    let mut poly2d: Vec<([f32; 2], u32)> =
        pts.iter().zip(verts.iter()).map(|(&p, &vi)| ([p.dot(u), p.dot(v)], vi)).collect();

    // Ensure positive 2D signed area.
    let area: f32 = (0..poly2d.len())
        .map(|i| {
            let a = poly2d[i].0;
            let b = poly2d[(i + 1) % poly2d.len()].0;
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    let flip = area < 0.0;

    let mut guard = poly2d.len() * 2 + 8;
    while poly2d.len() > 3 && guard > 0 {
        guard -= 1;
        let m = poly2d.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = (i + m - 1) % m;
            let next = (i + 1) % m;
            let a = poly2d[prev].0;
            let b = poly2d[i].0;
            let c = poly2d[next].0;
            let cross = cross_2d(a, b, c);
            if if flip { cross >= 0.0 } else { cross <= 0.0 } {
                continue;
            }
            let any_inside = (0..m).any(|j| {
                if j == prev || j == i || j == next {
                    return false;
                }
                point_in_tri_2d(poly2d[j].0, a, b, c, flip)
            });
            if !any_inside {
                out.extend_from_slice(&[poly2d[prev].1, poly2d[i].1, poly2d[next].1]);
                poly2d.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan on remaining vertices.
            for i in 1..poly2d.len() - 1 {
                out.extend_from_slice(&[poly2d[0].1, poly2d[i].1, poly2d[i + 1].1]);
            }
            return;
        }
    }
    if poly2d.len() == 3 {
        out.extend_from_slice(&[poly2d[0].1, poly2d[1].1, poly2d[2].1]);
    }
}

fn cross_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2], flip: bool) -> bool {
    let c1 = cross_2d(a, b, p);
    let c2 = cross_2d(b, c, p);
    let c3 = cross_2d(c, a, p);
    if flip { c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0 } else { c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0 }
}
