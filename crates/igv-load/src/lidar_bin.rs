//! Native binary lidar & survey trajectory point-cloud readers:
//! - `.bpf` — NGA Binary Point File (v1/v2/v3, point- or dimension-interleaved, raw or zlib)
//! - `.bin` — TerraScan binary (`.bin`, `20010712` and `20020715` point records with optional time & RGB)
//! - `.csd` — Optech Corrected Sensor Data (`.csd`, 2048-byte header + 69-byte pulse records)
//! - `.qi` — NASA Airborne Topographic Mapper QFIT (`.qi`, 10/12/14-word big/little-endian records)
//! - `.sbet` — Applanix Smoothed Best Estimate of Trajectory (`.sbet`, 17-double 136-byte records)

use crate::pointcloud::build_point_cloud_scene;
use crate::vol_common::{MAX_RAW_BYTES, decompress_zlib_bounded};
use glam::{DMat4, DVec3};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::path::Path;

const MAX_POINTS: usize = 50_000_000;

pub(crate) fn is_bpf_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("bpf"))
}
pub(crate) fn is_terrascan_bin_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("bin"))
}
pub(crate) fn is_csd_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("csd"))
}
pub(crate) fn is_qi_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("qi"))
}
pub(crate) fn is_sbet_path(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("sbet"))
}

pub(crate) fn is_bpf_hint(h: &str) -> bool {
    let h = h.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("bpf") || h.eq_ignore_ascii_case("binarypointfile")
}
pub(crate) fn is_terrascan_bin_hint(h: &str) -> bool {
    let h = h.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("bin") || h.eq_ignore_ascii_case("terrascanbin")
}
pub(crate) fn is_csd_hint(h: &str) -> bool {
    let h = h.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("csd") || h.eq_ignore_ascii_case("optechcsd")
}
pub(crate) fn is_qi_hint(h: &str) -> bool {
    let h = h.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("qi") || h.eq_ignore_ascii_case("qfit")
}
pub(crate) fn is_sbet_hint(h: &str) -> bool {
    h.trim().trim_start_matches('.').eq_ignore_ascii_case("sbet")
}

pub(crate) fn looks_like_bpf(bytes: &[u8]) -> bool {
    bytes.len() >= 176 && &bytes[0..4] == b"BPF!"
}
pub(crate) fn looks_like_csd(bytes: &[u8]) -> bool {
    bytes.len() >= 2048 && &bytes[0..4] == b"CSD\0"
}
pub(crate) fn looks_like_terrascan_bin(bytes: &[u8]) -> bool {
    bytes.len() >= 48 && &bytes[12..16] == b"CXYZ"
}

fn u16_le(b: &[u8], o: usize) -> Option<u16> {
    let s = b.get(o..o + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}
fn i32_le(b: &[u8], o: usize) -> Option<i32> {
    let s = b.get(o..o + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn u32_le(b: &[u8], o: usize) -> Option<u32> {
    let s = b.get(o..o + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn i32_be(b: &[u8], o: usize) -> Option<i32> {
    let s = b.get(o..o + 4)?;
    Some(i32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}
fn f32_le(b: &[u8], o: usize) -> Option<f32> {
    let s = b.get(o..o + 4)?;
    Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn f64_le(b: &[u8], o: usize) -> Option<f64> {
    let s = b.get(o..o + 8)?;
    Some(f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Load an NGA Binary Point File (`.bpf`, versions 1–3, interleaved or non-interleaved, raw or zlib).
pub(crate) fn load_bpf(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if !looks_like_bpf(bytes) {
        return Err(LoadError::Parse(format!("{}: missing 'BPF!' header", path.display())));
    }
    let ver = std::str::from_utf8(&bytes[4..8]).unwrap_or("0000").trim();
    let hdr_len = i32_le(bytes, 8).unwrap_or(0);
    let num_dim = bytes[12] as usize;
    let interleave = bytes[13];
    let comp = bytes[14];
    let num_pts = i32_le(bytes, 16).unwrap_or(0);

    if hdr_len < 176 || (hdr_len as usize) > bytes.len() {
        return Err(LoadError::Parse(format!("{}: invalid BPF header length {hdr_len}", path.display())));
    }
    if !(3..=128).contains(&num_dim) {
        return Err(LoadError::Parse(format!("{}: invalid BPF dimension count {num_dim}", path.display())));
    }
    if num_pts <= 0 || (num_pts as usize) > MAX_POINTS {
        return Err(LoadError::Parse(format!("{}: BPF point count {num_pts} out of range", path.display())));
    }
    let hdr_len = hdr_len as usize;
    let num_pts = num_pts as usize;

    // 4x4 transform matrix at bytes 32..160 (16 little-endian f64s, row-major in BPF spec).
    let mut xform_raw = [0.0f64; 16];
    for (i, slot) in xform_raw.iter_mut().enumerate() {
        let v = f64_le(bytes, 32 + i * 8).unwrap_or(0.0);
        *slot = if v.is_finite() { v } else { 0.0 };
    }
    let xform = DMat4::from_cols_array(&xform_raw).transpose();
    let has_xform = xform.col(3).w.abs() > 1e-12 && xform != DMat4::IDENTITY && xform != DMat4::ZERO;

    // BPF v3 dimension table starts at byte 176: offsets[N] (f64), mins[N] (f64), maxes[N] (f64), labels[N] (32B).
    let mut dim_offsets = vec![0.0f64; num_dim];
    let mut dim_labels: Vec<String> = Vec::with_capacity(num_dim);
    let table_need = 176 + num_dim * (24 + 32);
    if hdr_len >= table_need {
        for (i, slot) in dim_offsets.iter_mut().enumerate() {
            let v = f64_le(bytes, 176 + i * 8).unwrap_or(0.0);
            *slot = if v.is_finite() { v } else { 0.0 };
        }
        let lbl_base = 176 + num_dim * 24;
        for i in 0..num_dim {
            let raw = &bytes[lbl_base + i * 32..lbl_base + (i + 1) * 32];
            let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            dim_labels.push(String::from_utf8_lossy(&raw[..nul]).trim().to_string());
        }
    } else {
        for i in 0..num_dim {
            dim_labels.push(match i {
                0 => "X".into(),
                1 => "Y".into(),
                2 => "Z".into(),
                _ => format!("Dim{i}"),
            });
        }
    }

    let find_dim = |names: &[&str]| -> Option<usize> {
        dim_labels.iter().position(|l| names.iter().any(|n| l.eq_ignore_ascii_case(n)))
    };
    let ix = find_dim(&["X"]).unwrap_or(0);
    let iy = find_dim(&["Y"]).unwrap_or(1);
    let iz = find_dim(&["Z"]).unwrap_or(2);
    let i_inten = find_dim(&["Intensity", "Return Intensity"]);
    let i_r = find_dim(&["Red", "R"]);
    let i_g = find_dim(&["Green", "G"]);
    let i_b = find_dim(&["Blue", "B"]);

    let total_floats =
        num_pts.checked_mul(num_dim).ok_or_else(|| LoadError::Parse("BPF float count overflow".into()))?;
    let need_bytes = total_floats.checked_mul(4).ok_or_else(|| LoadError::Parse("BPF byte count overflow".into()))?;
    if need_bytes > MAX_RAW_BYTES {
        return Err(LoadError::Parse(format!("{}: BPF payload ({need_bytes} B) exceeds limit", path.display())));
    }

    let payload_owned: Vec<u8>;
    let payload: &[u8] = if comp == 0 {
        let end = hdr_len.checked_add(need_bytes).ok_or_else(|| LoadError::Parse("BPF offset overflow".into()))?;
        bytes
            .get(hdr_len..end)
            .ok_or_else(|| LoadError::Parse(format!("{}: truncated BPF point data", path.display())))?
    } else if comp == 1 {
        // Zlib-compressed BPF: sequence of [u32 comp_size, u32 raw_size, zlib_bytes...] blocks.
        let mut dec = Vec::new();
        let mut off = hdr_len;
        while dec.len() < need_bytes && off + 8 <= bytes.len() {
            let csz = u32_le(bytes, off).unwrap_or(0) as usize;
            let rsz = u32_le(bytes, off + 4).unwrap_or(0) as usize;
            off += 8;
            let chunk = bytes
                .get(off..off.checked_add(csz).ok_or_else(|| LoadError::Parse("BPF zlib overflow".into()))?)
                .ok_or_else(|| LoadError::Parse("truncated BPF zlib block".into()))?;
            let block = decompress_zlib_bounded(chunk, rsz.clamp(4096, MAX_RAW_BYTES))
                .map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;
            if dec.len().saturating_add(block.len()) > MAX_RAW_BYTES {
                return Err(LoadError::Parse("BPF decompressed payload exceeds limit".into()));
            }
            dec.extend_from_slice(&block);
            off += csz;
        }
        if dec.len() < need_bytes {
            return Err(LoadError::Parse(format!("{}: truncated decompressed BPF data", path.display())));
        }
        payload_owned = dec;
        &payload_owned[..need_bytes]
    } else {
        return Err(LoadError::UnsupportedFormat(format!(
            "{}: unsupported BPF compression mode {comp}",
            path.display()
        )));
    };

    let sample = |pt: usize, dim: usize| -> f32 {
        let idx = if interleave == 0 { dim * num_pts + pt } else { pt * num_dim + dim };
        f32_le(payload, idx * 4).unwrap_or(0.0)
    };

    let mut world_pts = Vec::with_capacity(num_pts);
    let mut intensities = if i_inten.is_some() { Vec::with_capacity(num_pts) } else { Vec::new() };
    let mut rgb_raw: Vec<[f32; 3]> =
        if i_r.is_some() && i_g.is_some() && i_b.is_some() { Vec::with_capacity(num_pts) } else { Vec::new() };

    for p in 0..num_pts {
        let mut v = DVec3::new(
            f64::from(sample(p, ix)) + dim_offsets[ix],
            f64::from(sample(p, iy)) + dim_offsets[iy],
            f64::from(sample(p, iz)) + dim_offsets[iz],
        );
        if has_xform {
            v = xform.transform_point3(v);
        }
        world_pts.push(v.to_array());
        if let Some(ii) = i_inten {
            intensities.push((f64::from(sample(p, ii)) + dim_offsets[ii]) as f32);
        }
        if let (Some(ir), Some(ig), Some(ib)) = (i_r, i_g, i_b) {
            rgb_raw.push([
                (f64::from(sample(p, ir)) + dim_offsets[ir]) as f32,
                (f64::from(sample(p, ig)) + dim_offsets[ig]) as f32,
                (f64::from(sample(p, ib)) + dim_offsets[ib]) as f32,
            ]);
        }
    }

    let colors_srgb = if !rgb_raw.is_empty() {
        let peak = rgb_raw.iter().flat_map(|c| c.iter().copied()).fold(0.0f32, f32::max);
        if peak > 0.0 {
            let denom = if peak > 255.0 {
                65535.0
            } else if peak > 1.0 {
                255.0
            } else {
                1.0
            };
            Some(rgb_raw.into_iter().map(|[r, g, b]| [r / denom, g / denom, b / denom]).collect())
        } else {
            None
        }
    } else {
        None
    };

    let mut scalars = Vec::new();
    if !intensities.is_empty() {
        scalars.push(ScalarArray {
            name: "Intensity".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: intensities,
            units: None,
        });
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("bpf");
    let provenance = match forced {
        Some(h) => format!("loaded {} as BPF v{ver} (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as BPF v{ver} ({num_pts} points, {num_dim} dims)", path.display()),
    };
    build_point_cloud_scene(stem, "Binary Point File (BPF)", &world_pts, colors_srgb, scalars, Some("+z"), provenance)
}

/// Load a TerraScan binary point cloud (`.bin`, `20010712` and `20020715`).
pub(crate) fn load_terrascan_bin(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if bytes.len() < 48 || &bytes[12..16] != b"CXYZ" {
        return Err(LoadError::Parse(format!("{}: missing TerraScan 'CXYZ' header", path.display())));
    }
    let hdr_size = i32_le(bytes, 0).unwrap_or(0) as usize;
    let version = i32_le(bytes, 4).unwrap_or(0);
    let pt_cnt = i32_le(bytes, 16).unwrap_or(0);
    let units = i32_le(bytes, 20).unwrap_or(1);
    let ox = f64_le(bytes, 24).unwrap_or(0.0);
    let oy = f64_le(bytes, 32).unwrap_or(0.0);
    let oz = f64_le(bytes, 40).unwrap_or(0.0);
    let has_time = hdr_size >= 52 && i32_le(bytes, 48).unwrap_or(0) != 0;
    let has_color = hdr_size >= 56 && i32_le(bytes, 52).unwrap_or(0) != 0;

    if hdr_size < 48 || hdr_size > bytes.len() {
        return Err(LoadError::Parse(format!("{}: invalid TerraScan header size {hdr_size}", path.display())));
    }
    if pt_cnt <= 0 || (pt_cnt as usize) > MAX_POINTS || units <= 0 {
        return Err(LoadError::Parse(format!(
            "{}: invalid TerraScan point count {pt_cnt} or units {units}",
            path.display()
        )));
    }
    let pt_cnt = pt_cnt as usize;
    let base_rec = if version == 20010712 { 16usize } else { 20usize };
    let rec_len = base_rec + if has_time { 4 } else { 0 } + if has_color { 4 } else { 0 };
    let data_end = hdr_size
        .checked_add(pt_cnt.checked_mul(rec_len).ok_or_else(|| LoadError::Parse("TerraScan size overflow".into()))?)
        .ok_or_else(|| LoadError::Parse("TerraScan offset overflow".into()))?;
    if data_end > bytes.len() {
        return Err(LoadError::Parse(format!("{}: truncated TerraScan point records", path.display())));
    }

    let inv_u = 1.0 / f64::from(units);
    let mut world_pts = Vec::with_capacity(pt_cnt);
    let mut intensities = Vec::with_capacity(pt_cnt);
    let mut classes = Vec::with_capacity(pt_cnt);
    let mut rgb = if has_color { Vec::with_capacity(pt_cnt) } else { Vec::new() };

    for rec in bytes[hdr_size..data_end].chunks_exact(rec_len) {
        let (xi, yi, zi, code, inten) = if version == 20010712 {
            (i32_le(rec, 4).unwrap_or(0), i32_le(rec, 8).unwrap_or(0), i32_le(rec, 12).unwrap_or(0), rec[0], 0u16)
        } else {
            (
                i32_le(rec, 0).unwrap_or(0),
                i32_le(rec, 4).unwrap_or(0),
                i32_le(rec, 8).unwrap_or(0),
                rec[12],
                u16_le(rec, 18).unwrap_or(0),
            )
        };
        world_pts.push([(f64::from(xi) - ox) * inv_u, (f64::from(yi) - oy) * inv_u, (f64::from(zi) - oz) * inv_u]);
        classes.push(f32::from(code));
        intensities.push(f32::from(inten));
        if has_color {
            let co = base_rec + if has_time { 4 } else { 0 };
            rgb.push([f32::from(rec[co]) / 255.0, f32::from(rec[co + 1]) / 255.0, f32::from(rec[co + 2]) / 255.0]);
        }
    }

    let scalars = vec![
        ScalarArray {
            name: "Intensity".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: intensities,
            units: None,
        },
        ScalarArray {
            name: "Classification".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: classes,
            units: None,
        },
    ];
    let colors_srgb = if has_color { Some(rgb) } else { None };
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("terrascan");
    let provenance = match forced {
        Some(h) => format!("loaded {} as TerraScan BIN (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as TerraScan BIN v{version} ({pt_cnt} points)", path.display()),
    };
    build_point_cloud_scene(stem, "TerraScan BIN", &world_pts, colors_srgb, scalars, Some("+z"), provenance)
}

/// Load an Optech Corrected Sensor Data (`.csd`) airborne lidar file.
pub(crate) fn load_csd(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if !looks_like_csd(bytes) {
        return Err(LoadError::Parse(format!("{}: missing Optech 'CSD' header", path.display())));
    }
    let hdr_size = u16_le(bytes, 104).unwrap_or(2048) as usize;
    let num_records = u32_le(bytes, 124).unwrap_or(0) as usize;
    if hdr_size < 160 || hdr_size > bytes.len() {
        return Err(LoadError::Parse(format!("{}: invalid CSD header size {hdr_size}", path.display())));
    }
    if num_records == 0 || num_records > MAX_POINTS / 4 {
        return Err(LoadError::Parse(format!("{}: invalid CSD record count {num_records}", path.display())));
    }
    const PULSE_LEN: usize = 69;
    let end = hdr_size
        .checked_add(num_records.checked_mul(PULSE_LEN).ok_or_else(|| LoadError::Parse("CSD size overflow".into()))?)
        .ok_or_else(|| LoadError::Parse("CSD offset overflow".into()))?;
    if end > bytes.len() {
        return Err(LoadError::Parse(format!("{}: truncated CSD pulse records", path.display())));
    }

    // Project airborne laser returns into local metric ENU coordinates relative to the first pulse's geodetic position.
    const EARTH_R: f64 = 6_378_137.0;
    let lat0 = f64_le(bytes, hdr_size + 49).unwrap_or(0.0);
    let lon0 = f64_le(bytes, hdr_size + 57).unwrap_or(0.0);
    let cos_lat0 = lat0.cos();

    let mut world_pts = Vec::with_capacity(num_records * 2);
    let mut intensities = Vec::with_capacity(num_records * 2);

    for rec in bytes[hdr_size..end].as_chunks::<PULSE_LEN>().0 {
        let ret_count = (rec[8] as usize).clamp(1, 4);
        let ranges = [
            f32_le(rec, 9).unwrap_or(0.0),
            f32_le(rec, 13).unwrap_or(0.0),
            f32_le(rec, 17).unwrap_or(0.0),
            f32_le(rec, 21).unwrap_or(0.0),
        ];
        let intens = [
            u16_le(rec, 25).unwrap_or(0),
            u16_le(rec, 27).unwrap_or(0),
            u16_le(rec, 29).unwrap_or(0),
            u16_le(rec, 31).unwrap_or(0),
        ];
        let scan_angle = f64::from(f32_le(rec, 33).unwrap_or(0.0));
        let roll = f64::from(f32_le(rec, 37).unwrap_or(0.0));
        let pitch = f64::from(f32_le(rec, 41).unwrap_or(0.0));
        let heading = f64::from(f32_le(rec, 45).unwrap_or(0.0));
        let lat = f64_le(rec, 49).unwrap_or(lat0);
        let lon = f64_le(rec, 57).unwrap_or(lon0);
        let alt = f64::from(f32_le(rec, 65).unwrap_or(0.0));
        if !lat.is_finite() || !lon.is_finite() || !alt.is_finite() {
            continue;
        }

        let ax = (lon - lon0) * EARTH_R * cos_lat0;
        let ay = (lat - lat0) * EARTH_R;
        // Scan ray in aircraft body frame (x=forward, y=right, z=down), rotated by roll/pitch/heading to ENU.
        let ray_body = DVec3::new(0.0, scan_angle.sin(), scan_angle.cos());
        let rot = DMat4::from_rotation_z(-heading) * DMat4::from_rotation_y(pitch) * DMat4::from_rotation_x(roll);
        let dir_ned = rot.transform_vector3(ray_body);
        // NED -> ENU: east = y, north = x, up = -z.
        let dir_enu = DVec3::new(dir_ned.y, dir_ned.x, -dir_ned.z);

        for r in 0..ret_count {
            let rng = f64::from(ranges[r]);
            if !rng.is_finite() || rng <= 0.0 {
                continue;
            }
            let p = DVec3::new(ax, ay, alt) + dir_enu * rng;
            world_pts.push(p.to_array());
            intensities.push(f32::from(intens[r]));
        }
    }

    let scalars = vec![ScalarArray {
        name: "Intensity".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: intensities,
        units: None,
    }];
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("csd");
    let provenance = match forced {
        Some(h) => format!("loaded {} as Optech CSD (forced by --force-reader={h})", path.display()),
        None => {
            format!("loaded {} as Optech CSD ({} returns from {num_records} pulses)", path.display(), world_pts.len())
        }
    };
    build_point_cloud_scene(stem, "Optech CSD", &world_pts, None, scalars, Some("+y"), provenance)
}

/// Load a NASA Airborne Topographic Mapper QFIT (`.qi`) binary lidar file (10/12/14-word records).
pub(crate) fn load_qi(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if bytes.len() < 48 {
        return Err(LoadError::Parse(format!("{}: file too small for QFIT", path.display())));
    }
    let rec_be = i32_be(bytes, 0).unwrap_or(0);
    let rec_le = i32_le(bytes, 0).unwrap_or(0);
    let (big_endian, rec_size) = if matches!(rec_be, 40 | 48 | 56) {
        (true, rec_be as usize)
    } else if matches!(rec_le, 40 | 48 | 56) {
        (false, rec_le as usize)
    } else {
        return Err(LoadError::Parse(format!(
            "{}: unsupported QFIT record size (be={rec_be}, le={rec_le})",
            path.display()
        )));
    };
    let read_i = |off: usize| -> i32 {
        if big_endian { i32_be(bytes, off).unwrap_or(0) } else { i32_le(bytes, off).unwrap_or(0) }
    };
    let hdr_off = read_i(44);
    let data_start =
        if hdr_off >= rec_size as i32 && (hdr_off as usize) < bytes.len() { hdr_off as usize } else { rec_size };
    let n_recs = (bytes.len() - data_start) / rec_size;
    if n_recs == 0 || n_recs > MAX_POINTS {
        return Err(LoadError::Parse(format!("{}: QFIT record count {n_recs} out of range", path.display())));
    }

    let mut world_pts = Vec::with_capacity(n_recs);
    let mut intensities = Vec::with_capacity(n_recs);
    for i in 0..n_recs {
        let base = data_start + i * rec_size;
        let lat_deg = f64::from(read_i(base + 4)) * 1e-6;
        let lon_deg = f64::from(read_i(base + 8)) * 1e-6;
        let elev_m = f64::from(read_i(base + 12)) * 1e-3;
        let refl_sig = read_i(base + 20) as f32;
        world_pts.push([lon_deg, lat_deg, elev_m]);
        intensities.push(refl_sig);
    }

    let scalars = vec![ScalarArray {
        name: "Intensity".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: intensities,
        units: None,
    }];
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("qfit");
    let provenance = match forced {
        Some(h) => format!("loaded {} as ATM QFIT (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as ATM QFIT ({}-word, {n_recs} points)", path.display(), rec_size / 4),
    };
    build_point_cloud_scene(stem, "ATM QFIT", &world_pts, None, scalars, Some("+y"), provenance)
}

/// Load an Applanix SBET (`.sbet`) Smoothed Best Estimate of Trajectory file (17 `f64`s = 136 bytes per sample).
pub(crate) fn load_sbet(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    const REC_LEN: usize = 17 * 8;
    if bytes.len() < REC_LEN || !bytes.len().is_multiple_of(REC_LEN) {
        return Err(LoadError::Parse(format!(
            "{}: SBET file length ({} bytes) must be a positive multiple of {REC_LEN}",
            path.display(),
            bytes.len()
        )));
    }
    let n_recs = bytes.len() / REC_LEN;
    if n_recs > MAX_POINTS {
        return Err(LoadError::Parse(format!("{}: SBET record count {n_recs} exceeds limit", path.display())));
    }

    let mut world_pts = Vec::with_capacity(n_recs);
    let mut gps_times = Vec::with_capacity(n_recs);
    for rec in bytes.as_chunks::<REC_LEN>().0 {
        let t = f64_le(rec, 0).unwrap_or(0.0);
        let y = f64_le(rec, 8).unwrap_or(0.0);
        let x = f64_le(rec, 16).unwrap_or(0.0);
        let z = f64_le(rec, 24).unwrap_or(0.0);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            continue;
        }
        world_pts.push([x, y, z]);
        gps_times.push(t);
    }

    // Seconds of the week are too large for the steps of an f32: count from the first sample, as for LAS.
    let first = gps_times.iter().copied().filter(|t| t.is_finite()).fold(f64::INFINITY, f64::min);
    let scalars = vec![ScalarArray {
        name: "GpsTime".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: gps_times.iter().map(|&t| if t.is_finite() { (t - first) as f32 } else { f32::NAN }).collect(),
        units: Some("s".into()),
    }];
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("sbet");
    let provenance = match forced {
        Some(h) => format!("loaded {} as SBET (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as SBET ({} trajectory samples)", path.display(), world_pts.len()),
    };
    build_point_cloud_scene(stem, "SBET", &world_pts, None, scalars, Some("+z"), provenance)
}
