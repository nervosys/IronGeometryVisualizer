//! Native DICOM (`.dcm`) 2D & multi-frame 3D medical image reader (PS3.5 / PS3.10).
//!
//! Supports standard Part-10 (`DICM` preamble) and raw uncompressed datasets in Explicit VR Little Endian,
//! Implicit VR Little Endian, and Explicit VR Big Endian transfer syntaxes, 8-bit and 16-bit signed/unsigned
//! `MONOCHROME1`, `MONOCHROME2`, and `RGB` pixel data, `RescaleSlope`/`RescaleIntercept`, `PixelSpacing`,
//! `SliceThickness`/`SpacingBetweenSlices`, and multi-frame 3D stacks (`NumberOfFrames > 1` -> `ImageVolume`).

use crate::vol_common::{MAX_RAW_BYTES, MAX_VOXELS, build_volume_scene};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::path::Path;

const MAX_ELEMENTS: usize = 200_000;
const UNDEF_LEN: u32 = 0xFFFF_FFFF;

pub(crate) fn is_dicom_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dcm") || e.eq_ignore_ascii_case("dicom"))
}

pub(crate) fn is_dicom_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("dcm") || h.eq_ignore_ascii_case("dicom")
}

pub(crate) fn looks_like_dicom(bytes: &[u8]) -> bool {
    bytes.len() >= 132 && &bytes[128..132] == b"DICM"
}

fn read_u16(b: &[u8], off: usize, be: bool) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(if be { u16::from_be_bytes([s[0], s[1]]) } else { u16::from_le_bytes([s[0], s[1]]) })
}

fn read_u32(b: &[u8], off: usize, be: bool) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(if be { u32::from_be_bytes([s[0], s[1], s[2], s[3]]) } else { u32::from_le_bytes([s[0], s[1], s[2], s[3]]) })
}

fn is_long_vr(vr: [u8; 2]) -> bool {
    matches!(&vr, b"OB" | b"OD" | b"OF" | b"OL" | b"OV" | b"OW" | b"SQ" | b"SV" | b"UC" | b"UN" | b"UR" | b"UT" | b"UV")
}

fn trim_dicom_str(b: &[u8]) -> String {
    let s = String::from_utf8_lossy(b);
    s.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace()).to_string()
}

/// Skip an undefined-length sequence (`SQ`) or undefined-length item, stopping after its matching delimitation tag.
fn skip_undefined_sequence(
    bytes: &[u8],
    pos: &mut usize,
    explicit_vr: bool,
    be: bool,
    depth: usize,
) -> Result<(), String> {
    if depth > 64 {
        return Err("DICOM sequence nesting exceeds limit".into());
    }
    let mut steps = 0usize;
    while *pos + 8 <= bytes.len() && steps < MAX_ELEMENTS {
        steps += 1;
        let g = read_u16(bytes, *pos, be).ok_or("truncated DICOM sequence")?;
        let e = read_u16(bytes, *pos + 2, be).ok_or("truncated DICOM sequence")?;
        *pos += 4;
        if g == 0xFFFE {
            let len = read_u32(bytes, *pos, be).ok_or("truncated DICOM delimiter")?;
            *pos += 4;
            if e == 0xE0DD {
                return Ok(());
            }
            if e == 0xE000 && len != UNDEF_LEN {
                let end = pos.checked_add(len as usize).ok_or("DICOM item length overflow")?;
                if end > bytes.len() {
                    return Err("truncated DICOM sequence item".into());
                }
                *pos = end;
            }
            continue;
        }
        let len = if explicit_vr {
            let vr = [*bytes.get(*pos).ok_or("truncated VR")?, *bytes.get(*pos + 1).ok_or("truncated VR")?];
            if is_long_vr(vr) {
                let l = read_u32(bytes, *pos + 4, be).ok_or("truncated long VR length")?;
                *pos += 8;
                l
            } else {
                let l = u32::from(read_u16(bytes, *pos + 2, be).ok_or("truncated short VR length")?);
                *pos += 4;
                l
            }
        } else {
            let l = read_u32(bytes, *pos, be).ok_or("truncated implicit VR length")?;
            *pos += 4;
            l
        };
        if len == UNDEF_LEN {
            skip_undefined_sequence(bytes, pos, explicit_vr, be, depth + 1)?;
        } else {
            let end = pos.checked_add(len as usize).ok_or("DICOM element length overflow")?;
            if end > bytes.len() {
                return Err("truncated DICOM sequence element".into());
            }
            *pos = end;
        }
    }
    Err("unterminated DICOM undefined-length sequence".into())
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let mut pos = if looks_like_dicom(bytes) {
        132usize
    } else if bytes.len() >= 8 {
        let g = read_u16(bytes, 0, false).unwrap_or(0);
        if g == 0x0002 || g == 0x0008 {
            0usize
        } else {
            return Err(LoadError::Parse(format!("{}: missing DICM preamble", path.display())));
        }
    } else {
        return Err(LoadError::Parse(format!("{}: file too small for DICOM", path.display())));
    };

    let mut data_explicit_vr = true;
    let mut data_big_endian = false;
    let mut transfer_syntax = String::from("1.2.840.10008.1.2.1");

    let mut rows: u32 = 0;
    let mut cols: u32 = 0;
    let mut frames: u32 = 1;
    let mut samples_per_pixel: u32 = 1;
    let mut planar_config: u16 = 0;
    let mut bits_allocated: u16 = 16;
    let mut bits_stored: u16 = 16;
    let mut pixel_rep: u16 = 0;
    let mut photometric = String::from("MONOCHROME2");
    let mut spacing = [1.0f64; 3];
    let mut origin = [0.0f64; 3];
    let mut rescale_intercept = 0.0f64;
    let mut rescale_slope = 1.0f64;
    let mut modality: Option<String> = None;
    let mut pixel_data: Option<&[u8]> = None;

    let mut elems = 0usize;
    while pos + 8 <= bytes.len() && elems < MAX_ELEMENTS {
        elems += 1;
        // Peek group as LE first (Group 0x0002 is always Explicit VR Little Endian per PS3.10).
        let peek_g_le = read_u16(bytes, pos, false).unwrap_or(0);
        let in_meta = peek_g_le == 0x0002;
        let explicit_vr = if in_meta { true } else { data_explicit_vr };
        let be = if in_meta { false } else { data_big_endian };

        let g = read_u16(bytes, pos, be).ok_or_else(|| LoadError::Parse("truncated DICOM tag".into()))?;
        let e = read_u16(bytes, pos + 2, be).ok_or_else(|| LoadError::Parse("truncated DICOM tag".into()))?;
        pos += 4;

        if g == 0xFFFE {
            let len = read_u32(bytes, pos, be).ok_or_else(|| LoadError::Parse("truncated DICOM delimiter".into()))?;
            pos += 4;
            if len != UNDEF_LEN {
                pos = pos.saturating_add(len as usize).min(bytes.len());
            }
            continue;
        }

        let (vr, len) = if explicit_vr {
            if pos + 4 > bytes.len() {
                return Err(LoadError::Parse(format!("{}: truncated DICOM VR header", path.display())));
            }
            let vr = [bytes[pos], bytes[pos + 1]];
            if is_long_vr(vr) {
                let l = read_u32(bytes, pos + 4, be)
                    .ok_or_else(|| LoadError::Parse(format!("{}: truncated DICOM long VR length", path.display())))?;
                pos += 8;
                (Some(vr), l)
            } else {
                let l =
                    u32::from(read_u16(bytes, pos + 2, be).ok_or_else(|| {
                        LoadError::Parse(format!("{}: truncated DICOM short VR length", path.display()))
                    })?);
                pos += 4;
                (Some(vr), l)
            }
        } else {
            let l = read_u32(bytes, pos, be)
                .ok_or_else(|| LoadError::Parse(format!("{}: truncated DICOM implicit length", path.display())))?;
            pos += 4;
            (None, l)
        };

        if len == UNDEF_LEN {
            if (g, e) == (0x7FE0, 0x0010) {
                return Err(LoadError::UnsupportedFormat(format!(
                    "{}: encapsulated/compressed DICOM PixelData (transfer syntax '{transfer_syntax}') is not supported",
                    path.display()
                )));
            }
            skip_undefined_sequence(bytes, &mut pos, explicit_vr, be, 0)
                .map_err(|err| LoadError::Parse(format!("{}: {err}", path.display())))?;
            continue;
        }

        let end = pos
            .checked_add(len as usize)
            .ok_or_else(|| LoadError::Parse(format!("{}: DICOM element length overflow", path.display())))?;
        if end > bytes.len() {
            return Err(LoadError::Parse(format!(
                "{}: truncated DICOM element ({g:04x},{e:04x}) of length {len}",
                path.display()
            )));
        }
        let val = &bytes[pos..end];
        pos = end;

        match (g, e) {
            (0x0002, 0x0010) => {
                transfer_syntax = trim_dicom_str(val);
                match transfer_syntax.as_str() {
                    "1.2.840.10008.1.2" => {
                        data_explicit_vr = false;
                        data_big_endian = false;
                    }
                    "1.2.840.10008.1.2.1" => {
                        data_explicit_vr = true;
                        data_big_endian = false;
                    }
                    "1.2.840.10008.1.2.2" => {
                        data_explicit_vr = true;
                        data_big_endian = true;
                    }
                    other => {
                        return Err(LoadError::UnsupportedFormat(format!(
                            "{}: unsupported DICOM transfer syntax '{other}'",
                            path.display()
                        )));
                    }
                }
            }
            (0x0008, 0x0060) => {
                let m = trim_dicom_str(val);
                if !m.is_empty() {
                    modality = Some(m);
                }
            }
            (0x0018, 0x0050) | (0x0018, 0x0088) => {
                if let Ok(z) = trim_dicom_str(val).parse::<f64>()
                    && z.is_finite()
                    && z > 0.0
                {
                    spacing[2] = z;
                }
            }
            (0x0020, 0x0032) => {
                let s = trim_dicom_str(val);
                let vals: Vec<f64> = s.split('\\').filter_map(|t| t.trim().parse::<f64>().ok()).collect();
                if vals.len() == 3 && vals.iter().all(|v| v.is_finite()) {
                    origin = [vals[0], vals[1], vals[2]];
                }
            }
            (0x0028, 0x0002) => {
                if let Some(v) = read_u16(val, 0, be) {
                    samples_per_pixel = u32::from(v);
                }
            }
            (0x0028, 0x0004) => {
                photometric = trim_dicom_str(val).to_ascii_uppercase();
            }
            (0x0028, 0x0006) => {
                if let Some(v) = read_u16(val, 0, be) {
                    planar_config = v;
                }
            }
            (0x0028, 0x0008) => {
                if let Ok(n) = trim_dicom_str(val).parse::<u32>()
                    && n >= 1
                {
                    frames = n;
                }
            }
            (0x0028, 0x0010) => {
                if let Some(v) = read_u16(val, 0, be) {
                    rows = u32::from(v);
                }
            }
            (0x0028, 0x0011) => {
                if let Some(v) = read_u16(val, 0, be) {
                    cols = u32::from(v);
                }
            }
            (0x0028, 0x0030) => {
                // DICOM PixelSpacing is [row_spacing (Y), col_spacing (X)].
                let s = trim_dicom_str(val);
                let vals: Vec<f64> = s.split('\\').filter_map(|t| t.trim().parse::<f64>().ok()).collect();
                if vals.len() >= 2 && vals[0] > 0.0 && vals[1] > 0.0 && vals[0].is_finite() && vals[1].is_finite() {
                    spacing[1] = vals[0];
                    spacing[0] = vals[1];
                }
            }
            (0x0028, 0x0100) => {
                if let Some(v) = read_u16(val, 0, be) {
                    bits_allocated = v;
                }
            }
            (0x0028, 0x0101) => {
                if let Some(v) = read_u16(val, 0, be) {
                    bits_stored = v;
                }
            }
            (0x0028, 0x0103) => {
                if let Some(v) = read_u16(val, 0, be) {
                    pixel_rep = v;
                }
            }
            (0x0028, 0x1052) => {
                if let Ok(v) = trim_dicom_str(val).parse::<f64>()
                    && v.is_finite()
                {
                    rescale_intercept = v;
                }
            }
            (0x0028, 0x1053) => {
                if let Ok(v) = trim_dicom_str(val).parse::<f64>()
                    && v.is_finite()
                    && v != 0.0
                {
                    rescale_slope = v;
                }
            }
            (0x7FE0, 0x0010) => {
                let _ = vr;
                pixel_data = Some(val);
                break;
            }
            _ => {}
        }
    }

    let raw = pixel_data
        .ok_or_else(|| LoadError::Parse(format!("{}: DICOM missing PixelData (7FE0,0010)", path.display())))?;
    if rows < 2 || cols < 2 || frames == 0 {
        return Err(LoadError::Parse(format!(
            "{}: invalid DICOM image dimensions {cols}x{rows}x{frames}",
            path.display()
        )));
    }
    if !(1..=4).contains(&samples_per_pixel) {
        return Err(LoadError::Parse(format!(
            "{}: unsupported DICOM SamplesPerPixel={samples_per_pixel}",
            path.display()
        )));
    }
    if bits_allocated != 8 && bits_allocated != 16 {
        return Err(LoadError::UnsupportedFormat(format!(
            "{}: unsupported DICOM BitsAllocated={bits_allocated} (only 8 and 16 supported)",
            path.display()
        )));
    }

    let nx = cols as usize;
    let ny = rows as usize;
    let nz = frames as usize;
    let spp = samples_per_pixel as usize;
    let voxels = nx
        .checked_mul(ny)
        .and_then(|n| n.checked_mul(nz))
        .ok_or_else(|| LoadError::Parse("DICOM voxel count overflows".into()))?;
    if voxels > MAX_VOXELS {
        return Err(LoadError::Parse(format!("DICOM voxel count {voxels} exceeds limit {MAX_VOXELS}")));
    }
    let total_samples =
        voxels.checked_mul(spp).ok_or_else(|| LoadError::Parse("DICOM sample count overflows".into()))?;
    let bytes_per_sample = (bits_allocated / 8) as usize;
    let need_bytes = total_samples
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| LoadError::Parse("DICOM byte count overflows".into()))?;
    if need_bytes > MAX_RAW_BYTES {
        return Err(LoadError::Parse(format!("DICOM PixelData ({need_bytes} bytes) exceeds limit")));
    }
    if raw.len() < need_bytes {
        return Err(LoadError::Parse(format!(
            "{}: truncated DICOM PixelData: need {need_bytes} bytes, got {}",
            path.display(),
            raw.len()
        )));
    }

    let stored = bits_stored.clamp(1, bits_allocated);
    let mask16: u16 = if stored == 16 { 0xFFFF } else { (1u16 << stored) - 1 };
    let sign_bit16: u16 = 1u16 << (stored - 1);
    let decode_sample = |idx: usize| -> f32 {
        if bits_allocated == 8 {
            let b = raw[idx];
            if pixel_rep == 1 { f32::from(b as i8) } else { f32::from(b) }
        } else {
            let off = idx * 2;
            let u = read_u16(raw, off, data_big_endian).unwrap_or(0) & mask16;
            if pixel_rep == 1 {
                let s = if u & sign_bit16 != 0 { (u | !mask16) as i16 } else { u as i16 };
                f32::from(s)
            } else {
                f32::from(u)
            }
        }
    };

    // DICOM stores row 0 at the top; flip row order into bottom-up Y so `build_volume_scene` displays it upright.
    let mut values = Vec::new();
    values.try_reserve_exact(total_samples).map_err(|_| LoadError::Parse("DICOM buffer allocation failed".into()))?;
    let frame_pixels = nx * ny;
    let is_monochrome = spp == 1;
    for k in 0..nz {
        let frame_base = k * frame_pixels * spp;
        for j in 0..ny {
            let src_row = ny - 1 - j;
            for i in 0..nx {
                for c in 0..spp {
                    let s_idx = if planar_config == 1 && spp > 1 {
                        frame_base + c * frame_pixels + src_row * nx + i
                    } else {
                        frame_base + (src_row * nx + i) * spp + c
                    };
                    let mut v = decode_sample(s_idx);
                    if is_monochrome {
                        v = (f64::from(v) * rescale_slope + rescale_intercept) as f32;
                    }
                    values.push(v);
                }
            }
        }
    }

    if is_monochrome && photometric == "MONOCHROME1" {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &values {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo.is_finite() && hi.is_finite() {
            for v in &mut values {
                *v = hi + lo - *v;
            }
        }
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("dicom");
    let provenance = match forced {
        Some(h) => format!("loaded {} as DICOM (forced by --force-reader={h})", path.display()),
        None => {
            format!("loaded {} as DICOM ({cols}x{rows}x{frames}, {bits_allocated}-bit, {photometric})", path.display())
        }
    };
    let scalar = ScalarArray {
        name: "DICOMImage".into(),
        location: ScalarLocation::Point,
        components: samples_per_pixel,
        values,
        units: None,
    };
    let mut scene = build_volume_scene(stem, "DICOM", [cols, rows, frames], origin, spacing, vec![scalar], provenance)?;
    if let Some(m) = modality {
        scene.metadata.insert("modality".into(), m);
    }
    Ok(scene)
}
