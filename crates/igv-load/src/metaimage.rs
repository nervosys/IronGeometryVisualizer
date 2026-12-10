//! MetaImage (`.mhd` / `.mha`) 2D & 3D regular image volume reader.
//!
//! Supports ASCII key-value headers, inline (`ElementDataFile = LOCAL` for `.mha`) and sibling external raw data
//! files (`.mhd`), raw and zlib-compressed (`CompressedData = True`) payloads, little/big endian, multi-channel
//! volumes, and all standard `MET_*` numeric types.

use crate::vol_common::{
    MAX_COMPONENTS, MAX_RAW_BYTES, MAX_VOXELS, ScalarType, build_volume_scene, decode_ascii_floats, decode_raw,
    decompress_zlib_bounded, read_sibling_data,
};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::path::Path;

pub(crate) fn is_metaimage_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mhd") || e.eq_ignore_ascii_case("mha"))
}

pub(crate) fn is_metaimage_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("mhd") || h.eq_ignore_ascii_case("mha") || h.eq_ignore_ascii_case("metaimage")
}

fn parse_met_type(s: &str) -> Option<ScalarType> {
    match s.trim().to_ascii_uppercase().as_str() {
        "MET_CHAR" => Some(ScalarType::I8),
        "MET_UCHAR" => Some(ScalarType::U8),
        "MET_SHORT" => Some(ScalarType::I16),
        "MET_USHORT" => Some(ScalarType::U16),
        "MET_INT" | "MET_LONG" => Some(ScalarType::I32),
        "MET_UINT" | "MET_ULONG" => Some(ScalarType::U32),
        "MET_LONG_LONG" => Some(ScalarType::I64),
        "MET_ULONG_LONG" => Some(ScalarType::U64),
        "MET_FLOAT" => Some(ScalarType::F32),
        "MET_DOUBLE" => Some(ScalarType::F64),
        _ => None,
    }
}

fn parse_bool(s: &str) -> bool {
    matches!(s.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
}

fn parse_f64_list(s: &str) -> Vec<f64> {
    s.split_ascii_whitespace().filter_map(|t| t.parse::<f64>().ok()).collect()
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let mut ndims: usize = 0;
    let mut dim_size: Vec<u32> = Vec::new();
    let mut spacing = [1.0f64; 3];
    let mut origin = [0.0f64; 3];
    let mut channels: usize = 1;
    let mut elem_type: Option<ScalarType> = None;
    let mut big_endian = false;
    let mut binary = true;
    let mut compressed = false;
    let mut data_file: Option<String> = None;
    let mut local_offset: Option<usize> = None;

    let mut pos = 0usize;
    let mut lines_read = 0usize;
    while pos < bytes.len() && lines_read < 256 {
        let end = bytes[pos..].iter().position(|&b| b == b'\n').map_or(bytes.len(), |i| pos + i);
        let line_bytes = &bytes[pos..end];
        pos = if end < bytes.len() { end + 1 } else { bytes.len() };
        lines_read += 1;

        let Ok(line) = std::str::from_utf8(line_bytes) else {
            return Err(LoadError::Parse("MetaImage header contains invalid UTF-8".into()));
        };
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else { continue };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "ndims" => {
                ndims = val.parse::<usize>().map_err(|_| LoadError::Parse(format!("invalid NDims '{val}'")))?;
            }
            "dimsize" => {
                dim_size = val
                    .split_ascii_whitespace()
                    .map(|t| t.parse::<u32>().map_err(|_| LoadError::Parse(format!("invalid DimSize '{t}'"))))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "elementspacing" | "elementsize" => {
                for (dst, v) in spacing.iter_mut().zip(parse_f64_list(val)) {
                    if v.is_finite() && v > 0.0 {
                        *dst = v;
                    }
                }
            }
            "offset" | "origin" | "position" => {
                for (dst, v) in origin.iter_mut().zip(parse_f64_list(val)) {
                    if v.is_finite() {
                        *dst = v;
                    }
                }
            }
            "elementnumberofchannels" => {
                channels = val
                    .parse::<usize>()
                    .map_err(|_| LoadError::Parse(format!("invalid ElementNumberOfChannels '{val}'")))?;
            }
            "elementtype" => {
                elem_type = parse_met_type(val);
            }
            "elementbyteordermsb" | "binarydatabyteordermsb" => {
                big_endian = parse_bool(val);
            }
            "binarydata" => {
                binary = parse_bool(val);
            }
            "compresseddata" => {
                compressed = parse_bool(val);
            }
            "elementdatafile" => {
                data_file = Some(val.to_string());
                if val.eq_ignore_ascii_case("LOCAL") {
                    local_offset = Some(pos);
                    break;
                }
            }
            _ => {}
        }
    }

    if !(2..=3).contains(&ndims) || dim_size.len() < ndims {
        return Err(LoadError::Parse(format!(
            "MetaImage requires 2D or 3D DimSize (got NDims={ndims}, DimSize={dim_size:?})"
        )));
    }
    if channels == 0 || channels > MAX_COMPONENTS {
        return Err(LoadError::Parse(format!("MetaImage channel count {channels} out of range 1..={MAX_COMPONENTS}")));
    }
    let ty = elem_type.ok_or_else(|| LoadError::Parse("MetaImage missing or unsupported ElementType".into()))?;
    let dims = [dim_size[0], dim_size[1], if ndims == 3 { dim_size[2] } else { 1 }];
    let voxels = (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|n| n.checked_mul(dims[2] as usize))
        .ok_or_else(|| LoadError::Parse("MetaImage voxel count overflows".into()))?;
    if voxels == 0 || voxels > MAX_VOXELS {
        return Err(LoadError::Parse(format!("MetaImage voxel count {voxels} exceeds limit {MAX_VOXELS}")));
    }
    let total_vals =
        voxels.checked_mul(channels).ok_or_else(|| LoadError::Parse("MetaImage value count overflows".into()))?;
    let raw_need = total_vals
        .checked_mul(ty.byte_size())
        .ok_or_else(|| LoadError::Parse("MetaImage byte length overflows".into()))?;
    if raw_need > MAX_RAW_BYTES {
        return Err(LoadError::Parse(format!("MetaImage payload ({raw_need} bytes) exceeds limit")));
    }

    let df = data_file.ok_or_else(|| LoadError::Parse("MetaImage missing ElementDataFile".into()))?;
    let payload: Vec<u8> = if let Some(off) = local_offset {
        bytes.get(off..).unwrap_or(&[]).to_vec()
    } else {
        read_sibling_data(path, &df, MAX_RAW_BYTES)?
    };
    let decoded_bytes: Vec<u8>;
    let data_slice: &[u8] = if compressed {
        decoded_bytes = decompress_zlib_bounded(&payload, raw_need.max(4096))
            .map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;
        &decoded_bytes
    } else {
        &payload
    };

    let values = if binary {
        decode_raw(data_slice, ty, big_endian, total_vals)
            .map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?
    } else {
        let text = std::str::from_utf8(data_slice)
            .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in ASCII MetaImage data", path.display())))?;
        decode_ascii_floats(text, total_vals).map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?
    };

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("metaimage");
    let provenance = match forced {
        Some(h) => format!("loaded {} as MetaImage (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as MetaImage ({}x{}x{}, {channels} ch)", path.display(), dims[0], dims[1], dims[2]),
    };
    let scalar = ScalarArray {
        name: "MetaImage".into(),
        location: ScalarLocation::Point,
        components: channels as u32,
        values,
        units: None,
    };
    build_volume_scene(stem, "MetaImage", dims, origin, spacing, vec![scalar], provenance)
}
