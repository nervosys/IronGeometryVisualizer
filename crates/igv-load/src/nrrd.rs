//! NRRD (`.nrrd` / `.nhdr`) 2D & 3D regular image and volume reader (`NRRD0001`..`NRRD0005`).
//!
//! Supports attached (`.nrrd`) and detached (`data file:` `.nhdr`) payloads, `raw`, `ascii`/`text`, and `gzip`/`gz`
//! encodings, little/big endian, `spacings` / `space directions` / `space origin`, 2D RGB/RGBA or grayscale images
//! (e.g. `beach.nrrd`), and 3D scalar/multi-channel volumes.

use crate::vol_common::{
    MAX_COMPONENTS, MAX_RAW_BYTES, MAX_VOXELS, ScalarType, build_volume_scene, decode_ascii_floats, decode_raw,
    decompress_gzip_bounded, read_sibling_data,
};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::path::Path;

pub(crate) fn is_nrrd_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("nrrd") || e.eq_ignore_ascii_case("nhdr"))
}

pub(crate) fn is_nrrd_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("nrrd") || h.eq_ignore_ascii_case("nhdr")
}

fn parse_nrrd_type(s: &str) -> Option<ScalarType> {
    let norm: String = s.split_ascii_whitespace().collect::<Vec<_>>().join(" ").to_ascii_lowercase();
    match norm.as_str() {
        "signed char" | "int8" | "int8_t" => Some(ScalarType::I8),
        "uchar" | "unsigned char" | "uint8" | "uint8_t" => Some(ScalarType::U8),
        "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => Some(ScalarType::I16),
        "ushort" | "unsigned short" | "unsigned short int" | "uint16" | "uint16_t" => Some(ScalarType::U16),
        "int" | "signed int" | "int32" | "int32_t" => Some(ScalarType::I32),
        "uint" | "unsigned int" | "uint32" | "uint32_t" => Some(ScalarType::U32),
        "longlong"
        | "long long"
        | "long long int"
        | "signed long long"
        | "signed long long int"
        | "int64"
        | "int64_t" => Some(ScalarType::I64),
        "ulonglong" | "unsigned long long" | "unsigned long long int" | "uint64" | "uint64_t" => Some(ScalarType::U64),
        "float" => Some(ScalarType::F32),
        "double" => Some(ScalarType::F64),
        _ => None,
    }
}

fn is_channel_kind(k: &str) -> bool {
    matches!(
        k.trim().to_ascii_lowercase().as_str(),
        "rgb-color"
            | "rgba-color"
            | "hsv-color"
            | "xyz-color"
            | "vector"
            | "covariant-vector"
            | "normal"
            | "point"
            | "list"
            | "3-color"
            | "4-color"
            | "2-vector"
            | "3-vector"
            | "4-vector"
    )
}

fn parse_tuple_f64(s: &str) -> Vec<f64> {
    s.trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split([',', ' ', '\t'])
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse::<f64>().ok())
        .collect()
}

fn parse_space_direction_norms(s: &str) -> Vec<Option<f64>> {
    let mut out = Vec::new();
    let mut i = 0;
    let b = s.as_bytes();
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b'(' {
            if let Some(end) = s[i..].find(')') {
                let coords = parse_tuple_f64(&s[i..=i + end]);
                let norm = coords.iter().map(|x| x * x).sum::<f64>().sqrt();
                out.push((norm.is_finite() && norm > 0.0).then_some(norm));
                i += end + 1;
                continue;
            }
            break;
        } else {
            let end = s[i..].find(|c: char| c.is_ascii_whitespace()).map_or(b.len(), |k| i + k);
            // `none` marks a non-spatial (e.g. channel) axis.
            out.push(None);
            i = end;
        }
    }
    out
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if bytes.len() < 8 || !bytes.starts_with(b"NRRD") {
        return Err(LoadError::Parse(format!("{}: missing NRRD magic header", path.display())));
    }
    // Header ends at the first blank line (`\n\n` or `\r\n\r\n`) or EOF (for detached `.nhdr`).
    let mut header_end = bytes.len();
    let mut data_start: Option<usize> = None;
    let mut pos = 0usize;
    let mut line_no = 0usize;
    while pos < bytes.len() && line_no < 512 {
        let eol = bytes[pos..].iter().position(|&b| b == b'\n').map_or(bytes.len(), |i| pos + i);
        let raw_line = &bytes[pos..eol];
        let trimmed = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let next = if eol < bytes.len() { eol + 1 } else { bytes.len() };
        if trimmed.is_empty() && line_no > 0 {
            header_end = pos;
            data_start = Some(next);
            break;
        }
        pos = next;
        line_no += 1;
    }

    let header_str = std::str::from_utf8(&bytes[..header_end])
        .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in NRRD header", path.display())))?;

    let mut scalar_type: Option<ScalarType> = None;
    let mut dimension: usize = 0;
    let mut sizes: Vec<usize> = Vec::new();
    let mut kinds: Vec<String> = Vec::new();
    let mut spacings: Vec<Option<f64>> = Vec::new();
    let mut space_dirs: Vec<Option<f64>> = Vec::new();
    let mut origin = [0.0f64; 3];
    let mut encoding = String::from("raw");
    let mut big_endian = false;
    let mut data_file: Option<String> = None;

    for (idx, line) in header_str.lines().enumerate() {
        let line = line.trim();
        if idx == 0 || line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Key-value metadata uses `:=`; field specs use `:`.
        if line.contains(":=") && line.find(":=") < line.find(':').map(|x| x + 1) {
            continue;
        }
        let Some((k, v)) = line.split_once(':') else { continue };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "type" => scalar_type = parse_nrrd_type(val),
            "dimension" => {
                dimension =
                    val.parse::<usize>().map_err(|_| LoadError::Parse(format!("invalid NRRD dimension '{val}'")))?;
            }
            "sizes" => {
                sizes = val
                    .split_ascii_whitespace()
                    .map(|t| t.parse::<usize>().map_err(|_| LoadError::Parse(format!("invalid NRRD size '{t}'"))))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "kinds" => {
                kinds = val.split_ascii_whitespace().map(str::to_string).collect();
            }
            "spacings" => {
                spacings = val
                    .split_ascii_whitespace()
                    .map(|t| t.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0))
                    .collect();
            }
            "space directions" => {
                space_dirs = parse_space_direction_norms(val);
            }
            "space origin" => {
                for (dst, v) in origin.iter_mut().zip(parse_tuple_f64(val)) {
                    if v.is_finite() {
                        *dst = v;
                    }
                }
            }
            "encoding" => encoding = val.to_ascii_lowercase(),
            "endian" => big_endian = val.eq_ignore_ascii_case("big"),
            "data file" | "datafile" => data_file = Some(val.to_string()),
            _ => {}
        }
    }

    let ty =
        scalar_type.ok_or_else(|| LoadError::Parse(format!("{}: missing or unsupported NRRD type", path.display())))?;
    if !(2..=4).contains(&dimension) || sizes.len() != dimension {
        return Err(LoadError::Parse(format!(
            "{}: unsupported NRRD dimension {dimension} (sizes {sizes:?})",
            path.display()
        )));
    }

    // Decide whether axis 0 is a channel axis (RGB/RGBA/vector) vs spatial X.
    let axis0_is_channel = match dimension {
        4 => sizes[0] <= MAX_COMPONENTS,
        3 => {
            kinds.first().is_some_and(|k| is_channel_kind(k))
                || (space_dirs.first().is_some_and(|d| d.is_none()) && sizes[0] <= MAX_COMPONENTS)
                || (sizes[0] <= 4 && sizes[1] >= 8 && sizes[2] >= 8)
        }
        _ => false,
    };

    let (channels, spatial_offset, dims) = if axis0_is_channel {
        let ch = sizes[0];
        let nx = sizes[1];
        let ny = sizes[2];
        let nz = if dimension == 4 { sizes[3] } else { 1 };
        (ch, 1usize, [nx as u32, ny as u32, nz as u32])
    } else if dimension == 3 {
        (1usize, 0usize, [sizes[0] as u32, sizes[1] as u32, sizes[2] as u32])
    } else if dimension == 2 {
        (1usize, 0usize, [sizes[0] as u32, sizes[1] as u32, 1])
    } else {
        return Err(LoadError::Parse(format!("{}: 4D NRRD requires channel axis <= {MAX_COMPONENTS}", path.display())));
    };

    if channels == 0 || channels > MAX_COMPONENTS {
        return Err(LoadError::Parse(format!("NRRD channel count {channels} out of range")));
    }
    let voxels = (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|n| n.checked_mul(dims[2] as usize))
        .ok_or_else(|| LoadError::Parse("NRRD voxel count overflows".into()))?;
    if voxels == 0 || voxels > MAX_VOXELS {
        return Err(LoadError::Parse(format!("NRRD voxel count {voxels} exceeds limit {MAX_VOXELS}")));
    }
    let total_vals =
        voxels.checked_mul(channels).ok_or_else(|| LoadError::Parse("NRRD value count overflows".into()))?;
    let raw_need =
        total_vals.checked_mul(ty.byte_size()).ok_or_else(|| LoadError::Parse("NRRD byte length overflows".into()))?;
    if raw_need > MAX_RAW_BYTES {
        return Err(LoadError::Parse(format!("NRRD payload ({raw_need} bytes) exceeds limit")));
    }

    let mut spacing = [1.0f64; 3];
    let sp_src = if !space_dirs.is_empty() { &space_dirs } else { &spacings };
    for (a, dst) in spacing.iter_mut().enumerate() {
        if let Some(Some(s)) = sp_src.get(spatial_offset + a) {
            *dst = *s;
        }
    }

    let external_buf: Vec<u8>;
    let payload: &[u8] = if let Some(ref rel) = data_file {
        external_buf = read_sibling_data(path, rel, MAX_RAW_BYTES)?;
        &external_buf
    } else if let Some(start) = data_start {
        bytes.get(start..).unwrap_or(&[])
    } else {
        return Err(LoadError::Parse(format!("{}: missing NRRD payload", path.display())));
    };

    let values = match encoding.as_str() {
        "raw" => decode_raw(payload, ty, big_endian, total_vals)
            .map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?,
        "gzip" | "gz" => {
            let uncomp = decompress_gzip_bounded(payload, raw_need.max(4096))
                .map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;
            decode_raw(&uncomp, ty, big_endian, total_vals)
                .map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?
        }
        "ascii" | "txt" | "text" => {
            let text = std::str::from_utf8(payload)
                .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in ASCII NRRD data", path.display())))?;
            decode_ascii_floats(text, total_vals).map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?
        }
        other => {
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: unsupported NRRD encoding '{other}'",
                path.display()
            )));
        }
    };

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("nrrd");
    let provenance = match forced {
        Some(h) => format!("loaded {} as NRRD (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as NRRD ({}x{}x{}, {channels} ch)", path.display(), dims[0], dims[1], dims[2]),
    };
    let scalar = ScalarArray {
        name: "NRRDImage".into(),
        location: ScalarLocation::Point,
        components: channels as u32,
        values,
        units: None,
    };
    build_volume_scene(stem, "NRRD", dims, origin, spacing, vec![scalar], provenance)
}
