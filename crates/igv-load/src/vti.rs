//! VTK XML ImageData (`.vti`) 2D & 3D regular volume reader.
//!
//! Supports `<VTKFile type="ImageData">` with `WholeExtent`, `Origin`, `Spacing`, `<PointData>`, `<CellData>`,
//! `format="ascii"`, `format="binary"` (raw and `vtkZLibDataCompressor`, including split base64 header+body), and
//! `format="appended"` (`encoding="raw"` and `encoding="base64"`, `header_type="UInt32"` / `"UInt64"`).

use crate::vol_common::{
    MAX_COMPONENTS, MAX_RAW_BYTES, MAX_VOXELS, ScalarType, build_volume_scene, decode_ascii_floats,
    decode_base64_stream, decode_raw, decompress_zlib_bounded,
};
use igv_scene::{LoadError, ScalarArray, ScalarLocation, Scene};
use std::path::Path;

pub(crate) fn is_vti_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vti"))
}

pub(crate) fn is_vti_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("vti") || h.eq_ignore_ascii_case("vtkxmlvti")
}

fn parse_vtk_type(s: &str) -> Option<ScalarType> {
    match s.trim() {
        "Int8" => Some(ScalarType::I8),
        "UInt8" => Some(ScalarType::U8),
        "Int16" => Some(ScalarType::I16),
        "UInt16" => Some(ScalarType::U16),
        "Int32" => Some(ScalarType::I32),
        "UInt32" => Some(ScalarType::U32),
        "Int64" => Some(ScalarType::I64),
        "UInt64" => Some(ScalarType::U64),
        "Float32" => Some(ScalarType::F32),
        "Float64" => Some(ScalarType::F64),
        _ => None,
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[derive(Clone, Copy)]
struct VtkBinarySpec {
    big_endian: bool,
    header_u64: bool,
    zlib: bool,
}

impl VtkBinarySpec {
    fn header_size(self) -> usize {
        if self.header_u64 { 8 } else { 4 }
    }

    fn read_header_word(self, bytes: &[u8], offset: usize) -> Option<usize> {
        if self.header_u64 {
            let s = bytes.get(offset..offset + 8)?;
            let b = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
            let v = if self.big_endian { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) };
            usize::try_from(v).ok()
        } else {
            let s = bytes.get(offset..offset + 4)?;
            let b = [s[0], s[1], s[2], s[3]];
            let v = if self.big_endian { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) };
            Some(v as usize)
        }
    }

    /// Decode a VTK raw or zlib-block-compressed binary block starting at `bytes[0..]`.
    fn decode_block(self, bytes: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
        let hs = self.header_size();
        if !self.zlib {
            let nbytes = self.read_header_word(bytes, 0).ok_or_else(|| "truncated VTK binary header".to_string())?;
            if nbytes > max_out {
                return Err(format!("VTK array ({nbytes} bytes) exceeds limit"));
            }
            let data =
                bytes.get(hs..hs.saturating_add(nbytes)).ok_or_else(|| "truncated VTK binary array".to_string())?;
            return Ok(data.to_vec());
        }
        // VTK zlib block compressor layout: [num_blocks, block_size, last_block_size, csize_0..csize_{n-1}], then blocks.
        let num_blocks = self.read_header_word(bytes, 0).ok_or_else(|| "truncated VTK zlib header".to_string())?;
        let block_size = self.read_header_word(bytes, hs).ok_or_else(|| "truncated VTK zlib block_size".to_string())?;
        let last_block_size =
            self.read_header_word(bytes, 2 * hs).ok_or_else(|| "truncated VTK zlib last_block_size".to_string())?;
        if num_blocks == 0 {
            return Ok(Vec::new());
        }
        if num_blocks > 1_000_000 {
            return Err("VTK zlib block count exceeds safety limit".into());
        }
        let expected_total = (num_blocks - 1)
            .checked_mul(block_size)
            .and_then(|n| n.checked_add(last_block_size))
            .ok_or_else(|| "VTK zlib uncompressed size overflows".to_string())?;
        if expected_total > max_out {
            return Err(format!("VTK zlib payload ({expected_total} bytes) exceeds safety limit"));
        }
        let hdr_bytes =
            (3usize.checked_add(num_blocks).ok_or("header overflow")?).checked_mul(hs).ok_or("header byte overflow")?;
        if bytes.len() < hdr_bytes {
            return Err("truncated VTK zlib compressed-size table".into());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(expected_total).map_err(|_| "VTK zlib output allocation failed".to_string())?;
        let mut off = hdr_bytes;
        for b in 0..num_blocks {
            let csize = self.read_header_word(bytes, (3 + b) * hs).ok_or("truncated csize")?;
            let chunk = bytes
                .get(off..off.checked_add(csize).ok_or("csize overflow")?)
                .ok_or_else(|| "truncated VTK zlib compressed block".to_string())?;
            let expect_b = if b + 1 == num_blocks { last_block_size } else { block_size };
            let dec = decompress_zlib_bounded(chunk, expect_b.max(block_size).min(max_out))?;
            if out.len().saturating_add(dec.len()) > max_out {
                return Err("VTK zlib output exceeds safety limit".into());
            }
            out.extend_from_slice(&dec);
            off += csize;
        }
        Ok(out)
    }
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    // Split before `<AppendedData` so raw binary appended bytes never trip XML UTF-8 parsing.
    let (xml_part, appended_raw, appended_base64): (String, Option<&[u8]>, bool) =
        if let Some(app_pos) = find_subslice(bytes, b"<AppendedData") {
            let tag_end = bytes[app_pos..]
                .iter()
                .position(|&b| b == b'>')
                .ok_or_else(|| LoadError::Parse(format!("{}: unclosed <AppendedData> tag", path.display())))?;
            let tag_str = std::str::from_utf8(&bytes[app_pos..app_pos + tag_end + 1]).unwrap_or("");
            let is_b64 = tag_str.contains("base64");
            let after = &bytes[app_pos + tag_end + 1..];
            let end_pos = find_subslice(after, b"</AppendedData>").unwrap_or(after.len());
            let body = &after[..end_pos];
            // VTK AppendedData always starts after the first `_` marker byte.
            let raw_data = body.iter().position(|&b| b == b'_').map(|u| &body[u + 1..]);
            let mut prefix = String::from_utf8(bytes[..app_pos].to_vec())
                .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in VTI XML header", path.display())))?;
            prefix.push_str("</VTKFile>");
            (prefix, raw_data, is_b64)
        } else {
            let s = std::str::from_utf8(bytes)
                .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in VTI XML", path.display())))?;
            (s.to_string(), None, false)
        };

    let doc = roxmltree::Document::parse(&xml_part)
        .map_err(|e| LoadError::Parse(format!("{}: XML parse error: {e}", path.display())))?;
    let root = doc.root_element();
    if root.tag_name().name() != "VTKFile" || root.attribute("type") != Some("ImageData") {
        return Err(LoadError::Parse(format!("{}: not a VTK ImageData (.vti) file", path.display())));
    }
    let big_endian = root.attribute("byte_order").is_some_and(|s| s.eq_ignore_ascii_case("BigEndian"));
    let header_u64 = root.attribute("header_type").is_some_and(|s| s.eq_ignore_ascii_case("UInt64"));
    let zlib = match root.attribute("compressor") {
        None | Some("") => false,
        Some("vtkZLibDataCompressor") => true,
        Some(other) => {
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: unsupported VTI compressor '{other}'",
                path.display()
            )));
        }
    };
    let spec = VtkBinarySpec { big_endian, header_u64, zlib };

    let img_node = root
        .children()
        .find(|n| n.has_tag_name("ImageData"))
        .ok_or_else(|| LoadError::Parse(format!("{}: missing <ImageData> element", path.display())))?;

    let parse_ext = |s: &str| -> Result<[i64; 6], LoadError> {
        let v: Vec<i64> = s
            .split_ascii_whitespace()
            .map(|t| t.parse::<i64>().map_err(|_| LoadError::Parse(format!("invalid Extent '{t}'"))))
            .collect::<Result<Vec<_>, _>>()?;
        if v.len() != 6 || v[1] < v[0] || v[3] < v[2] || v[5] < v[4] {
            return Err(LoadError::Parse(format!("invalid ImageData Extent '{s}'")));
        }
        Ok([v[0], v[1], v[2], v[3], v[4], v[5]])
    };

    let whole = parse_ext(
        img_node.attribute("WholeExtent").ok_or_else(|| LoadError::Parse("VTI missing WholeExtent".into()))?,
    )?;
    let piece_node = img_node.children().find(|n| n.has_tag_name("Piece"));
    let ext = piece_node.and_then(|p| p.attribute("Extent")).map(parse_ext).transpose()?.unwrap_or(whole);

    let parse3 = |attr: Option<&str>, fallback: [f64; 3]| -> [f64; 3] {
        let mut out = fallback;
        if let Some(s) = attr {
            for (dst, v) in out.iter_mut().zip(s.split_ascii_whitespace().filter_map(|t| t.parse::<f64>().ok())) {
                if v.is_finite() {
                    *dst = v;
                }
            }
        }
        out
    };
    let raw_origin = parse3(img_node.attribute("Origin"), [0.0; 3]);
    let spacing = parse3(img_node.attribute("Spacing"), [1.0; 3]);
    if spacing.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
        return Err(LoadError::Parse("VTI spacing must be positive and finite".into()));
    }
    let dims: [u32; 3] = [
        u32::try_from(ext[1] - ext[0] + 1).map_err(|_| LoadError::Parse("VTI extent overflow".into()))?,
        u32::try_from(ext[3] - ext[2] + 1).map_err(|_| LoadError::Parse("VTI extent overflow".into()))?,
        u32::try_from(ext[5] - ext[4] + 1).map_err(|_| LoadError::Parse("VTI extent overflow".into()))?,
    ];
    let origin: [f64; 3] = [
        raw_origin[0] + ext[0] as f64 * spacing[0],
        raw_origin[1] + ext[2] as f64 * spacing[1],
        raw_origin[2] + ext[4] as f64 * spacing[2],
    ];

    let n_pts = (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|n| n.checked_mul(dims[2] as usize))
        .ok_or_else(|| LoadError::Parse("VTI point count overflows".into()))?;
    if n_pts == 0 || n_pts > MAX_VOXELS {
        return Err(LoadError::Parse(format!("VTI voxel count {n_pts} exceeds limit {MAX_VOXELS}")));
    }
    let n_cells = ((dims[0].saturating_sub(1)).max(1) as usize)
        .saturating_mul((dims[1].saturating_sub(1)).max(1) as usize)
        .saturating_mul((dims[2].saturating_sub(1)).max(1) as usize);

    let mut scalars: Vec<ScalarArray> = Vec::new();
    let container = piece_node.unwrap_or(img_node);
    for (tag, loc, tuples) in [("PointData", ScalarLocation::Point, n_pts), ("CellData", ScalarLocation::Cell, n_cells)]
    {
        let Some(group) = container.children().find(|n| n.has_tag_name(tag)) else { continue };
        let active_name = group.attribute("Scalars");
        let mut group_arrays: Vec<ScalarArray> = Vec::new();

        for arr in group.children().filter(|n| n.has_tag_name("DataArray")) {
            let Some(ty) = arr.attribute("type").and_then(parse_vtk_type) else { continue };
            let comps = arr.attribute("NumberOfComponents").and_then(|s| s.parse::<usize>().ok()).unwrap_or(1);
            if comps == 0 || comps > MAX_COMPONENTS {
                continue;
            }
            let name = arr.attribute("Name").unwrap_or("Scalars").to_string();
            let count = match tuples.checked_mul(comps) {
                Some(c) if c <= MAX_VOXELS.saturating_mul(MAX_COMPONENTS) => c,
                _ => continue,
            };
            let need_bytes = match count.checked_mul(ty.byte_size()) {
                Some(b) if b <= MAX_RAW_BYTES => b,
                _ => continue,
            };
            let fmt = arr.attribute("format").unwrap_or("ascii");
            let vals_res: Result<Vec<f32>, String> = match fmt {
                "ascii" => decode_ascii_floats(arr.text().unwrap_or(""), count),
                "binary" => {
                    let b64 = arr.text().unwrap_or("");
                    decode_base64_stream(b64, MAX_RAW_BYTES)
                        .and_then(|raw| spec.decode_block(&raw, need_bytes.max(4096)))
                        .and_then(|dec| decode_raw(&dec, ty, spec.big_endian, count))
                }
                "appended" => {
                    let off = arr
                        .attribute("offset")
                        .and_then(|s| s.parse::<usize>().ok())
                        .ok_or_else(|| format!("VTI DataArray '{name}' missing offset"));
                    off.and_then(|offset| {
                        let app = appended_raw.ok_or_else(|| "VTI missing <AppendedData>".to_string())?;
                        let slice =
                            app.get(offset..).ok_or_else(|| format!("VTI appended offset {offset} out of bounds"))?;
                        if appended_base64 {
                            let s = std::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in base64 AppendedData")?;
                            let raw = decode_base64_stream(s, MAX_RAW_BYTES)?;
                            let dec = spec.decode_block(&raw, need_bytes.max(4096))?;
                            decode_raw(&dec, ty, spec.big_endian, count)
                        } else {
                            let dec = spec.decode_block(slice, need_bytes.max(4096))?;
                            decode_raw(&dec, ty, spec.big_endian, count)
                        }
                    })
                }
                _ => continue,
            };
            match vals_res {
                Ok(values) => group_arrays.push(ScalarArray {
                    name,
                    location: loc,
                    components: comps as u32,
                    values,
                    units: None,
                }),
                Err(e) => {
                    return Err(LoadError::Parse(format!("{}: DataArray '{name}': {e}", path.display())));
                }
            }
        }
        // Keep VTK's declared active `Scalars="..."` array first so default selection matches F3D.
        if let Some(active) = active_name {
            if let Some(pos) = group_arrays.iter().position(|a| a.name == active) {
                let item = group_arrays.remove(pos);
                group_arrays.insert(0, item);
            }
        }
        scalars.extend(group_arrays);
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vti");
    let provenance = match forced {
        Some(h) => format!("loaded {} as VTK ImageData (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as VTK ImageData ({}x{}x{}, {} array(s))",
            path.display(),
            dims[0],
            dims[1],
            dims[2],
            scalars.len()
        ),
    };
    build_volume_scene(stem, "VTK ImageData", dims, origin, spacing, scalars, provenance)
}
