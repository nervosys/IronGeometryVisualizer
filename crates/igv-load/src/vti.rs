//! VTK XML structured dataset readers:
//! - `.vti` (`ImageData`) — regular 2D/3D image volumes (`Scene::image_volumes` + outer shell)
//! - `.vtr` (`RectilinearGrid`) — rectilinear 2D/3D grids (`MeshData` outer surface + `VolumeMesh` tetrahedra)
//! - `.vts` (`StructuredGrid`) — curvilinear 2D/3D grids (`MeshData` outer surface + `VolumeMesh` tetrahedra)
//!
//! Supports `WholeExtent`, `<Piece Extent>`, `<PointData>`, `<CellData>` (honouring active `Scalars="..."`),
//! `format="ascii"`, `format="binary"`, and `format="appended"` (`encoding="raw"` and `encoding="base64"`),
//! `header_type="UInt32"` / `"UInt64"`, `byte_order="LittleEndian"` / `"BigEndian"`, and both
//! `vtkZLibDataCompressor` and `vtkLZMADataCompressor`.

use crate::vol_common::{
    MAX_COMPONENTS, MAX_RAW_BYTES, MAX_VOXELS, ScalarType, build_volume_scene, decode_ascii_f64, decode_ascii_floats,
    decode_base64_stream, decode_raw, decode_raw_f64, decompress_xz_bounded, decompress_zlib_bounded,
};
use igv_scene::{Aabb, LoadError, MeshData, ScalarArray, ScalarLocation, Scene, VolumeMesh};
use std::path::Path;

const MAX_STRUCTURED_HEXES: usize = 500_000;
const MAX_STRUCTURED_FACE_DIV: usize = 512;

pub(crate) fn is_vti_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vti"))
}

pub(crate) fn is_vtr_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vtr"))
}

pub(crate) fn is_vts_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vts"))
}

pub(crate) fn is_vtk_xml_grid_path(path: &Path) -> bool {
    is_vti_path(path) || is_vtr_path(path) || is_vts_path(path)
}

pub(crate) fn is_vti_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("vti") || h.eq_ignore_ascii_case("vtkxmlvti")
}

pub(crate) fn is_vtr_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("vtr") || h.eq_ignore_ascii_case("vtkxmlvtr")
}

pub(crate) fn is_vts_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("vts") || h.eq_ignore_ascii_case("vtkxmlvts")
}

pub(crate) fn is_vtk_xml_grid_hint(hint: &str) -> bool {
    is_vti_hint(hint) || is_vtr_hint(hint) || is_vts_hint(hint)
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum VtkCompressor {
    None,
    Zlib,
    Lzma,
}

#[derive(Clone, Copy)]
struct VtkBinarySpec {
    big_endian: bool,
    header_u64: bool,
    compressor: VtkCompressor,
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

    /// Decode a VTK raw, zlib-block, or LZMA/xz-block compressed binary block starting at `bytes[0..]`.
    fn decode_block(self, bytes: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
        let hs = self.header_size();
        if self.compressor == VtkCompressor::None {
            let nbytes = self.read_header_word(bytes, 0).ok_or_else(|| "truncated VTK binary header".to_string())?;
            if nbytes > max_out {
                return Err(format!("VTK array ({nbytes} bytes) exceeds limit"));
            }
            let data =
                bytes.get(hs..hs.saturating_add(nbytes)).ok_or_else(|| "truncated VTK binary array".to_string())?;
            return Ok(data.to_vec());
        }
        // VTK block compressor layout: [num_blocks, block_size, last_block_size, csize_0..csize_{n-1}], then blocks.
        // Note: when total uncompressed size is an exact multiple of `block_size`, VTK writes `last_block_size = 0`.
        let num_blocks =
            self.read_header_word(bytes, 0).ok_or_else(|| "truncated VTK compressed header".to_string())?;
        let block_size =
            self.read_header_word(bytes, hs).ok_or_else(|| "truncated VTK compressed block_size".to_string())?;
        let last_block_size = self
            .read_header_word(bytes, 2 * hs)
            .ok_or_else(|| "truncated VTK compressed last_block_size".to_string())?;
        if num_blocks == 0 {
            return Ok(Vec::new());
        }
        if num_blocks > 1_000_000 {
            return Err("VTK compressed block count exceeds safety limit".into());
        }
        let effective_last = if last_block_size == 0 { block_size } else { last_block_size };
        let expected_total = (num_blocks - 1)
            .checked_mul(block_size)
            .and_then(|n| n.checked_add(effective_last))
            .ok_or_else(|| "VTK compressed uncompressed size overflows".to_string())?;
        if expected_total > max_out {
            return Err(format!("VTK compressed payload ({expected_total} bytes) exceeds safety limit"));
        }
        let hdr_bytes =
            (3usize.checked_add(num_blocks).ok_or("header overflow")?).checked_mul(hs).ok_or("header byte overflow")?;
        if bytes.len() < hdr_bytes {
            return Err("truncated VTK compressed-size table".into());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(expected_total).map_err(|_| "VTK compressed output allocation failed".to_string())?;
        let mut off = hdr_bytes;
        for b in 0..num_blocks {
            let csize = self.read_header_word(bytes, (3 + b) * hs).ok_or("truncated csize")?;
            let chunk = bytes
                .get(off..off.checked_add(csize).ok_or("csize overflow")?)
                .ok_or_else(|| "truncated VTK compressed block".to_string())?;
            let expect_b = if b + 1 == num_blocks { effective_last } else { block_size };
            let limit = expect_b.max(block_size).min(max_out);
            let dec = match self.compressor {
                VtkCompressor::Zlib => decompress_zlib_bounded(chunk, limit)?,
                VtkCompressor::Lzma => decompress_xz_bounded(chunk, limit)?,
                VtkCompressor::None => unreachable!(),
            };
            if out.len().saturating_add(dec.len()) > max_out {
                return Err("VTK compressed output exceeds safety limit".into());
            }
            out.extend_from_slice(&dec);
            off += csize;
        }
        Ok(out)
    }
}

struct AppendedSection<'a> {
    raw: Option<&'a [u8]>,
    base64: bool,
}

fn split_xml_and_appended<'a>(path: &Path, bytes: &'a [u8]) -> Result<(String, AppendedSection<'a>), LoadError> {
    if let Some(app_pos) = find_subslice(bytes, b"<AppendedData") {
        let tag_end = bytes[app_pos..]
            .iter()
            .position(|&b| b == b'>')
            .ok_or_else(|| LoadError::Parse(format!("{}: unclosed <AppendedData> tag", path.display())))?;
        let tag_str = std::str::from_utf8(&bytes[app_pos..app_pos + tag_end + 1]).unwrap_or("");
        let base64 = tag_str.contains("base64");
        let after = &bytes[app_pos + tag_end + 1..];
        let end_pos = find_subslice(after, b"</AppendedData>").unwrap_or(after.len());
        let body = &after[..end_pos];
        let raw = body.iter().position(|&b| b == b'_').map(|u| &body[u + 1..]);
        let mut prefix = String::from_utf8(bytes[..app_pos].to_vec())
            .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in VTK XML header", path.display())))?;
        prefix.push_str("</VTKFile>");
        Ok((prefix, AppendedSection { raw, base64 }))
    } else {
        let s = std::str::from_utf8(bytes)
            .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in VTK XML", path.display())))?;
        Ok((s.to_string(), AppendedSection { raw: None, base64: false }))
    }
}

fn parse_extent(s: &str) -> Result<[i64; 6], LoadError> {
    let v: Vec<i64> = s
        .split_ascii_whitespace()
        .map(|t| t.parse::<i64>().map_err(|_| LoadError::Parse(format!("invalid Extent '{t}'"))))
        .collect::<Result<Vec<_>, _>>()?;
    if v.len() != 6 || v[1] < v[0] || v[3] < v[2] || v[5] < v[4] {
        return Err(LoadError::Parse(format!("invalid VTK Extent '{s}'")));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5]])
}

fn decode_data_array_bytes(
    arr: roxmltree::Node<'_, '_>,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
    need_bytes: usize,
) -> Result<Vec<u8>, String> {
    let fmt = arr.attribute("format").unwrap_or("ascii");
    match fmt {
        "binary" => {
            let b64 = arr.text().unwrap_or("");
            let raw = decode_base64_stream(b64, MAX_RAW_BYTES)?;
            spec.decode_block(&raw, need_bytes.max(4096))
        }
        "appended" => {
            let offset = arr
                .attribute("offset")
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| "VTK DataArray missing offset".to_string())?;
            let app = appended.raw.ok_or_else(|| "VTK file missing <AppendedData>".to_string())?;
            let slice = app.get(offset..).ok_or_else(|| format!("VTK appended offset {offset} out of bounds"))?;
            if appended.base64 {
                let s = std::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in base64 AppendedData")?;
                let raw = decode_base64_stream(s, MAX_RAW_BYTES)?;
                spec.decode_block(&raw, need_bytes.max(4096))
            } else {
                spec.decode_block(slice, need_bytes.max(4096))
            }
        }
        other => Err(format!("unsupported VTK DataArray format '{other}'")),
    }
}

fn decode_data_array_f32(
    arr: roxmltree::Node<'_, '_>,
    ty: ScalarType,
    count: usize,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
) -> Result<Vec<f32>, String> {
    let need_bytes = count.checked_mul(ty.byte_size()).ok_or("array byte size overflow")?;
    if need_bytes > MAX_RAW_BYTES {
        return Err(format!("VTK array ({need_bytes} bytes) exceeds safety limit"));
    }
    if arr.attribute("format").unwrap_or("ascii") == "ascii" {
        decode_ascii_floats(arr.text().unwrap_or(""), count)
    } else {
        let dec = decode_data_array_bytes(arr, spec, appended, need_bytes)?;
        decode_raw(&dec, ty, spec.big_endian, count)
    }
}

fn decode_data_array_f64(
    arr: roxmltree::Node<'_, '_>,
    ty: ScalarType,
    count: usize,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
) -> Result<Vec<f64>, String> {
    let need_bytes = count.checked_mul(ty.byte_size()).ok_or("array byte size overflow")?;
    if need_bytes > MAX_RAW_BYTES {
        return Err(format!("VTK array ({need_bytes} bytes) exceeds safety limit"));
    }
    if arr.attribute("format").unwrap_or("ascii") == "ascii" {
        decode_ascii_f64(arr.text().unwrap_or(""), count)
    } else {
        let dec = decode_data_array_bytes(arr, spec, appended, need_bytes)?;
        decode_raw_f64(&dec, ty, spec.big_endian, count)
    }
}

fn read_point_and_cell_arrays(
    path: &Path,
    container: roxmltree::Node<'_, '_>,
    n_pts: usize,
    n_cells: usize,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
) -> Result<Vec<ScalarArray>, LoadError> {
    let mut scalars = Vec::new();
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
            let fmt = arr.attribute("format").unwrap_or("ascii");
            if !matches!(fmt, "ascii" | "binary" | "appended") {
                continue;
            }
            match decode_data_array_f32(arr, ty, count, spec, appended) {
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
        if let Some(active) = active_name
            && let Some(pos) = group_arrays.iter().position(|a| a.name == active)
        {
            let item = group_arrays.remove(pos);
            group_arrays.insert(0, item);
        }
        scalars.extend(group_arrays);
    }
    Ok(scalars)
}

/// Load a VTK XML ImageData (`.vti`), RectilinearGrid (`.vtr`), or StructuredGrid (`.vts`) file.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let (xml_part, appended) = split_xml_and_appended(path, bytes)?;
    let doc = roxmltree::Document::parse(&xml_part)
        .map_err(|e| LoadError::Parse(format!("{}: XML parse error: {e}", path.display())))?;
    let root = doc.root_element();
    if root.tag_name().name() != "VTKFile" {
        return Err(LoadError::Parse(format!("{}: missing <VTKFile> root element", path.display())));
    }
    let big_endian = root.attribute("byte_order").is_some_and(|s| s.eq_ignore_ascii_case("BigEndian"));
    let header_u64 = root.attribute("header_type").is_some_and(|s| s.eq_ignore_ascii_case("UInt64"));
    let compressor = match root.attribute("compressor") {
        None | Some("") => VtkCompressor::None,
        Some("vtkZLibDataCompressor") => VtkCompressor::Zlib,
        Some("vtkLZMADataCompressor") => VtkCompressor::Lzma,
        Some(other) => {
            return Err(LoadError::UnsupportedFormat(format!(
                "{}: unsupported VTK XML compressor '{other}'",
                path.display()
            )));
        }
    };
    let spec = VtkBinarySpec { big_endian, header_u64, compressor };

    match root.attribute("type") {
        Some("ImageData") => load_image_data(path, root, spec, &appended, forced),
        Some("RectilinearGrid") => load_rectilinear_grid(path, root, spec, &appended, forced),
        Some("StructuredGrid") => load_structured_grid(path, root, spec, &appended, forced),
        Some(other) => {
            Err(LoadError::Parse(format!("{}: unsupported VTK XML structured type '{other}'", path.display())))
        }
        None => Err(LoadError::Parse(format!("{}: missing VTKFile type attribute", path.display()))),
    }
}

fn load_image_data(
    path: &Path,
    root: roxmltree::Node<'_, '_>,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
    forced: Option<&str>,
) -> Result<Scene, LoadError> {
    let img_node = root
        .children()
        .find(|n| n.has_tag_name("ImageData"))
        .ok_or_else(|| LoadError::Parse(format!("{}: missing <ImageData> element", path.display())))?;
    let whole = parse_extent(
        img_node.attribute("WholeExtent").ok_or_else(|| LoadError::Parse("VTI missing WholeExtent".into()))?,
    )?;
    let piece_node = img_node.children().find(|n| n.has_tag_name("Piece"));
    let ext = piece_node.and_then(|p| p.attribute("Extent")).map(parse_extent).transpose()?.unwrap_or(whole);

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
    let dims = extent_dims(ext, "VTI")?;
    let origin: [f64; 3] = [
        raw_origin[0] + ext[0] as f64 * spacing[0],
        raw_origin[1] + ext[2] as f64 * spacing[1],
        raw_origin[2] + ext[4] as f64 * spacing[2],
    ];
    let (n_pts, n_cells) = grid_counts(dims, "VTI")?;
    let container = piece_node.unwrap_or(img_node);
    let scalars = read_point_and_cell_arrays(path, container, n_pts, n_cells, spec, appended)?;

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

fn load_rectilinear_grid(
    path: &Path,
    root: roxmltree::Node<'_, '_>,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
    forced: Option<&str>,
) -> Result<Scene, LoadError> {
    let grid_node = root
        .children()
        .find(|n| n.has_tag_name("RectilinearGrid"))
        .ok_or_else(|| LoadError::Parse(format!("{}: missing <RectilinearGrid> element", path.display())))?;
    let whole = parse_extent(
        grid_node.attribute("WholeExtent").ok_or_else(|| LoadError::Parse("VTR missing WholeExtent".into()))?,
    )?;
    let piece_node = grid_node.children().find(|n| n.has_tag_name("Piece"));
    let ext = piece_node.and_then(|p| p.attribute("Extent")).map(parse_extent).transpose()?.unwrap_or(whole);
    let dims = extent_dims(ext, "VTR")?;
    let (n_pts, n_cells) = grid_counts(dims, "VTR")?;
    let container = piece_node.unwrap_or(grid_node);

    let coords_node = container
        .children()
        .find(|n| n.has_tag_name("Coordinates"))
        .ok_or_else(|| LoadError::Parse(format!("{}: VTR missing <Coordinates>", path.display())))?;
    let coord_arrays: Vec<_> = coords_node.children().filter(|n| n.has_tag_name("DataArray")).collect();
    if coord_arrays.len() < 3 {
        return Err(LoadError::Parse(format!("{}: VTR <Coordinates> requires 3 DataArrays", path.display())));
    }
    let mut axes: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for a in 0..3 {
        let ty = coord_arrays[a]
            .attribute("type")
            .and_then(parse_vtk_type)
            .ok_or_else(|| LoadError::Parse("VTR coordinate DataArray missing type".into()))?;
        axes[a] = decode_data_array_f64(coord_arrays[a], ty, dims[a] as usize, spec, appended)
            .map_err(|e| LoadError::Parse(format!("{}: VTR coordinate axis {a}: {e}", path.display())))?;
    }

    let mut points = Vec::new();
    points.try_reserve_exact(n_pts).map_err(|_| LoadError::Parse("VTR point allocation failed".into()))?;
    for &z in &axes[2] {
        for &y in &axes[1] {
            for &x in &axes[0] {
                points.push([x, y, z]);
            }
        }
    }
    let scalars = read_point_and_cell_arrays(path, container, n_pts, n_cells, spec, appended)?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vtr");
    let provenance = match forced {
        Some(h) => format!("loaded {} as VTK RectilinearGrid (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as VTK RectilinearGrid ({}x{}x{}, {} array(s))",
            path.display(),
            dims[0],
            dims[1],
            dims[2],
            scalars.len()
        ),
    };
    build_structured_grid_scene(stem, "VTK RectilinearGrid", dims, &points, scalars, provenance)
}

fn load_structured_grid(
    path: &Path,
    root: roxmltree::Node<'_, '_>,
    spec: VtkBinarySpec,
    appended: &AppendedSection<'_>,
    forced: Option<&str>,
) -> Result<Scene, LoadError> {
    let grid_node = root
        .children()
        .find(|n| n.has_tag_name("StructuredGrid"))
        .ok_or_else(|| LoadError::Parse(format!("{}: missing <StructuredGrid> element", path.display())))?;
    let whole = parse_extent(
        grid_node.attribute("WholeExtent").ok_or_else(|| LoadError::Parse("VTS missing WholeExtent".into()))?,
    )?;
    let piece_node = grid_node.children().find(|n| n.has_tag_name("Piece"));
    let ext = piece_node.and_then(|p| p.attribute("Extent")).map(parse_extent).transpose()?.unwrap_or(whole);
    let dims = extent_dims(ext, "VTS")?;
    let (n_pts, n_cells) = grid_counts(dims, "VTS")?;
    let container = piece_node.unwrap_or(grid_node);

    let pts_node = container
        .children()
        .find(|n| n.has_tag_name("Points"))
        .and_then(|n| n.children().find(|c| c.has_tag_name("DataArray")))
        .ok_or_else(|| LoadError::Parse(format!("{}: VTS missing <Points><DataArray>", path.display())))?;
    let pt_ty = pts_node
        .attribute("type")
        .and_then(parse_vtk_type)
        .ok_or_else(|| LoadError::Parse("VTS <Points> missing type".into()))?;
    let flat = decode_data_array_f64(pts_node, pt_ty, n_pts.saturating_mul(3), spec, appended)
        .map_err(|e| LoadError::Parse(format!("{}: VTS <Points>: {e}", path.display())))?;
    let mut points = Vec::new();
    points.try_reserve_exact(n_pts).map_err(|_| LoadError::Parse("VTS point allocation failed".into()))?;
    for c in flat.as_chunks::<3>().0 {
        points.push([c[0], c[1], c[2]]);
    }

    let scalars = read_point_and_cell_arrays(path, container, n_pts, n_cells, spec, appended)?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vts");
    let provenance = match forced {
        Some(h) => format!("loaded {} as VTK StructuredGrid (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as VTK StructuredGrid ({}x{}x{}, {} array(s))",
            path.display(),
            dims[0],
            dims[1],
            dims[2],
            scalars.len()
        ),
    };
    build_structured_grid_scene(stem, "VTK StructuredGrid", dims, &points, scalars, provenance)
}

fn extent_dims(ext: [i64; 6], tag: &str) -> Result<[u32; 3], LoadError> {
    Ok([
        u32::try_from(ext[1] - ext[0] + 1).map_err(|_| LoadError::Parse(format!("{tag} extent overflow")))?,
        u32::try_from(ext[3] - ext[2] + 1).map_err(|_| LoadError::Parse(format!("{tag} extent overflow")))?,
        u32::try_from(ext[5] - ext[4] + 1).map_err(|_| LoadError::Parse(format!("{tag} extent overflow")))?,
    ])
}

fn grid_counts(dims: [u32; 3], tag: &str) -> Result<(usize, usize), LoadError> {
    let n_pts = (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|n| n.checked_mul(dims[2] as usize))
        .ok_or_else(|| LoadError::Parse(format!("{tag} point count overflows")))?;
    if n_pts == 0 || n_pts > MAX_VOXELS {
        return Err(LoadError::Parse(format!("{tag} point count {n_pts} exceeds limit {MAX_VOXELS}")));
    }
    let n_cells = ((dims[0].saturating_sub(1)).max(1) as usize)
        .saturating_mul((dims[1].saturating_sub(1)).max(1) as usize)
        .saturating_mul((dims[2].saturating_sub(1)).max(1) as usize);
    Ok((n_pts, n_cells))
}

fn sample_indices(n: usize, step: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..n).step_by(step).collect();
    if out.last().copied() != Some(n - 1) {
        out.push(n - 1);
    }
    out
}

fn build_structured_grid_scene(
    stem: &str,
    format_name: &str,
    dims: [u32; 3],
    points: &[[f64; 3]],
    scalars: Vec<ScalarArray>,
    provenance_line: String,
) -> Result<Scene, LoadError> {
    let d = [dims[0] as usize, dims[1] as usize, dims[2] as usize];
    if d.contains(&0) {
        return Err(LoadError::Parse(format!("{format_name}: zero grid dimension {dims:?}")));
    }
    let mut bounds = Aabb::EMPTY;
    for &p in points {
        if p.iter().all(|c| c.is_finite()) {
            bounds.grow(p);
        }
    }
    let origin = if !bounds.is_empty() { bounds.center().to_array() } else { [0.0; 3] };
    let positions_all: Vec<[f32; 3]> =
        points.iter().map(|p| std::array::from_fn(|a| (p[a] - origin[a]) as f32)).collect();

    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), format_name.into());
    scene.metadata.insert("dimensions".into(), format!("{}x{}x{}", dims[0], dims[1], dims[2]));
    scene.provenance.push(provenance_line);

    let pt_idx = |i: usize, j: usize, k: usize| -> usize { i + d[0] * (j + d[1] * k) };
    let cx = d[0].saturating_sub(1).max(1);
    let cy = d[1].saturating_sub(1).max(1);
    let cz = d[2].saturating_sub(1).max(1);
    let cell_idx = |i: usize, j: usize, k: usize| -> usize { i + cx * (j + cy * k) };

    let deg_axes = d.iter().filter(|&&n| n < 2).count();
    if deg_axes == 0 {
        // 3D grid: detect lattice handedness so outer normals point outward and tetrahedra have positive Jacobians.
        let mut vol_sum = 0.0f64;
        for s in 0..4usize {
            let i = ((d[0] - 1) * (2 * s + 1) / 8).min(d[0] - 2);
            let j = ((d[1] - 1) * (2 * s + 1) / 8).min(d[1] - 2);
            let k = ((d[2] - 1) * (2 * s + 1) / 8).min(d[2] - 2);
            let p0 = glam::DVec3::from_array(points[pt_idx(i, j, k)]);
            let dx = glam::DVec3::from_array(points[pt_idx(i + 1, j, k)]) - p0;
            let dy = glam::DVec3::from_array(points[pt_idx(i, j + 1, k)]) - p0;
            let dz = glam::DVec3::from_array(points[pt_idx(i, j, k + 1)]) - p0;
            vol_sum += dx.dot(dy.cross(dz));
        }
        let flip_handed = vol_sum < 0.0;

        let faces: [(usize, usize, usize, usize, bool); 6] = [
            (0, 1, 2, 0, true),
            (0, 1, 2, d[2] - 1, false),
            (0, 2, 1, 0, false),
            (0, 2, 1, d[1] - 1, true),
            (1, 2, 0, 0, true),
            (1, 2, 0, d[0] - 1, false),
        ];

        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut src_pt_ids = Vec::new();
        let mut src_cell_ids = Vec::new();

        for (au, av, af, fixed_val, base_flip) in faces {
            let flip = base_flip ^ flip_handed;
            let su = (d[au] - 1).div_ceil(MAX_STRUCTURED_FACE_DIV).max(1);
            let sv = (d[av] - 1).div_ceil(MAX_STRUCTURED_FACE_DIV).max(1);
            let us = sample_indices(d[au], su);
            let vs = sample_indices(d[av], sv);
            let (mu, mv) = (us.len(), vs.len());
            let vbase = positions.len() as u32;
            for &v in &vs {
                for &u in &us {
                    let mut p = [0usize; 3];
                    p[au] = u;
                    p[av] = v;
                    p[af] = fixed_val;
                    let pid = pt_idx(p[0], p[1], p[2]);
                    positions.push(positions_all[pid]);
                    src_pt_ids.push(pid);
                }
            }
            let cell_fixed = if fixed_val == 0 { 0 } else { d[af] - 2 };
            for (bj, &vj) in vs.iter().enumerate().take(mv - 1) {
                for (bi, &ui) in us.iter().enumerate().take(mu - 1) {
                    let a = vbase + (bi + mu * bj) as u32;
                    let b = a + 1;
                    let c = b + mu as u32;
                    let dd = c - 1;
                    if flip {
                        indices.extend_from_slice(&[a, dd, c, a, c, b]);
                    } else {
                        indices.extend_from_slice(&[a, b, c, a, c, dd]);
                    }
                    let mut cp = [0usize; 3];
                    cp[au] = ui.min(d[au] - 2);
                    cp[av] = vj.min(d[av] - 2);
                    cp[af] = cell_fixed;
                    let cid = cell_idx(cp[0], cp[1], cp[2]);
                    src_cell_ids.push(cid);
                    src_cell_ids.push(cid);
                }
            }
        }

        let normals = compute_smooth_normals(&positions, &indices);
        let mesh_scalars = gather_mesh_scalars(&scalars, points.len(), cx * cy * cz, &src_pt_ids, &src_cell_ids);
        scene.add_mesh(
            MeshData {
                name: stem.into(),
                origin,
                positions,
                normals: Some(normals),
                indices,
                scalars: mesh_scalars,
                ..Default::default()
            },
            None,
        );

        let n_hex = (d[0] - 1).saturating_mul(d[1] - 1).saturating_mul(d[2] - 1);
        if n_hex > 0 && n_hex <= MAX_STRUCTURED_HEXES {
            let mut volume = VolumeMesh { name: stem.into(), origin, positions: positions_all, ..Default::default() };
            let mut source_cells = Vec::with_capacity(n_hex * 6);
            for k in 0..d[2] - 1 {
                for j in 0..d[1] - 1 {
                    for i in 0..d[0] - 1 {
                        let c0 = pt_idx(i, j, k) as u32;
                        let c1 = pt_idx(i + 1, j, k) as u32;
                        let c2 = pt_idx(i + 1, j + 1, k) as u32;
                        let c3 = pt_idx(i, j + 1, k) as u32;
                        let c4 = pt_idx(i, j, k + 1) as u32;
                        let c5 = pt_idx(i + 1, j, k + 1) as u32;
                        let c6 = pt_idx(i + 1, j + 1, k + 1) as u32;
                        let c7 = pt_idx(i, j + 1, k + 1) as u32;
                        let corners = if flip_handed {
                            [c4, c5, c6, c7, c0, c1, c2, c3]
                        } else {
                            [c0, c1, c2, c3, c4, c5, c6, c7]
                        };
                        if let Some(count) = volume.add_cell(12, &corners) {
                            source_cells.extend(std::iter::repeat_n(cell_idx(i, j, k), count));
                        }
                    }
                }
            }
            if !volume.is_empty() {
                for arr in scalars {
                    let comps = arr.components.max(1) as usize;
                    match arr.location {
                        ScalarLocation::Point if arr.values.len() == points.len() * comps => {
                            volume.scalars.push(arr);
                        }
                        ScalarLocation::Cell if arr.values.len() == cx * cy * cz * comps => {
                            let mut expanded = Vec::with_capacity(source_cells.len() * comps);
                            for &cid in &source_cells {
                                let base = cid * comps;
                                expanded.extend_from_slice(&arr.values[base..base + comps]);
                            }
                            volume.scalars.push(ScalarArray { values: expanded, ..arr });
                        }
                        _ => {}
                    }
                }
                scene.add_volume(volume);
            }
        }
    } else if deg_axes == 1 {
        // 2D sheet: single surface mesh over the two non-degenerate axes.
        let active: Vec<usize> = (0..3).filter(|&a| d[a] >= 2).collect();
        let (au, av) = (active[0], active[1]);
        let (nu, nv) = (d[au], d[av]);
        let mut positions = Vec::with_capacity(nu * nv);
        let mut src_pt_ids = Vec::with_capacity(nu * nv);
        for v in 0..nv {
            for u in 0..nu {
                let mut p = [0usize; 3];
                p[au] = u;
                p[av] = v;
                let pid = pt_idx(p[0], p[1], p[2]);
                positions.push(positions_all[pid]);
                src_pt_ids.push(pid);
            }
        }
        let mut indices = Vec::with_capacity((nu - 1) * (nv - 1) * 6);
        let mut src_cell_ids = Vec::with_capacity((nu - 1) * (nv - 1) * 2);
        for bj in 0..nv - 1 {
            for bi in 0..nu - 1 {
                let a = (bi + nu * bj) as u32;
                let b = a + 1;
                let c = b + nu as u32;
                let dd = c - 1;
                indices.extend_from_slice(&[a, b, c, a, c, dd]);
                let mut cp = [0usize; 3];
                cp[au] = bi;
                cp[av] = bj;
                let cid = cell_idx(cp[0], cp[1], cp[2]);
                src_cell_ids.push(cid);
                src_cell_ids.push(cid);
            }
        }
        let normals = compute_smooth_normals(&positions, &indices);
        let mesh_scalars = gather_mesh_scalars(&scalars, points.len(), cx * cy * cz, &src_pt_ids, &src_cell_ids);
        scene.add_mesh(
            MeshData {
                name: stem.into(),
                origin,
                positions,
                normals: Some(normals),
                indices,
                scalars: mesh_scalars,
                ..Default::default()
            },
            None,
        );
    } else {
        return Err(LoadError::Parse(format!("{format_name}: grid dimensions {dims:?} have fewer than 2 active axes")));
    }

    scene.touch();
    Ok(scene)
}

fn gather_mesh_scalars(
    scalars: &[ScalarArray],
    n_pts: usize,
    n_cells: usize,
    src_pt_ids: &[usize],
    src_cell_ids: &[usize],
) -> Vec<ScalarArray> {
    let mut out = Vec::new();
    for arr in scalars {
        let comps = arr.components.max(1) as usize;
        match arr.location {
            ScalarLocation::Point if arr.values.len() == n_pts * comps => {
                let mut vals = Vec::with_capacity(src_pt_ids.len() * comps);
                for &pid in src_pt_ids {
                    let base = pid * comps;
                    vals.extend_from_slice(&arr.values[base..base + comps]);
                }
                out.push(ScalarArray { values: vals, ..arr.clone() });
            }
            ScalarLocation::Cell if arr.values.len() == n_cells * comps => {
                let mut vals = Vec::with_capacity(src_cell_ids.len() * comps);
                for &cid in src_cell_ids {
                    let base = cid * comps;
                    vals.extend_from_slice(&arr.values[base..base + comps]);
                }
                out.push(ScalarArray { values: vals, ..arr.clone() });
            }
            _ => {}
        }
    }
    out
}

pub(crate) fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![glam::Vec3::ZERO; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < positions.len() && b < positions.len() && c < positions.len() {
            let p0 = glam::Vec3::from_array(positions[a]);
            let p1 = glam::Vec3::from_array(positions[b]);
            let p2 = glam::Vec3::from_array(positions[c]);
            let n = (p1 - p0).cross(p2 - p0);
            acc[a] += n;
            acc[b] += n;
            acc[c] += n;
        }
    }
    acc.into_iter()
        .map(|n| {
            let len = n.length();
            if len > 1e-12 { (n / len).to_array() } else { [0.0, 0.0, 1.0] }
        })
        .collect()
}
