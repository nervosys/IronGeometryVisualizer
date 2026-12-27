//! Native point-cloud readers for:
//! - `.pts` (ASCII Leica/general PTS with optional point-count header, `x y z [intensity [r g b]]`)
//! - `.ptx` (Leica Cyclone ASCII multi-scan PTX with 4x4 registration transform, intensity, and optional RGB)
//! - `.las` / `.laz` (ASPRS LAS 1.0–1.4 binary lidar point clouds, point formats 0–10, scale/offset, intensity,
//!   classification, and 16-bit RGB; `.laz` is LASzip-compressed and decompressed chunk-parallel by the `laz` crate)

use glam::{DMat4, DVec3};
use igv_scene::{Aabb, LoadError, PointData, ScalarArray, ScalarLocation, Scene, srgb_to_linear};
use std::path::Path;

pub(crate) const MAX_POINTS: usize = 50_000_000;

pub(crate) fn is_pts_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("pts"))
}

pub(crate) fn is_ptx_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ptx"))
}

pub(crate) fn is_las_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("las") || e.eq_ignore_ascii_case("laz"))
}

pub(crate) fn is_pts_hint(hint: &str) -> bool {
    hint.trim().trim_start_matches('.').eq_ignore_ascii_case("pts")
}

pub(crate) fn is_ptx_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("ptx") || h.eq_ignore_ascii_case("leicacycloneptx")
}

pub(crate) fn is_las_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("las") || h.eq_ignore_ascii_case("laz")
}

pub(crate) fn looks_like_las(bytes: &[u8]) -> bool {
    bytes.len() >= 227 && &bytes[0..4] == b"LASF"
}

fn srgb3_to_linear_rgba(r: f32, g: f32, b: f32) -> [f32; 4] {
    [
        srgb_to_linear(f64::from(r.clamp(0.0, 1.0))) as f32,
        srgb_to_linear(f64::from(g.clamp(0.0, 1.0))) as f32,
        srgb_to_linear(f64::from(b.clamp(0.0, 1.0))) as f32,
        1.0,
    ]
}

pub(crate) fn build_point_cloud_scene(
    stem: &str,
    format_name: &str,
    world_pts: &[[f64; 3]],
    colors_srgb: Option<Vec<[f32; 3]>>,
    mut extra_scalars: Vec<ScalarArray>,
    up: Option<&str>,
    provenance_line: String,
) -> Result<Scene, LoadError> {
    if world_pts.is_empty() {
        return Err(LoadError::Parse(format!("{format_name}: file contains no points")));
    }
    let mut bounds = Aabb::EMPTY;
    for &p in world_pts {
        if p.iter().all(|c| c.is_finite()) {
            bounds.grow(p);
        }
    }
    let origin = if !bounds.is_empty() { bounds.center().to_array() } else { [0.0; 3] };
    let positions: Vec<[f32; 3]> =
        world_pts.iter().map(|p| std::array::from_fn(|a| (p[a] - origin[a]) as f32)).collect();

    let mut colors_linear = None;
    let mut scalars = Vec::new();
    // Put Intensity / primary scientific scalar first so `-s` colormaps by Intensity/height by default (matching F3D),
    // while `PointData::colors` carries true linear RGB for default viewing and `NormalizedColor` supports `-y -2`.
    scalars.append(&mut extra_scalars);
    if let Some(rgb) = colors_srgb
        && rgb.len() == world_pts.len()
    {
        colors_linear = Some(rgb.iter().map(|&[r, g, b]| srgb3_to_linear_rgba(r, g, b)).collect());
        let mut flat = Vec::with_capacity(rgb.len() * 3);
        for [r, g, b] in rgb {
            flat.extend_from_slice(&[r, g, b]);
        }
        scalars.push(ScalarArray {
            name: "NormalizedColor".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: flat,
            units: None,
        });
    }

    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), format_name.into());
    if let Some(u) = up {
        scene.metadata.insert("up".into(), u.into());
    }
    scene.provenance.push(provenance_line);
    scene.add_points(PointData {
        name: stem.into(),
        origin,
        positions,
        colors: colors_linear,
        normals: None,
        scalars,
        sweeps: Vec::new(),
    });
    scene.touch();
    Ok(scene)
}

/// Load a `.pts` ASCII point cloud (optional leading count line, then `x y z [intensity [r g b]]`).
pub(crate) fn load_pts(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in PTS file", path.display())))?;
    let mut world_pts: Vec<[f64; 3]> = Vec::new();
    let mut intensities: Vec<f32> = Vec::new();
    let mut rgb_raw: Vec<[f32; 3]> = Vec::new();
    let mut saw_first_data = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let toks: Vec<&str> =
            line.split(|c: char| c.is_ascii_whitespace() || c == ',').filter(|s| !s.is_empty()).collect();
        if !saw_first_data && toks.len() == 1 && toks[0].parse::<usize>().is_ok() {
            // Standard PTS leading point-count header line.
            saw_first_data = true;
            continue;
        }
        if toks.len() < 3 {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (toks[0].parse::<f64>(), toks[1].parse::<f64>(), toks[2].parse::<f64>()) else {
            if !saw_first_data {
                continue;
            }
            return Err(LoadError::Parse(format!("{}: malformed PTS coordinate line '{line}'", path.display())));
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            continue;
        }
        saw_first_data = true;
        if world_pts.len() >= MAX_POINTS {
            return Err(LoadError::Parse(format!("{}: PTS point count exceeds limit {MAX_POINTS}", path.display())));
        }
        world_pts.push([x, y, z]);
        if toks.len() >= 4
            && let Ok(inten) = toks[3].parse::<f32>()
            && inten.is_finite()
        {
            intensities.push(inten);
        }
        // PTS stores either `x y z r g b` (6 cols) or `x y z intensity r g b` (7+ cols).
        let rgb_start = if toks.len() >= 7 {
            Some(4)
        } else if toks.len() == 6 {
            Some(3)
        } else {
            None
        };
        if let Some(s) = rgb_start
            && let (Ok(r), Ok(g), Ok(b)) =
                (toks[s].parse::<f32>(), toks[s + 1].parse::<f32>(), toks[s + 2].parse::<f32>())
            && r.is_finite()
            && g.is_finite()
            && b.is_finite()
        {
            rgb_raw.push([r, g, b]);
        }
    }

    let colors_srgb = if rgb_raw.len() == world_pts.len() && !rgb_raw.is_empty() {
        let peak = rgb_raw.iter().flat_map(|c| c.iter().copied()).fold(0.0f32, f32::max);
        let scale = if peak > 1.0 { 1.0 / 255.0 } else { 1.0 };
        Some(rgb_raw.into_iter().map(|[r, g, b]| [r * scale, g * scale, b * scale]).collect())
    } else {
        None
    };

    let mut scalars = Vec::new();
    if intensities.len() == world_pts.len() && !intensities.is_empty() {
        scalars.push(ScalarArray {
            name: "Intensity".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: intensities,
            units: None,
        });
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("pts");
    let provenance = match forced {
        Some(h) => format!("loaded {} as PTS (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as PTS ({} points)", path.display(), world_pts.len()),
    };
    build_point_cloud_scene(stem, "PTS", &world_pts, colors_srgb, scalars, None, provenance)
}

/// Load a Leica Cyclone ASCII `.ptx` point cloud (one or more gridded scans with 4x4 registration transforms).
pub(crate) fn load_ptx(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in PTX file", path.display())))?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty()).peekable();

    let mut world_pts: Vec<[f64; 3]> = Vec::new();
    let mut intensities: Vec<f32> = Vec::new();
    let mut rgb_raw: Vec<[f32; 3]> = Vec::new();
    let mut scan_count = 0usize;

    while lines.peek().is_some() {
        let cols: usize = lines
            .next()
            .ok_or_else(|| LoadError::Parse("unexpected EOF in PTX header".into()))?
            .parse()
            .map_err(|_| LoadError::Parse(format!("{}: invalid PTX column count", path.display())))?;
        let rows: usize = lines
            .next()
            .ok_or_else(|| LoadError::Parse("unexpected EOF in PTX header".into()))?
            .parse()
            .map_err(|_| LoadError::Parse(format!("{}: invalid PTX row count", path.display())))?;
        let n_scan = cols.checked_mul(rows).ok_or_else(|| LoadError::Parse("PTX scan size overflows".into()))?;
        if n_scan == 0 || world_pts.len().saturating_add(n_scan) > MAX_POINTS {
            return Err(LoadError::Parse(format!("{}: PTX point count exceeds limit {MAX_POINTS}", path.display())));
        }
        // Skip scanner origin (1 line) and 3 orientation axes (3 lines).
        for _ in 0..4 {
            if lines.next().is_none() {
                return Err(LoadError::Parse(format!("{}: truncated PTX scanner pose header", path.display())));
            }
        }
        // Read 4x4 transformation matrix (4 lines of 4 floats; PTX stores row vectors multiplied on the left, i.e.
        // rows are the basis + translation in row 3 -> column-major `DMat4::from_cols_array`).
        let mut m = [0.0f64; 16];
        for r in 0..4 {
            let row_line = lines
                .next()
                .ok_or_else(|| LoadError::Parse(format!("{}: truncated PTX 4x4 transform", path.display())))?;
            let vals: Vec<f64> = row_line
                .split_ascii_whitespace()
                .map(|t| t.parse::<f64>().map_err(|_| LoadError::Parse(format!("invalid PTX matrix entry '{t}'"))))
                .collect::<Result<Vec<_>, _>>()?;
            if vals.len() != 4 || vals.iter().any(|v| !v.is_finite()) {
                return Err(LoadError::Parse(format!("{}: malformed PTX 4x4 transform row", path.display())));
            }
            m[r * 4..r * 4 + 4].copy_from_slice(&vals);
        }
        let xform = DMat4::from_cols_array(&m);
        scan_count += 1;

        for _ in 0..n_scan {
            let Some(pt_line) = lines.next() else {
                return Err(LoadError::Parse(format!("{}: truncated PTX scan point data", path.display())));
            };
            let toks: Vec<&str> = pt_line.split_ascii_whitespace().collect();
            if toks.len() < 3 {
                continue;
            }
            let (Ok(x), Ok(y), Ok(z)) = (toks[0].parse::<f64>(), toks[1].parse::<f64>(), toks[2].parse::<f64>()) else {
                continue;
            };
            let inten = toks.get(3).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
            // PTX marks missing grid returns as (0, 0, 0) with 0 intensity.
            if x == 0.0 && y == 0.0 && z == 0.0 && inten == 0.0 {
                continue;
            }
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                continue;
            }
            let wp = xform.transform_point3(DVec3::new(x, y, z));
            world_pts.push(wp.to_array());
            intensities.push(if inten.is_finite() { inten } else { 0.0 });
            if toks.len() >= 7
                && let (Ok(r), Ok(g), Ok(b)) = (toks[4].parse::<f32>(), toks[5].parse::<f32>(), toks[6].parse::<f32>())
                && r.is_finite()
                && g.is_finite()
                && b.is_finite()
            {
                rgb_raw.push([r, g, b]);
            }
        }
    }

    let colors_srgb = if rgb_raw.len() == world_pts.len() && !rgb_raw.is_empty() {
        let peak = rgb_raw.iter().flat_map(|c| c.iter().copied()).fold(0.0f32, f32::max);
        let scale = if peak > 1.0 { 1.0 / 255.0 } else { 1.0 };
        Some(rgb_raw.into_iter().map(|[r, g, b]| [r * scale, g * scale, b * scale]).collect())
    } else {
        None
    };

    let mut scalars = Vec::new();
    if intensities.len() == world_pts.len() && !intensities.is_empty() {
        scalars.push(ScalarArray {
            name: "Intensity".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: intensities,
            units: None,
        });
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("ptx");
    let provenance = match forced {
        Some(h) => format!("loaded {} as Leica Cyclone PTX (forced by --force-reader={h})", path.display()),
        None => {
            format!("loaded {} as Leica Cyclone PTX ({} points, {scan_count} scan(s))", path.display(), world_pts.len())
        }
    };
    build_point_cloud_scene(stem, "Leica Cyclone PTX", &world_pts, colors_srgb, scalars, Some("+z"), provenance)
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32_le(b: &[u8], off: usize) -> Option<i32> {
    let s = b.get(off..off + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off + 8)?;
    Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_f64_le(b: &[u8], off: usize) -> Option<f64> {
    let s = b.get(off..off + 8)?;
    Some(f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// Byte offset of `(R, G, B)` u16 channels inside a LAS point record for point data format IDs `0..=10`.
fn las_rgb_offset(fmt: u8) -> Option<usize> {
    match fmt {
        2 => Some(20),
        3 | 5 => Some(28),
        7 | 8 | 10 => Some(30),
        _ => None,
    }
}

/// Byte offset of the f64 GPS time inside a LAS point record.
fn las_gps_offset(fmt: u8) -> Option<usize> {
    match fmt {
        1 | 3 | 4 | 5 => Some(20),
        6..=10 => Some(22),
        _ => None,
    }
}

/// Byte offset of classification byte inside a LAS point record.
fn las_class_offset(fmt: u8) -> usize {
    if fmt >= 6 { 16 } else { 15 }
}

/// The LASzip VLR (user id `laszip encoded`, record 22204) among the header's variable-length records.
fn laszip_vlr(bytes: &[u8], header_size: usize, count: usize) -> Option<laz::LazVlr> {
    let mut at = header_size;
    for _ in 0..count.min(65_535) {
        let head = bytes.get(at..at.checked_add(54)?)?;
        let user = head[2..18].split(|&b| b == 0).next().unwrap_or(&[]);
        let record = u16::from_le_bytes([head[18], head[19]]);
        let len = u16::from_le_bytes([head[20], head[21]]) as usize;
        let data = bytes.get(at + 54..(at + 54).checked_add(len)?)?;
        if user == laz::LazVlr::USER_ID.as_bytes() && record == laz::LazVlr::RECORD_ID {
            return laz::LazVlr::read_from(data).ok();
        }
        at += 54 + len;
    }
    None
}

/// Decompress a `.laz` file's point records into `count * rec_len` raw LAS records. Chunks are decompressed in
/// parallel when the file has a chunk table (every LASzip writer since 2.x adds one); otherwise sequentially.
fn decompress_laz(
    path: &Path,
    bytes: &[u8],
    vlr: laz::LazVlr,
    offset_to_points: usize,
    count: usize,
    rec_len: usize,
) -> Result<Vec<u8>, LoadError> {
    let bad =
        |e: &dyn std::fmt::Display| LoadError::Parse(format!("{}: LAZ decompression failed: {e}", path.display()));
    if vlr.items_size() as usize != rec_len {
        return Err(LoadError::Parse(format!(
            "{}: LAZ items are {} bytes but the header says {rec_len}",
            path.display(),
            vlr.items_size()
        )));
    }
    let len = count.checked_mul(rec_len).ok_or_else(|| LoadError::Parse("LAZ point data size overflows".into()))?;
    let mut out = vec![0u8; len];
    let at = |p: usize| {
        let mut c = std::io::Cursor::new(bytes);
        c.set_position(p as u64);
        c
    };
    match laz::ParLasZipDecompressor::new(at(offset_to_points), vlr.clone()) {
        Ok(mut d) => d.decompress_many(&mut out).map_err(|e| bad(&e))?,
        Err(_) => {
            let mut d = laz::LasZipDecompressor::new(at(offset_to_points), vlr).map_err(|e| bad(&e))?;
            d.decompress_many(&mut out).map_err(|e| bad(&e))?;
        }
    }
    Ok(out)
}

/// Load an ASPRS LAS 1.0–1.4 lidar point cloud (`.las`, or LASzip-compressed `.laz`).
pub(crate) fn load_las(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if bytes.len() < 227 || &bytes[0..4] != b"LASF" {
        return Err(LoadError::Parse(format!("{}: missing 'LASF' header", path.display())));
    }
    let ver_maj = bytes[24];
    let ver_min = bytes[25];
    let header_size = read_u16_le(bytes, 94).unwrap_or(0) as usize;
    let offset_to_points = read_u32_le(bytes, 96).unwrap_or(0) as usize;
    let raw_fmt = bytes[104];
    // LASzip sets bit 7 of the point format (bit 6 on some older writers).
    let compressed = raw_fmt & 0xC0 != 0;
    let pt_fmt = raw_fmt & 0x3F;
    let rec_len = read_u16_le(bytes, 105).unwrap_or(0) as usize;
    let legacy_count = read_u32_le(bytes, 107).unwrap_or(0) as u64;
    let pt_count_u64 = if ver_maj >= 1 && ver_min >= 4 && header_size >= 375 && bytes.len() >= 255 {
        let ext = read_u64_le(bytes, 247).unwrap_or(0);
        if ext > 0 { ext } else { legacy_count }
    } else {
        legacy_count
    };
    let pt_count = usize::try_from(pt_count_u64)
        .map_err(|_| LoadError::Parse(format!("{}: LAS point count overflows", path.display())))?;
    if pt_count == 0 || pt_count > MAX_POINTS {
        return Err(LoadError::Parse(format!(
            "{}: LAS point count {pt_count} out of range 1..={MAX_POINTS}",
            path.display()
        )));
    }
    if rec_len < 16 {
        return Err(LoadError::Parse(format!("{}: invalid LAS record length {rec_len}", path.display())));
    }
    let data_bytes = pt_count
        .checked_mul(rec_len)
        .ok_or_else(|| LoadError::Parse("LAS point record byte length overflows".into()))?;
    let data_end = offset_to_points
        .checked_add(data_bytes)
        .ok_or_else(|| LoadError::Parse("LAS point data offset overflows".into()))?;
    if offset_to_points < 227 || offset_to_points >= bytes.len() || (!compressed && data_end > bytes.len()) {
        return Err(LoadError::Parse(format!(
            "{}: truncated LAS point data (need bytes {offset_to_points}..{data_end}, file is {})",
            path.display(),
            bytes.len()
        )));
    }
    let decompressed;
    let records: &[u8] = if compressed {
        let nvlr = read_u32_le(bytes, 100).unwrap_or(0) as usize;
        let vlr = laszip_vlr(bytes, header_size, nvlr)
            .ok_or_else(|| LoadError::Parse(format!("{}: compressed LAS without a LASzip VLR", path.display())))?;
        decompressed = decompress_laz(path, bytes, vlr, offset_to_points, pt_count, rec_len)?;
        &decompressed
    } else {
        &bytes[offset_to_points..data_end]
    };

    let scale = [
        read_f64_le(bytes, 131).unwrap_or(1.0),
        read_f64_le(bytes, 139).unwrap_or(1.0),
        read_f64_le(bytes, 147).unwrap_or(1.0),
    ];
    let offset = [
        read_f64_le(bytes, 155).unwrap_or(0.0),
        read_f64_le(bytes, 163).unwrap_or(0.0),
        read_f64_le(bytes, 171).unwrap_or(0.0),
    ];
    if scale.iter().chain(offset.iter()).any(|v| !v.is_finite()) {
        return Err(LoadError::Parse(format!("{}: non-finite LAS scale/offset", path.display())));
    }

    let rgb_off = las_rgb_offset(pt_fmt).filter(|&o| o + 6 <= rec_len);
    let cls_off = las_class_offset(pt_fmt);
    let gps_off = las_gps_offset(pt_fmt).filter(|&o| o + 8 <= rec_len);

    let mut gps = Vec::with_capacity(if gps_off.is_some() { pt_count } else { 0 });
    let mut world_pts = Vec::with_capacity(pt_count);
    let mut intensities = Vec::with_capacity(pt_count);
    let mut classifications = Vec::with_capacity(pt_count);
    let mut raw_rgb: Vec<[u16; 3]> = if rgb_off.is_some() { Vec::with_capacity(pt_count) } else { Vec::new() };

    for rec in records.chunks_exact(rec_len) {
        let xi = read_i32_le(rec, 0).unwrap_or(0);
        let yi = read_i32_le(rec, 4).unwrap_or(0);
        let zi = read_i32_le(rec, 8).unwrap_or(0);
        world_pts.push([
            f64::from(xi) * scale[0] + offset[0],
            f64::from(yi) * scale[1] + offset[1],
            f64::from(zi) * scale[2] + offset[2],
        ]);
        intensities.push(f32::from(read_u16_le(rec, 12).unwrap_or(0)));
        let cls = rec.get(cls_off).copied().unwrap_or(0);
        classifications.push(f32::from(if pt_fmt < 6 { cls & 0x1F } else { cls }));
        if let Some(o) = gps_off {
            gps.push(read_f64_le(rec, o).unwrap_or(0.0));
        }
        if let Some(ro) = rgb_off {
            raw_rgb.push([
                read_u16_le(rec, ro).unwrap_or(0),
                read_u16_le(rec, ro + 2).unwrap_or(0),
                read_u16_le(rec, ro + 4).unwrap_or(0),
            ]);
        }
    }

    // LAS spec stores RGB as 16-bit (0..65535), though some exporters write 8-bit values (0..255).
    let colors_srgb = if !raw_rgb.is_empty() {
        let peak = raw_rgb.iter().flat_map(|c| c.iter().copied()).max().unwrap_or(0);
        if peak > 0 {
            let denom = if peak > 255 { 65535.0f32 } else { 255.0f32 };
            Some(
                raw_rgb
                    .into_iter()
                    .map(|[r, g, b]| [f32::from(r) / denom, f32::from(g) / denom, f32::from(b) / denom])
                    .collect(),
            )
        } else {
            None
        }
    } else {
        None
    };

    let mut scalars = vec![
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
            values: classifications,
            units: None,
        },
    ];

    // GPS times are around 1e5 to 1e9 s, where f32 steps are up to a minute: keep seconds since the first return.
    let (t0, t1) = gps
        .iter()
        .filter(|t| t.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &t| (lo.min(t), hi.max(t)));
    let timed = t1 > t0;
    if timed {
        scalars.push(ScalarArray {
            name: "GpsTime".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: gps.iter().map(|&t| if t.is_finite() { (t - t0) as f32 } else { f32::NAN }).collect(),
            units: Some("s".into()),
        });
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("las");
    let kind = if compressed { "LAZ" } else { "LAS" };
    let provenance = match forced {
        Some(h) => format!("loaded {} as {kind} {ver_maj}.{ver_min} (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as {kind} {ver_maj}.{ver_min} (fmt {pt_fmt}, {pt_count} points)", path.display()),
    };
    let mut scene = build_point_cloud_scene(stem, kind, &world_pts, colors_srgb, scalars, Some("+z"), provenance)?;
    if timed {
        // Bit 0 of the global encoding: adjusted standard GPS time (minus 1e9 s) rather than seconds of the GPS week.
        let clock = if read_u16_le(bytes, 6).unwrap_or(0) & 1 == 1 { "adjusted standard" } else { "week" };
        scene.metadata.insert("gps_time_start".into(), format!("{t0:.6}"));
        scene.metadata.insert("gps_time_kind".into(), clock.into());
    }
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A LAS 1.2 header (227 bytes) for `n` point-format-2 records (26 bytes: XYZ, intensity, flags, class,
    /// angle, user data, source id, RGB) at `offset`, with `nvlr` VLRs.
    fn las12_header(n: usize, fmt: u8, offset: usize, nvlr: u32) -> Vec<u8> {
        let mut h = vec![0u8; 227];
        h[0..4].copy_from_slice(b"LASF");
        h[24] = 1;
        h[25] = 2;
        h[94..96].copy_from_slice(&227u16.to_le_bytes());
        h[96..100].copy_from_slice(&(offset as u32).to_le_bytes());
        h[100..104].copy_from_slice(&nvlr.to_le_bytes());
        h[104] = fmt;
        h[105..107].copy_from_slice(&26u16.to_le_bytes());
        h[107..111].copy_from_slice(&(n as u32).to_le_bytes());
        for (i, v) in [0.01f64, 0.01, 0.001, 500_000.0, 4_000_000.0, 100.0].iter().enumerate() {
            h[131 + 8 * i..139 + 8 * i].copy_from_slice(&v.to_le_bytes());
        }
        h
    }

    /// Compressing a LAS file with LASzip and loading the `.laz` gives exactly the points of the `.las`. Enough
    /// points for several 50 000-point chunks, so the chunk-parallel path is used.
    #[test]
    fn laz_round_trip_matches_las() {
        let n = 120_000usize;
        let mut recs = vec![0u8; n * 26];
        for (i, r) in recs.as_chunks_mut::<26>().0.iter_mut().enumerate() {
            let i32v = |k: usize| ((i * k) % 100_003) as i32 - 50_000;
            r[0..4].copy_from_slice(&i32v(7).to_le_bytes());
            r[4..8].copy_from_slice(&i32v(13).to_le_bytes());
            r[8..12].copy_from_slice(&i32v(3).to_le_bytes());
            r[12..14].copy_from_slice(&((i % 4096) as u16).to_le_bytes());
            r[15] = (i % 7) as u8;
            for c in 0..3 {
                r[20 + 2 * c..22 + 2 * c].copy_from_slice(&(((i * (c + 3)) % 65_536) as u16).to_le_bytes());
            }
        }
        let mut las = las12_header(n, 2, 227, 0);
        las.extend_from_slice(&recs);

        let items = laz::LazItemRecordBuilder::default_for_point_format_id(2, 0).unwrap();
        let vlr = laz::LazVlr::from_laz_items(items);
        let mut vlr_data = Vec::new();
        vlr.write_to(&mut vlr_data).unwrap();
        let offset = 227 + 54 + vlr_data.len();
        let mut file = las12_header(n, 2 | 0x80, offset, 1);
        let mut vh = vec![0u8; 54];
        vh[2..2 + laz::LazVlr::USER_ID.len()].copy_from_slice(laz::LazVlr::USER_ID.as_bytes());
        vh[18..20].copy_from_slice(&laz::LazVlr::RECORD_ID.to_le_bytes());
        vh[20..22].copy_from_slice(&(vlr_data.len() as u16).to_le_bytes());
        file.extend_from_slice(&vh);
        file.extend_from_slice(&vlr_data);
        let mut cur = std::io::Cursor::new(file);
        cur.set_position(offset as u64);
        let mut comp = laz::LasZipCompressor::new(&mut cur, vlr).unwrap();
        comp.compress_many(&recs).unwrap();
        comp.done().unwrap();
        drop(comp);
        let laz_bytes = cur.into_inner();
        assert!(laz_bytes.len() < las.len(), "LAZ should be smaller");

        let a = load_las(Path::new("t.las"), &las, None).unwrap();
        let b = load_las(Path::new("t.laz"), &laz_bytes, None).unwrap();
        let (pa, pb) = (&a.points[0], &b.points[0]);
        assert_eq!(pa.positions.len(), n);
        assert_eq!(pa.origin, pb.origin);
        assert_eq!(pa.positions, pb.positions);
        assert_eq!(pa.colors, pb.colors);
        assert_eq!(pa.scalars, pb.scalars);
    }

    /// GPS times keep sub-millisecond steps although adjusted standard time is far beyond f32 precision.
    #[test]
    fn las_gps_time_is_relative_to_the_first_return() {
        for (fmt, len, at) in [(1u8, 28usize, 20usize), (6, 30, 22)] {
            let mut f = las12_header(3, fmt, 227, 0);
            f[105..107].copy_from_slice(&(len as u16).to_le_bytes());
            f[6] = 1;
            for t in [300_000_000.002_f64, 300_000_000.0, 300_000_000.001_5] {
                let mut r = vec![0u8; len];
                r[at..at + 8].copy_from_slice(&t.to_le_bytes());
                f.extend_from_slice(&r);
            }
            let s = load_las(Path::new("t.las"), &f, None).unwrap();
            let g = s.points[0].scalars.iter().find(|s| s.name == "GpsTime").unwrap();
            for (v, want) in g.values.iter().zip([0.002, 0.0, 0.0015]) {
                assert!((v - want).abs() < 1e-6, "format {fmt}: {v} vs {want}");
            }
            assert_eq!(s.metadata["gps_time_start"], "300000000.000000");
            assert_eq!(s.metadata["gps_time_kind"], "adjusted standard");
        }
    }

    /// A compressed header with no LASzip VLR, or a truncated stream, is an error, not a panic.
    #[test]
    fn broken_laz_is_an_error() {
        let mut f = las12_header(10, 2 | 0x80, 227, 0);
        f.extend_from_slice(&[0u8; 64]);
        assert!(load_las(Path::new("t.laz"), &f, None).is_err());
        let items = laz::LazItemRecordBuilder::default_for_point_format_id(2, 0).unwrap();
        let mut vlr_data = Vec::new();
        laz::LazVlr::from_laz_items(items).write_to(&mut vlr_data).unwrap();
        let offset = 227 + 54 + vlr_data.len();
        let mut g = las12_header(1000, 2 | 0x80, offset, 1);
        let mut vh = vec![0u8; 54];
        vh[2..16].copy_from_slice(b"laszip encoded");
        vh[18..20].copy_from_slice(&22204u16.to_le_bytes());
        vh[20..22].copy_from_slice(&(vlr_data.len() as u16).to_le_bytes());
        g.extend_from_slice(&vh);
        g.extend_from_slice(&vlr_data);
        g.extend_from_slice(&[7u8; 40]);
        assert!(load_las(Path::new("t.laz"), &g, None).is_err());
    }
}
