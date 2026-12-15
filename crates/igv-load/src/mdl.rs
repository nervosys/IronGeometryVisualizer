//! Native Quake 1 MDL (`IDPO` v6, `.mdl`) reader with skin palette decoding, `QuakeMDL.skin_index` reader option,
//! seam UV splitting, and frame-based vertex animation (`MorphBinding` + `AnimationClip`).

use crate::vti::compute_smooth_normals;
use igv_scene::{
    Aabb, AnimationChannel, AnimationClip, ChannelPath, Interpolation, LoadError, MeshData, MorphBinding, MorphTarget,
    PbrMaterial, Scene, SceneNode, Texture,
};
use std::path::Path;

const MAX_SKINS: usize = 1024;
const MAX_SKIN_DIM: usize = 4096;
const MAX_VERTS: usize = 65_536;
const MAX_TRIS: usize = 131_072;
const MAX_FRAMES: usize = 4096;

/// Standard Quake 1 256-entry RGB color palette (`palette.lmp`, fixed format specification for `IDPO` v6 `.mdl`).
const QUAKE_PALETTE: [[u8; 3]; 256] = [
    [0, 0, 0],
    [15, 15, 15],
    [31, 31, 31],
    [47, 47, 47],
    [63, 63, 63],
    [75, 75, 75],
    [91, 91, 91],
    [107, 107, 107],
    [123, 123, 123],
    [139, 139, 139],
    [155, 155, 155],
    [171, 171, 171],
    [187, 187, 187],
    [203, 203, 203],
    [219, 219, 219],
    [235, 235, 235],
    [15, 11, 7],
    [23, 15, 11],
    [31, 23, 11],
    [39, 27, 15],
    [47, 35, 19],
    [55, 43, 23],
    [63, 47, 23],
    [75, 55, 27],
    [83, 59, 27],
    [91, 67, 31],
    [99, 75, 31],
    [107, 83, 31],
    [115, 87, 31],
    [123, 95, 35],
    [131, 103, 35],
    [143, 111, 35],
    [11, 11, 15],
    [19, 19, 27],
    [27, 27, 39],
    [39, 39, 51],
    [47, 47, 63],
    [55, 55, 75],
    [63, 63, 87],
    [71, 71, 103],
    [79, 79, 115],
    [91, 91, 127],
    [99, 99, 139],
    [107, 107, 151],
    [115, 115, 163],
    [123, 123, 175],
    [131, 131, 187],
    [139, 139, 203],
    [0, 0, 0],
    [7, 7, 0],
    [11, 11, 0],
    [19, 19, 0],
    [27, 27, 0],
    [35, 35, 0],
    [43, 43, 7],
    [47, 47, 7],
    [55, 55, 7],
    [63, 63, 7],
    [71, 71, 7],
    [75, 75, 11],
    [83, 83, 11],
    [91, 91, 11],
    [99, 99, 11],
    [107, 107, 15],
    [7, 0, 0],
    [15, 0, 0],
    [23, 0, 0],
    [31, 0, 0],
    [39, 0, 0],
    [47, 0, 0],
    [55, 0, 0],
    [63, 0, 0],
    [71, 0, 0],
    [79, 0, 0],
    [87, 0, 0],
    [95, 0, 0],
    [103, 0, 0],
    [111, 0, 0],
    [119, 0, 0],
    [127, 0, 0],
    [19, 19, 0],
    [27, 27, 0],
    [35, 35, 0],
    [47, 43, 0],
    [55, 47, 0],
    [67, 55, 0],
    [75, 59, 7],
    [87, 67, 7],
    [95, 71, 7],
    [107, 75, 11],
    [119, 83, 15],
    [131, 87, 19],
    [139, 91, 19],
    [151, 95, 27],
    [163, 99, 31],
    [175, 103, 35],
    [35, 19, 7],
    [47, 23, 11],
    [59, 31, 15],
    [75, 35, 19],
    [87, 43, 23],
    [99, 47, 31],
    [115, 55, 35],
    [127, 59, 43],
    [143, 67, 51],
    [159, 79, 51],
    [175, 99, 47],
    [191, 119, 47],
    [207, 143, 43],
    [223, 171, 39],
    [239, 203, 31],
    [255, 243, 27],
    [11, 7, 0],
    [27, 19, 0],
    [43, 35, 15],
    [55, 43, 19],
    [71, 51, 27],
    [83, 55, 35],
    [99, 63, 43],
    [111, 71, 51],
    [127, 83, 63],
    [139, 95, 71],
    [155, 107, 83],
    [167, 123, 95],
    [183, 135, 107],
    [195, 147, 123],
    [211, 163, 139],
    [227, 179, 151],
    [171, 139, 163],
    [159, 127, 151],
    [147, 115, 135],
    [139, 103, 123],
    [127, 91, 111],
    [119, 83, 99],
    [107, 75, 87],
    [95, 63, 75],
    [87, 55, 67],
    [75, 47, 55],
    [67, 39, 47],
    [55, 31, 35],
    [43, 23, 27],
    [35, 19, 19],
    [23, 11, 11],
    [15, 7, 7],
    [187, 115, 159],
    [175, 107, 143],
    [163, 95, 131],
    [151, 87, 119],
    [139, 79, 107],
    [127, 75, 95],
    [115, 67, 83],
    [107, 59, 75],
    [95, 51, 63],
    [83, 43, 55],
    [71, 35, 43],
    [59, 31, 35],
    [47, 23, 27],
    [35, 19, 19],
    [23, 11, 11],
    [15, 7, 7],
    [219, 195, 187],
    [203, 179, 167],
    [191, 163, 155],
    [175, 151, 139],
    [163, 135, 123],
    [151, 123, 111],
    [135, 111, 95],
    [123, 99, 83],
    [107, 87, 71],
    [95, 75, 59],
    [83, 63, 51],
    [67, 51, 39],
    [55, 43, 31],
    [39, 31, 23],
    [27, 19, 15],
    [15, 11, 7],
    [111, 131, 123],
    [103, 123, 111],
    [95, 115, 103],
    [87, 107, 95],
    [79, 99, 87],
    [71, 91, 79],
    [63, 83, 71],
    [55, 75, 63],
    [47, 67, 55],
    [43, 59, 47],
    [35, 51, 39],
    [31, 43, 31],
    [23, 35, 23],
    [15, 27, 19],
    [11, 19, 11],
    [7, 11, 7],
    [255, 243, 27],
    [239, 223, 23],
    [219, 203, 19],
    [203, 183, 15],
    [187, 167, 15],
    [171, 151, 11],
    [155, 131, 7],
    [139, 115, 7],
    [123, 99, 7],
    [107, 83, 0],
    [91, 71, 0],
    [75, 55, 0],
    [59, 43, 0],
    [43, 31, 0],
    [27, 15, 0],
    [11, 7, 0],
    [0, 0, 255],
    [11, 11, 239],
    [19, 19, 223],
    [27, 27, 207],
    [35, 35, 191],
    [43, 43, 175],
    [47, 47, 159],
    [47, 47, 143],
    [47, 47, 127],
    [47, 47, 111],
    [47, 47, 95],
    [43, 43, 79],
    [35, 35, 63],
    [27, 27, 47],
    [19, 19, 31],
    [11, 11, 15],
    [43, 0, 0],
    [59, 0, 0],
    [75, 7, 0],
    [95, 7, 0],
    [111, 15, 0],
    [127, 23, 7],
    [147, 31, 7],
    [163, 39, 11],
    [183, 51, 15],
    [195, 75, 27],
    [207, 99, 43],
    [219, 127, 59],
    [227, 151, 79],
    [231, 171, 95],
    [239, 191, 119],
    [247, 211, 139],
    [167, 123, 59],
    [183, 155, 55],
    [199, 195, 55],
    [231, 227, 87],
    [127, 191, 255],
    [171, 231, 255],
    [215, 255, 255],
    [103, 0, 0],
    [139, 0, 0],
    [179, 0, 0],
    [215, 0, 0],
    [255, 0, 0],
    [255, 243, 147],
    [255, 247, 199],
    [255, 255, 255],
    [159, 91, 83],
];

pub(crate) fn is_mdl_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("mdl"))
}

pub(crate) fn is_mdl_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("mdl") || h.eq_ignore_ascii_case("quakemdl")
}

pub(crate) fn looks_like_mdl(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[0..4] == b"IDPO" && i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) == 6
}

fn read_i32(b: &[u8], off: &mut usize) -> Result<i32, LoadError> {
    let s = b.get(*off..*off + 4).ok_or_else(|| LoadError::Parse("truncated Quake MDL data".into()))?;
    *off += 4;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32(b: &[u8], off: &mut usize) -> Result<f32, LoadError> {
    let s = b.get(*off..*off + 4).ok_or_else(|| LoadError::Parse("truncated Quake MDL data".into()))?;
    *off += 4;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

struct MdlFrame {
    name: String,
    /// Unpacked object-space vertex positions (`num_verts`).
    verts: Vec<[f32; 3]>,
}

struct MdlClipSpec {
    name: String,
    frame_indices: Vec<usize>,
    times: Vec<f64>,
}

fn animation_group_prefix(frame_name: &str) -> String {
    let trimmed = frame_name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
    if trimmed.is_empty() { frame_name.to_string() } else { trimmed.to_string() }
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>, skin_index: usize) -> Result<Scene, LoadError> {
    if bytes.len() < 84 || &bytes[0..4] != b"IDPO" {
        return Err(LoadError::Parse(format!("{}: missing Quake MDL 'IDPO' header", path.display())));
    }
    let mut off = 4usize;
    let version = read_i32(bytes, &mut off)?;
    if version != 6 {
        return Err(LoadError::UnsupportedFormat(format!(
            "{}: unsupported Quake MDL version {version} (expected 6)",
            path.display()
        )));
    }
    let scale = [read_f32(bytes, &mut off)?, read_f32(bytes, &mut off)?, read_f32(bytes, &mut off)?];
    let translate = [read_f32(bytes, &mut off)?, read_f32(bytes, &mut off)?, read_f32(bytes, &mut off)?];
    let _bounding_radius = read_f32(bytes, &mut off)?;
    let _eye_pos = [read_f32(bytes, &mut off)?, read_f32(bytes, &mut off)?, read_f32(bytes, &mut off)?];
    let num_skins = read_i32(bytes, &mut off)?;
    let skin_w = read_i32(bytes, &mut off)?;
    let skin_h = read_i32(bytes, &mut off)?;
    let num_verts = read_i32(bytes, &mut off)?;
    let num_tris = read_i32(bytes, &mut off)?;
    let num_frames = read_i32(bytes, &mut off)?;
    let _sync_type = read_i32(bytes, &mut off)?;
    let _flags = read_i32(bytes, &mut off)?;
    let _size = read_f32(bytes, &mut off)?;

    if !(1..=MAX_SKINS as i32).contains(&num_skins)
        || !(1..=MAX_SKIN_DIM as i32).contains(&skin_w)
        || !(1..=MAX_SKIN_DIM as i32).contains(&skin_h)
        || !(3..=MAX_VERTS as i32).contains(&num_verts)
        || !(1..=MAX_TRIS as i32).contains(&num_tris)
        || !(1..=MAX_FRAMES as i32).contains(&num_frames)
    {
        return Err(LoadError::Parse(format!(
            "{}: Quake MDL header counts out of range (skins={num_skins}, {skin_w}x{skin_h}, verts={num_verts}, tris={num_tris}, frames={num_frames})",
            path.display()
        )));
    }
    if scale.iter().chain(translate.iter()).any(|v| !v.is_finite()) {
        return Err(LoadError::Parse(format!("{}: non-finite Quake MDL transform", path.display())));
    }

    let (num_skins, skin_w, skin_h, num_verts, num_tris, num_frames) = (
        num_skins as usize,
        skin_w as usize,
        skin_h as usize,
        num_verts as usize,
        num_tris as usize,
        num_frames as usize,
    );
    let skin_bytes = skin_w.checked_mul(skin_h).ok_or_else(|| LoadError::Parse("MDL skin size overflows".into()))?;

    // 1. Parse skins and keep the selected skin (fallback to 0 with a provenance note if out of bounds).
    let (chosen_skin_idx, skin_warning) = if skin_index < num_skins {
        (skin_index, None)
    } else {
        (0usize, Some(format!("QuakeMDL.skin_index={skin_index} out of range for {num_skins} skin(s); using skin 0")))
    };
    let mut selected_skin: Option<&[u8]> = None;
    for si in 0..num_skins {
        let group = read_i32(bytes, &mut off)?;
        if group == 0 {
            let end = off.checked_add(skin_bytes).ok_or_else(|| LoadError::Parse("MDL skin offset overflow".into()))?;
            let slice = bytes.get(off..end).ok_or_else(|| LoadError::Parse("truncated Quake MDL skin".into()))?;
            if si == chosen_skin_idx {
                selected_skin = Some(slice);
            }
            off = end;
        } else {
            let nb = read_i32(bytes, &mut off)?;
            if !(1..=MAX_SKINS as i32).contains(&nb) {
                return Err(LoadError::Parse(format!("invalid Quake MDL group skin count {nb}")));
            }
            let nb = nb as usize;
            let times_bytes = nb.checked_mul(4).ok_or_else(|| LoadError::Parse("MDL skin time overflow".into()))?;
            off = off.checked_add(times_bytes).ok_or_else(|| LoadError::Parse("MDL offset overflow".into()))?;
            if off > bytes.len() {
                return Err(LoadError::Parse("truncated Quake MDL group skin times".into()));
            }
            for gi in 0..nb {
                let end = off
                    .checked_add(skin_bytes)
                    .ok_or_else(|| LoadError::Parse("MDL group skin offset overflow".into()))?;
                let slice =
                    bytes.get(off..end).ok_or_else(|| LoadError::Parse("truncated Quake MDL group skin".into()))?;
                if si == chosen_skin_idx && gi == 0 {
                    selected_skin = Some(slice);
                }
                off = end;
            }
        }
    }

    // 2. Texture coordinates (onseam, s, t).
    let mut texcoords = Vec::with_capacity(num_verts);
    for _ in 0..num_verts {
        let onseam = read_i32(bytes, &mut off)?;
        let s = read_i32(bytes, &mut off)?;
        let t = read_i32(bytes, &mut off)?;
        texcoords.push((onseam != 0, s as f32, t as f32));
    }

    // 3. Triangles (facesfront, [v0, v1, v2]). Quake 1 winds clockwise; reverse to [v0, v2, v1] for outward CCW.
    let mut tris = Vec::with_capacity(num_tris);
    for _ in 0..num_tris {
        let facesfront = read_i32(bytes, &mut off)? != 0;
        let v0 = read_i32(bytes, &mut off)?;
        let v1 = read_i32(bytes, &mut off)?;
        let v2 = read_i32(bytes, &mut off)?;
        if v0 < 0
            || v1 < 0
            || v2 < 0
            || v0 as usize >= num_verts
            || v1 as usize >= num_verts
            || v2 as usize >= num_verts
        {
            return Err(LoadError::Parse(format!("{}: Quake MDL triangle vertex index out of bounds", path.display())));
        }
        tris.push((facesfront, [v0 as usize, v2 as usize, v1 as usize]));
    }

    // 4. Frames (simple & group).
    let mut all_frames: Vec<MdlFrame> = Vec::new();
    let mut clip_specs: Vec<MdlClipSpec> = Vec::new();
    let read_simple_frame = |off: &mut usize| -> Result<MdlFrame, LoadError> {
        // bboxmin (4B) + bboxmax (4B) + name (16B) + verts (4B * num_verts).
        let hdr_end = off.checked_add(24).ok_or_else(|| LoadError::Parse("MDL frame offset overflow".into()))?;
        let hdr =
            bytes.get(*off..hdr_end).ok_or_else(|| LoadError::Parse("truncated Quake MDL frame header".into()))?;
        let name_raw = &hdr[8..24];
        let nul = name_raw.iter().position(|&b| b == 0).unwrap_or(16);
        let name = String::from_utf8_lossy(&name_raw[..nul]).trim().to_string();
        *off = hdr_end;

        let vbytes = num_verts.checked_mul(4).ok_or_else(|| LoadError::Parse("MDL vertex byte overflow".into()))?;
        let vend = off.checked_add(vbytes).ok_or_else(|| LoadError::Parse("MDL frame vertex overflow".into()))?;
        let vslice =
            bytes.get(*off..vend).ok_or_else(|| LoadError::Parse("truncated Quake MDL frame vertices".into()))?;
        *off = vend;

        let mut verts = Vec::with_capacity(num_verts);
        for c in vslice.as_chunks::<4>().0 {
            verts.push([
                f32::from(c[0]) * scale[0] + translate[0],
                f32::from(c[1]) * scale[1] + translate[1],
                f32::from(c[2]) * scale[2] + translate[2],
            ]);
        }
        Ok(MdlFrame { name, verts })
    };

    // Collect simple frames grouped by alphabetic prefix, and each group frame as its own clip.
    let mut pending_prefix: Option<String> = None;
    let mut pending_indices: Vec<usize> = Vec::new();
    let flush_simple_group =
        |pending_prefix: &mut Option<String>, pending_indices: &mut Vec<usize>, clip_specs: &mut Vec<MdlClipSpec>| {
            if let Some(name) = pending_prefix.take()
                && !pending_indices.is_empty()
            {
                let times: Vec<f64> = (0..pending_indices.len()).map(|i| i as f64 * 0.1).collect();
                clip_specs.push(MdlClipSpec { name, frame_indices: std::mem::take(pending_indices), times });
            }
        };

    for fi in 0..num_frames {
        let ftype = read_i32(bytes, &mut off)?;
        if ftype == 0 {
            let f = read_simple_frame(&mut off)?;
            let prefix = animation_group_prefix(&f.name);
            let global_idx = all_frames.len();
            all_frames.push(f);
            if pending_prefix.as_deref() != Some(prefix.as_str()) {
                flush_simple_group(&mut pending_prefix, &mut pending_indices, &mut clip_specs);
                pending_prefix = Some(if prefix.is_empty() { format!("frame_{fi}") } else { prefix });
            }
            pending_indices.push(global_idx);
        } else {
            flush_simple_group(&mut pending_prefix, &mut pending_indices, &mut clip_specs);
            let nb = read_i32(bytes, &mut off)?;
            if !(1..=MAX_FRAMES as i32).contains(&nb) {
                return Err(LoadError::Parse(format!("invalid Quake MDL group frame count {nb}")));
            }
            let nb = nb as usize;
            // Group bboxmin (4B) + bboxmax (4B)
            off = off.checked_add(8).ok_or_else(|| LoadError::Parse("MDL group bbox overflow".into()))?;
            if off > bytes.len() {
                return Err(LoadError::Parse("truncated Quake MDL group frame bbox".into()));
            }
            let mut raw_times = Vec::with_capacity(nb);
            for _ in 0..nb {
                raw_times.push(f64::from(read_f32(bytes, &mut off)?));
            }
            let mut indices = Vec::with_capacity(nb);
            let mut gname = String::new();
            for _ in 0..nb {
                let f = read_simple_frame(&mut off)?;
                if gname.is_empty() {
                    gname = animation_group_prefix(&f.name);
                }
                indices.push(all_frames.len());
                all_frames.push(f);
                if all_frames.len() > MAX_FRAMES {
                    return Err(LoadError::Parse("Quake MDL total frame count exceeds limit".into()));
                }
            }
            // Build strictly non-decreasing timestamps starting at 0.0 from group intervals.
            let mut times = Vec::with_capacity(nb);
            let mut cur = 0.0f64;
            for (k, &rt) in raw_times.iter().enumerate() {
                if k == 0 {
                    times.push(0.0);
                } else {
                    let prev_raw = raw_times[k - 1];
                    let dt = if rt.is_finite() && prev_raw.is_finite() && rt > prev_raw {
                        rt - prev_raw
                    } else if rt.is_finite() && rt > 0.0 {
                        rt
                    } else {
                        0.1
                    };
                    cur += dt;
                    times.push(cur);
                }
            }
            clip_specs.push(MdlClipSpec {
                name: if gname.is_empty() { format!("group_{fi}") } else { gname },
                frame_indices: indices,
                times,
            });
        }
    }
    flush_simple_group(&mut pending_prefix, &mut pending_indices, &mut clip_specs);

    if all_frames.is_empty() {
        return Err(LoadError::Parse(format!("{}: Quake MDL contains no frames", path.display())));
    }

    // Center mesh around Frame 0 bounding box center.
    let mut bounds = Aabb::EMPTY;
    for &p in &all_frames[0].verts {
        bounds.grow([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
    }
    let origin = if !bounds.is_empty() { bounds.center().to_array() } else { [0.0; 3] };

    let corner_count = num_tris * 3;
    let indices: Vec<u32> = (0..corner_count as u32).collect();
    let sw = skin_w as f32;
    let sh = skin_h as f32;
    let mut uvs = Vec::with_capacity(corner_count);
    for &(facesfront, tri) in &tris {
        for &vi in &tri {
            let (onseam, mut s, t) = texcoords[vi];
            if onseam && !facesfront {
                s += 0.5 * sw;
            }
            uvs.push([(s + 0.5) / sw, (t + 0.5) / sh]);
        }
    }

    let build_frame_geom = |frame: &MdlFrame| -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        // Compute welded smooth normals per shared vertex index first so seam-duplicated vertices stay smooth.
        let welded_pos: Vec<[f32; 3]> = frame
            .verts
            .iter()
            .map(|p| {
                [
                    (f64::from(p[0]) - origin[0]) as f32,
                    (f64::from(p[1]) - origin[1]) as f32,
                    (f64::from(p[2]) - origin[2]) as f32,
                ]
            })
            .collect();
        let welded_idx: Vec<u32> = tris.iter().flat_map(|(_, t)| t.iter().map(|&v| v as u32)).collect();
        let welded_nrm = compute_smooth_normals(&welded_pos, &welded_idx);
        let mut pos = Vec::with_capacity(corner_count);
        let mut nrm = Vec::with_capacity(corner_count);
        for &(_, tri) in &tris {
            for &vi in &tri {
                pos.push(welded_pos[vi]);
                nrm.push(welded_nrm[vi]);
            }
        }
        (pos, nrm)
    };

    let (base_positions, base_normals) = build_frame_geom(&all_frames[0]);

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("mdl");
    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), "QuakeMDL".into());
    scene.metadata.insert("up".into(), "+z".into());
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as QuakeMDL (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as QuakeMDL ({num_verts} verts, {num_tris} tris, {} frame(s), {num_skins} skin(s))",
            path.display(),
            all_frames.len()
        ),
    });
    if let Some(w) = skin_warning {
        scene.provenance.push(format!("warning: {w}"));
    }

    // Decode selected skin via Quake 1 256-color palette into sRGB RGBA8 texture.
    let mat_idx = if let Some(raw_skin) = selected_skin {
        let mut rgba8 = Vec::with_capacity(skin_bytes * 4);
        for &idx in raw_skin {
            let [r, g, b] = QUAKE_PALETTE[idx as usize];
            rgba8.extend_from_slice(&[r, g, b, 255]);
        }
        scene.textures.push(Texture {
            name: format!("{stem}_skin_{chosen_skin_idx}"),
            width: skin_w as u32,
            height: skin_h as u32,
            srgb: true,
            rgba8,
        });
        scene.materials.push(PbrMaterial {
            name: format!("{stem}_mat"),
            base_color: [1.0; 4],
            base_color_texture: Some(0),
            roughness: 1.0,
            metallic: 0.0,
            ior: 1.0,
            ..Default::default()
        });
        Some(0)
    } else {
        None
    };

    scene.add_mesh(
        MeshData {
            name: stem.into(),
            origin,
            positions: base_positions.clone(),
            normals: Some(base_normals.clone()),
            uvs: Some(uvs),
            indices,
            ..Default::default()
        },
        mat_idx,
    );

    // Multi-frame models attach morph targets + linear Weights animation clips matching F3D's SINGLE animation model.
    if all_frames.len() > 1 {
        let num_targets = all_frames.len() - 1;
        let mut targets = Vec::with_capacity(num_targets);
        for frame in &all_frames[1..] {
            let (fpos, fnrm) = build_frame_geom(frame);
            let p_deltas: Vec<[f32; 3]> =
                fpos.iter().zip(&base_positions).map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]).collect();
            let n_deltas: Vec<[f32; 3]> =
                fnrm.iter().zip(&base_normals).map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]).collect();
            targets.push(MorphTarget { positions: p_deltas, normals: Some(n_deltas) });
        }

        scene.nodes.push(SceneNode { name: stem.into(), instances: vec![0], ..Default::default() });
        scene.morphs.push(MorphBinding {
            mesh: 0,
            node: 0,
            base_positions,
            base_normals: Some(base_normals),
            targets,
            default_weights: vec![0.0; num_targets],
        });

        for spec in clip_specs {
            let mut values = Vec::with_capacity(spec.frame_indices.len() * num_targets);
            for &fi in &spec.frame_indices {
                let start = values.len();
                values.resize(start + num_targets, 0.0);
                if fi > 0 && fi - 1 < num_targets {
                    values[start + (fi - 1)] = 1.0;
                }
            }
            let duration = spec.times.last().copied().unwrap_or(0.0);
            scene.animations.push(AnimationClip {
                name: spec.name,
                duration,
                channels: vec![AnimationChannel {
                    node: 0,
                    path: ChannelPath::Weights,
                    interpolation: Interpolation::Linear,
                    times: spec.times,
                    values,
                }],
            });
        }
    }

    scene.touch();
    Ok(scene)
}
