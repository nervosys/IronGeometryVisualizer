//! Compressed Gaussian-splat containers beyond the 3DGS `.ply`, `.splat` and `.spz` files the converter reads:
//!
//! * plain 3DGS `.ply` as trainers write it, much faster than through the converter;
//! * PlayCanvas / SuperSplat compressed `.ply` (`packed_position`, 256-splat chunks, optional SH);
//! * PlayCanvas SOG, versions 1 to 3: a `.sog` archive, an unpacked `meta.json` beside its WebP images, or a chunked
//!   scene (`lod-meta.json`), of which the most detailed level is read;
//! * mkkellogg `.ksplat`, compression levels 0 to 2;
//! * glTF `KHR_gaussian_splatting` primitives, instanced by their nodes.
//!
//! The quantisations follow the reference decoders (PlayCanvas engine, GaussianSplats3D) and the Khronos
//! specification. Splats are written into [`SplatData`]: linear scales, `(w, x, y, z)` rotations, display colour.

use std::collections::HashMap;
use std::path::Path;

use glam::{DMat4, DQuat, DVec3};
use igc_formats::Format;
use igv_scene::{Geometry, Instance, Scene, SplatData};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::{LoadError, gltf_extra, map_io, slpk};

const C0: f32 = 0.282_094_79;
const MAX_SPLATS: usize = 100_000_000;
const KHR: &str = "KHR_gaussian_splatting";

fn ext_is(path: &Path, want: &str) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(want))
}

fn hint_is(hint: &str, want: &str) -> bool {
    hint.trim().trim_start_matches('.').eq_ignore_ascii_case(want)
}

/// Decoder of one container; the path locates files stored beside it.
type Parse = fn(&Path, &[u8]) -> Result<SplatData, String>;

/// Load `path` when it is one of this module's containers; `None` hands it on to the other readers.
pub(crate) fn try_load(path: &Path, forced: Option<&str>) -> Option<Result<Scene, LoadError>> {
    let want = |ext: &str| match forced {
        Some(h) => hint_is(h, ext),
        None => ext_is(path, ext),
    };
    let head = |n: u64| -> Vec<u8> {
        use std::io::Read;
        let mut v = Vec::new();
        if let Ok(f) = std::fs::File::open(path) {
            let _ = f.take(n).read_to_end(&mut v);
        }
        v
    };
    let find = |h: &[u8], s: &str| h.windows(s.len()).any(|w| w == s.as_bytes());
    let (kind, parse): (&str, Parse) = if want("ksplat") {
        ("ksplat", |_, b| ksplat(b))
    } else if want("sog") {
        ("SOG", |_, b| sog_archive(b))
    } else if want("ply") && find(&head(4096), "packed_position") {
        ("compressed PLY splats", |_, b| compressed_ply(b))
    } else if want("ply") && plain_layout(&head(1 << 16)).is_some() {
        ("3DGS PLY", |_, b| plain_ply(b))
    } else if want("json") && {
        let h = head(1 << 20);
        find(&h, "\"means\"") && find(&h, "\"quats\"") && find(&h, "\"sh0\"")
    } {
        ("SOG", sog_folder)
    } else if want("json") && {
        let h = head(1 << 16);
        find(&h, "\"lodLevels\"") && find(&h, "\"filenames\"")
    } {
        ("chunked SOG", sog_chunks)
    } else {
        return None;
    };
    // SAFETY: the file is only read; a program that shortens it meanwhile can end this one, as with every mapped file.
    let bytes = match std::fs::File::open(path).and_then(|f| unsafe { memmap2::Mmap::map(&f) }) {
        Ok(b) => b,
        Err(e) => return Some(Err(map_io(&e, path))),
    };
    Some(parse(path, &bytes).map_err(|e| LoadError::Parse(format!("{}: {e}", path.display()))).map(|mut d| {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("splats");
        d.name = stem.into();
        let mut s = Scene::new(stem);
        s.metadata.insert("format".into(), kind.into());
        s.provenance.push(format!(
            "loaded {} as {kind} ({} splats, SH degree {})",
            path.display(),
            d.positions.len(),
            d.sh_degree
        ));
        s.add_splats(d);
        s
    }))
}

/// One decoded splat; `sh` is filled by the caller.
struct One {
    pos: [f32; 3],
    scale: [f32; 3],
    /// (w, x, y, z).
    rot: [f32; 4],
    color: [f32; 3],
    opacity: f32,
}

/// Decode `n` splats in parallel. `one` returns a splat and writes its higher SH coefficients as RGB triples.
fn collect(n: usize, degree: u32, one: impl Fn(usize, &mut [f32]) -> One + Sync) -> SplatData {
    let per = 3 * ((degree + 1) * (degree + 1) - 1) as usize;
    let mut sh = vec![0.0f32; n * per];
    let fix = |i: usize, sh: &mut [f32]| {
        let mut o = one(i, sh);
        let len = o.rot.iter().map(|v| v * v).sum::<f32>().sqrt();
        o.rot = if len.is_finite() && len > 1e-12 { o.rot.map(|v| v / len) } else { [1.0, 0.0, 0.0, 0.0] };
        // A non-finite splat would poison sorting and bounds: make it invisible.
        if !o.pos.iter().chain(&o.scale).chain(&o.color).all(|v| v.is_finite()) || !o.opacity.is_finite() {
            o = One { pos: [0.0; 3], scale: [0.0; 3], rot: [1.0, 0.0, 0.0, 0.0], color: [0.0; 3], opacity: 0.0 };
        }
        for v in sh.iter_mut().filter(|v| !v.is_finite()) {
            *v = 0.0;
        }
        o.opacity = o.opacity.clamp(0.0, 1.0);
        o
    };
    let all: Vec<One> = if per == 0 {
        (0..n).into_par_iter().with_min_len(4096).map(|i| fix(i, &mut [])).collect()
    } else {
        sh.par_chunks_mut(per).with_min_len(1024).enumerate().map(|(i, s)| fix(i, s)).collect()
    };
    SplatData {
        name: String::new(),
        origin: [0.0; 3],
        positions: all.iter().map(|o| o.pos).collect(),
        scales: all.iter().map(|o| o.scale).collect(),
        rotations: all.iter().map(|o| o.rot).collect(),
        opacities: all.iter().map(|o| o.opacity).collect(),
        colors: all.iter().map(|o| o.color).collect(),
        sh_degree: degree,
        sh_rest: sh,
    }
}

fn unorm(v: u32, bits: u32) -> f32 {
    let t = (1u32 << bits) - 1;
    (v & t) as f32 / t as f32
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

/// Degree whose coefficients per channel number `n`.
fn degree_for(n: usize) -> Option<u32> {
    match n {
        0 => Some(0),
        3 => Some(1),
        8 => Some(2),
        15 => Some(3),
        _ => None,
    }
}

/// Rebuild a quaternion from its three smaller components; `largest` says which one was dropped. Component order
/// is the reference decoder's (x, y, z, w); the result is (w, x, y, z).
fn smallest_three(largest: u32, a: f32, b: f32, c: f32) -> [f32; 4] {
    let m = (1.0 - (a * a + b * b + c * c)).max(0.0).sqrt();
    let [x, y, z, w] = match largest {
        0 => [a, b, c, m],
        1 => [m, b, c, a],
        2 => [b, m, c, a],
        _ => [b, c, m, a],
    };
    [w, x, y, z]
}

fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// Where a plain 3DGS `.ply` keeps its values.
struct PlainLayout {
    data: usize,
    count: usize,
    /// Bytes per splat.
    stride: usize,
    /// Column of x, y, z, scale_0..2, rot_0..3, opacity, f_dc_0..2.
    cols: [usize; 14],
    /// The opacity is stored as it is (`opacity_linear`), not as its logit.
    linear: bool,
    /// Column of `f_rest_0`; the others follow it.
    rest: usize,
    degree: u32,
}

/// The layout of a binary little-endian 3DGS `.ply` made of floats alone, as every trainer writes it. Any other goes to
/// the converter's general reader, which is much slower on files of this size.
fn plain_layout(head: &[u8]) -> Option<PlainLayout> {
    let end = head.windows(11).position(|w| w == b"end_header\n")? + 11;
    let mut lines = std::str::from_utf8(&head[..end]).ok()?.lines().map(str::trim_end);
    if lines.next()? != "ply" || lines.next()? != "format binary_little_endian 1.0" {
        return None;
    }
    let (mut count, mut names) = (None, Vec::new());
    for l in lines {
        match l.split(' ').collect::<Vec<_>>()[..] {
            ["comment" | "obj_info", ..] | ["end_header"] => {}
            ["element", "vertex", n] if count.is_none() => count = Some(n.parse::<usize>().ok()?),
            ["property", "float" | "float32", name] if count.is_some() => names.push(name),
            _ => return None,
        }
    }
    let col = |n: &str| names.iter().position(|x| *x == n);
    let mut cols = [0; 14];
    let wanted = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
    let linear = col("opacity_linear").is_some();
    let opacity = if linear { "opacity_linear" } else { "opacity" };
    for (c, n) in cols.iter_mut().zip(wanted.into_iter().chain([opacity, "f_dc_0", "f_dc_1", "f_dc_2"])) {
        *c = col(n)?;
    }
    let rest = names.iter().filter(|n| n.starts_with("f_rest_")).count();
    let degree = degree_for(rest / 3).filter(|_| rest % 3 == 0)?;
    let first = if rest > 0 { col("f_rest_0")? } else { 0 };
    if (0..rest).any(|k| names.get(first + k).is_none_or(|n| *n != format!("f_rest_{k}"))) {
        return None;
    }
    Some(PlainLayout { data: end, count: count?, stride: names.len() * 4, cols, linear, rest: first, degree })
}

fn plain_ply(bytes: &[u8]) -> Result<SplatData, String> {
    let l = plain_layout(&bytes[..bytes.len().min(1 << 16)]).ok_or("unexpected header")?;
    let need = l.count.checked_mul(l.stride).ok_or("bad splat count")?;
    let data = bytes[l.data..].get(..need).ok_or_else(|| format!("the file ends before its {} splats do", l.count))?;
    if l.count > MAX_SPLATS {
        return Err(format!("{} splats is over the limit of {MAX_SPLATS}", l.count));
    }
    let at = |i: usize, col: usize| f32_at(data, i * l.stride + col * 4);
    // Centre the scene, as the converter's path does.
    let none = ([f32::MAX; 3], [f32::MIN; 3]);
    let grow = |r: ([f32; 3], [f32; 3]), a: [f32; 3], b: [f32; 3]| {
        (std::array::from_fn(|k| r.0[k].min(a[k])), std::array::from_fn(|k| r.1[k].max(b[k])))
    };
    let (lo, hi) = (0..l.count)
        .into_par_iter()
        .with_min_len(4096)
        .map(|i| std::array::from_fn(|k| at(i, l.cols[k])))
        .filter(|p: &[f32; 3]| p.iter().all(|v| v.is_finite()))
        .fold(|| none, |r, p| grow(r, p, p))
        .reduce(|| none, |a, b| grow(a, b.0, b.1));
    let origin: [f64; 3] =
        if lo[0] <= hi[0] { std::array::from_fn(|k| (f64::from(lo[k]) + f64::from(hi[k])) * 0.5) } else { [0.0; 3] };
    let per = ((l.degree + 1) * (l.degree + 1) - 1) as usize;
    let mut d = collect(l.count, l.degree, |i, sh| {
        // Stored channel by channel; the scene wants RGB triples.
        for (k, v) in sh.iter_mut().enumerate() {
            *v = at(i, l.rest + (k % 3) * per + k / 3);
        }
        let c = |k: usize| at(i, l.cols[k]);
        let scale = std::array::from_fn(|k| c(3 + k).exp().min(1e12));
        let (opacity, scale) =
            if l.linear { crate::splats::flat_topped(c(10), scale) } else { (1.0 / (1.0 + (-c(10)).exp()), scale) };
        One {
            pos: std::array::from_fn(|k| (f64::from(c(k)) - origin[k]) as f32),
            scale,
            rot: std::array::from_fn(|k| c(6 + k)),
            opacity,
            color: std::array::from_fn(|k| 0.5 + C0 * c(11 + k)),
        }
    });
    d.origin = origin;
    Ok(d)
}

fn compressed_ply(bytes: &[u8]) -> Result<SplatData, String> {
    let end = b"end_header\n";
    let at = bytes.windows(end.len()).take(64 * 1024).position(|w| w == end).ok_or("PLY header has no end")?;
    let header = std::str::from_utf8(&bytes[..at]).map_err(|_| "PLY header is not text")?;
    let mut elements: Vec<(String, usize, Vec<String>)> = Vec::new();
    for l in header.lines() {
        let t: Vec<&str> = l.split_ascii_whitespace().collect();
        match t.as_slice() {
            ["format", f, ..] if *f != "binary_little_endian" => return Err(format!("{f} compressed PLY")),
            ["element", name, n] => {
                let n = n.parse::<usize>().ok().filter(|&n| n <= MAX_SPLATS).ok_or("bad element count")?;
                elements.push(((*name).into(), n, Vec::new()));
            }
            ["property", _, name] => elements.last_mut().ok_or("property before element")?.2.push((*name).into()),
            _ => {}
        }
    }
    let mut rest = &bytes[at + end.len()..];
    let mut part = |name: &str, width: usize| -> Result<(&[u8], usize, usize), String> {
        let Some((_, n, p)) = elements.iter().find(|e| e.0 == name) else { return Ok((&[], 0, 0)) };
        let len = n.checked_mul(p.len() * width).ok_or("size overflows")?;
        let (a, b) = rest.split_at_checked(len).ok_or("file is truncated")?;
        rest = b;
        Ok((a, *n, p.len()))
    };
    // The elements are always written in this order.
    let (chunks, nc, cw) = part("chunk", 4)?;
    let (verts, n, vw) = part("vertex", 4)?;
    let (sh, ns, sw) = part("sh", 1)?;
    if vw != 4 || !(cw == 12 || cw == 18) || nc < n.div_ceil(256) {
        return Err("unexpected compressed PLY layout".into());
    }
    let per = if ns == n { sw / 3 } else { 0 };
    let degree = degree_for(per).ok_or_else(|| format!("{sw} SH coefficients per splat"))?;
    Ok(collect(n, degree, |i, out| {
        let c = |k: usize| f32_at(chunks, (i / 256 * cw + k) * 4);
        let v = |k: usize| u32_at(verts, (i * 4 + k) * 4);
        let p111011 = |v: u32| [unorm(v >> 21, 11), unorm(v >> 11, 10), unorm(v, 11)];
        let (p, r, s, col) = (p111011(v(0)), v(1), p111011(v(2)), v(3));
        let mut color = [unorm(col >> 24, 8), unorm(col >> 16, 8), unorm(col >> 8, 8)];
        if cw == 18 {
            color = std::array::from_fn(|k| lerp(c(12 + k), c(15 + k), color[k]));
        }
        let q = |s: u32| (unorm(r >> s, 10) - 0.5) * std::f32::consts::SQRT_2;
        for ch in 0..3 {
            for k in 0..per {
                out[k * 3 + ch] = f32::from(sh[i * sw + ch * per + k]) * (8.0 / 255.0) - 4.0;
            }
        }
        One {
            pos: std::array::from_fn(|k| lerp(c(k), c(3 + k), p[k])),
            scale: std::array::from_fn(|k| lerp(c(6 + k), c(9 + k), s[k]).exp()),
            rot: smallest_three(r >> 30, q(20), q(10), q(0)),
            color,
            opacity: unorm(col, 8),
        }
    }))
}

fn sog_archive(bytes: &[u8]) -> Result<SplatData, String> {
    let zip = slpk::ZipArchive::open(bytes).map_err(|e| e.to_string())?;
    // The files may sit in a folder inside the archive.
    let meta = zip.entries.keys().find(|k| k.rsplit('/').next() == Some("meta.json")).ok_or("no meta.json")?.clone();
    let dir = meta.strip_suffix("meta.json").unwrap_or("").to_string();
    let json = zip.read_entry(&meta).map_err(|e| e.to_string())?;
    sog(&json, &|name| zip.read_entry(&format!("{dir}{name}")).map_err(|e| e.to_string()))
}

fn sog_folder(path: &Path, bytes: &[u8]) -> Result<SplatData, String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    sog(bytes, &|name| {
        if Path::new(name).components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
            return Err(format!("unsafe file name {name}"));
        }
        std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))
    })
}

/// A scene split into SOG files by place and level of detail. Reads level 0 in full.
fn sog_chunks(path: &Path, bytes: &[u8]) -> Result<SplatData, String> {
    let index: Value = serde_json::from_slice(bytes).map_err(|e| format!("lod-meta.json: {e}"))?;
    let names: Vec<&str> = index["filenames"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    // Splats of level 0: runs within the files, named by the leaves of the tree.
    let mut runs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); names.len()];
    let mut todo = vec![&index["tree"]];
    while let Some(node) = todo.pop() {
        todo.extend(node["children"].as_array().into_iter().flatten());
        let run = &node["lods"]["0"];
        let get = |k: &str| run[k].as_u64().map(|v| v as usize);
        if let (Some(f), Some(at), Some(n)) = (get("file"), get("offset"), get("count")) {
            runs.get_mut(f).ok_or("a chunk names a file that is not listed")?.push((at, n));
        }
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let load = |(name, runs): (&&str, &mut Vec<(usize, usize)>)| -> Result<Option<SplatData>, String> {
        if runs.is_empty() {
            return Ok(None);
        }
        if Path::new(name).components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
            return Err(format!("unsafe file name {name}"));
        }
        let file = dir.join(name);
        let meta = std::fs::read(&file).map_err(|e| format!("{name}: {e}"))?;
        let all = sog_folder(&file, &meta).map_err(|e| format!("{name}: {e}"))?;
        runs.sort_unstable();
        let mut end = 0;
        for &(at, n) in runs.iter() {
            if at < end || n > all.len() || at > all.len() - n {
                return Err(format!("{name}: chunk {at}+{n} does not fit its {} splats", all.len()));
            }
            end = at + n;
        }
        if runs.iter().map(|r| r.1).sum::<usize>() == all.len() {
            return Ok(Some(all));
        }
        // Coarser levels share the file: keep only this level's runs.
        let mut part = SplatData { sh_degree: all.sh_degree, ..Default::default() };
        for &(at, n) in runs.iter() {
            append(&mut part, &all, at, n);
        }
        Ok(Some(part))
    };
    let parts: Vec<Option<SplatData>> =
        names.par_iter().zip(runs.par_iter_mut()).map(load).collect::<Result<_, String>>()?;
    let mut parts = parts.into_iter().flatten();
    let mut out = parts.next().ok_or("the scene has no splats at its most detailed level")?;
    for p in parts {
        if p.sh_degree != out.sh_degree {
            return Err("chunks have different SH degrees".into());
        }
        append(&mut out, &p, 0, p.len());
    }
    if out.len() > MAX_SPLATS {
        return Err(format!("{} splats is over the limit of {MAX_SPLATS}", out.len()));
    }
    Ok(out)
}

/// Append splats `at..at + n` of `from`, which has the same SH degree.
fn append(to: &mut SplatData, from: &SplatData, at: usize, n: usize) {
    let r = at..at + n;
    let per = 3 * ((from.sh_degree + 1) * (from.sh_degree + 1) - 1) as usize;
    to.positions.extend_from_slice(&from.positions[r.clone()]);
    to.scales.extend_from_slice(&from.scales[r.clone()]);
    to.rotations.extend_from_slice(&from.rotations[r.clone()]);
    to.opacities.extend_from_slice(&from.opacities[r.clone()]);
    to.colors.extend_from_slice(&from.colors[r]);
    to.sh_rest.extend_from_slice(&from.sh_rest[at * per..(at + n) * per]);
}

fn sog(meta: &[u8], file: &(dyn Fn(&str) -> Result<Vec<u8>, String> + Sync)) -> Result<SplatData, String> {
    let meta: Value = serde_json::from_slice(meta).map_err(|e| format!("meta.json: {e}"))?;
    let version = meta["version"].as_u64().unwrap_or(1);
    if version > 3 {
        return Err(format!("SOG version {version} is not supported"));
    }
    let n = meta["count"].as_u64().or_else(|| meta["means"]["shape"][0].as_u64()).ok_or("no splat count")? as usize;
    if n == 0 || n > MAX_SPLATS {
        return Err(format!("bad splat count {n}"));
    }
    let names = [("means", 0), ("means", 1), ("quats", 0), ("scales", 0), ("sh0", 0), ("shN", 0), ("shN", 1)];
    let load = |&(part, i): &(&str, usize)| -> Result<Option<image::RgbaImage>, String> {
        let Some(name) = meta[part]["files"][i].as_str() else {
            return if part == "shN" { Ok(None) } else { Err(format!("meta.json names no {part} image")) };
        };
        let data = file(name)?;
        let mut r = image::ImageReader::new(std::io::Cursor::new(data));
        r = r.with_guessed_format().map_err(|e| format!("{name}: {e}"))?;
        let mut lim = image::Limits::default();
        lim.max_alloc = Some(2 << 30);
        r.limits(lim);
        let img = r.decode().map_err(|e| format!("{name}: {e}"))?.into_rgba8();
        if part != "shN" && img.as_raw().len() < n * 4 {
            return Err(format!("{name} is smaller than {n} splats"));
        }
        Ok(Some(img))
    };
    let imgs: Vec<Option<image::RgbaImage>> = names.par_iter().map(load).collect::<Result<_, _>>()?;
    let px = |k: usize| imgs[k].as_ref().map_or(&[][..], |i| i.as_raw().as_slice());
    let (ml, mu, quats, scales, sh0, cent, labels) = (px(0), px(1), px(2), px(3), px(4), px(5), px(6));

    let nums = |v: &Value| -> Vec<f32> {
        match v {
            Value::Array(a) => a.iter().map(|x| x.as_f64().map_or(f32::NAN, |x| x as f32)).collect(),
            _ => v.as_f64().map(|x| vec![x as f32; 4]).unwrap_or_default(),
        }
    };
    /// Byte to value: a codebook (versions 2 and 3) or a per-channel range (version 1).
    enum Table {
        Codebook(Vec<f32>),
        Range(Vec<f32>, Vec<f32>),
    }
    let table = |part: &str, channels: usize| -> Result<Table, String> {
        let m = &meta[part];
        if version >= 2 {
            let mut c = nums(&m["codebook"]);
            if c.len() != 256 {
                return Err(format!("{part} codebook has {} entries", c.len()));
            }
            // Some writers leave the first entry null; the reference reader extrapolates it.
            if c[0].is_nan() {
                c[0] = c[1] + (c[1] - c[255]) / 255.0;
            }
            return Ok(Table::Codebook(c));
        }
        let (lo, hi) = (nums(&m["mins"]), nums(&m["maxs"]));
        if lo.len() < channels || hi.len() < channels {
            return Err(format!("{part} has no value range"));
        }
        Ok(Table::Range(lo, hi))
    };
    let get = |t: &Table, ch: usize, b: u8| match t {
        Table::Codebook(c) => c[b as usize],
        Table::Range(lo, hi) => lerp(lo[ch], hi[ch], f32::from(b) / 255.0),
    };
    let (lo, hi) = (nums(&meta["means"]["mins"]), nums(&meta["means"]["maxs"]));
    if lo.len() < 3 || hi.len() < 3 {
        return Err("means has no value range".into());
    }
    let (ts, tc) = (table("scales", 3)?, table("sh0", 4)?);
    // The palette is 64 entries wide, so its width gives the coefficient count. A fourth band is read past.
    let cw = imgs[5].as_ref().map_or(0, |i| i.width() as usize);
    let coeffs = cw / 64;
    let (degree, used) = match coeffs {
        3 => (1, 3),
        8 => (2, 8),
        15 | 24 => (3, 15),
        0 => (0, 0),
        _ => return Err(format!("SH palette is {cw} pixels wide")),
    };
    if degree > 0 && labels.len() < n * 4 {
        return Err("SH labels are smaller than the splat count".into());
    }
    let tn = if degree > 0 { Some(table("shN", 3)?) } else { None };
    Ok(collect(n, degree, |i, out| {
        let i4 = i * 4;
        let pos = std::array::from_fn(|k| {
            let v = f32::from(u16::from(mu[i4 + k]) << 8 | u16::from(ml[i4 + k])) / 65535.0;
            let l = lerp(lo[k], hi[k], v);
            l.signum() * (l.abs().exp() - 1.0)
        });
        let q = &quats[i4..i4 + 4];
        let rot = if version == 3 {
            let p = [q[0], q[1], q[2]].map(|v| (f32::from(v) - 128.0) / 127.0);
            let len = p.iter().map(|v| v * v).sum::<f32>().sqrt();
            let t = len * std::f32::consts::FRAC_PI_2;
            let k = if len > 1e-12 { t.sin() / len } else { std::f32::consts::FRAC_PI_2 };
            [t.cos(), p[0] * k, p[1] * k, p[2] * k]
        } else {
            let c = |v: u8| (f32::from(v) / 255.0 - 0.5) * std::f32::consts::SQRT_2;
            smallest_three(u32::from(q[3]).saturating_sub(252), c(q[0]), c(q[1]), c(q[2]))
        };
        let a = sh0[i4 + 3];
        let opacity = match version {
            1 => 1.0 / (1.0 + (-get(&tc, 3, a)).exp()),
            2 => f32::from(a) / 255.0,
            _ => (f32::from(a) / 204.0).powi(2),
        };
        if let Some(t) = &tn {
            let l = &labels[i4..i4 + 4];
            let hi = if version == 3 { usize::from(l[2]) << 16 } else { 0 };
            let id = usize::from(l[0]) | usize::from(l[1]) << 8 | hi;
            let base = ((id / 64) * cw + (id % 64) * coeffs) * 4;
            for k in 0..used {
                for ch in 0..3 {
                    // A label outside the palette leaves the splat with its base colour.
                    out[k * 3 + ch] = cent.get(base + k * 4 + ch).map_or(0.0, |&b| get(t, ch, b));
                }
            }
        }
        let scale = std::array::from_fn(|k| get(&ts, k, scales[i4 + k]).exp());
        let (opacity, scale) = crate::splats::flat_topped(opacity, scale);
        One { pos, scale, rot, color: std::array::from_fn(|k| 0.5 + C0 * get(&tc, k, sh0[i4 + k])), opacity }
    }))
}

fn half(h: u16) -> f32 {
    let (s, e, m) = (u32::from(h >> 15) << 31, u32::from(h >> 10 & 31), u32::from(h & 1023));
    match e {
        0 => {
            let v = m as f32 / 16_777_216.0;
            if s != 0 { -v } else { v }
        }
        31 => f32::from_bits(s | 0x7F80_0000 | m << 13),
        _ => f32::from_bits(s | (e + 112) << 23 | m << 13),
    }
}

fn ksplat(b: &[u8]) -> Result<SplatData, String> {
    const HEADER: usize = 4096;
    const SECTION: usize = 1024;
    if b.len() < HEADER {
        return Err("file is truncated".into());
    }
    if (b[0], b[1]) != (0, 1) {
        return Err(format!("ksplat version {}.{} is not supported", b[0], b[1]));
    }
    let (max_sections, count, level) = (u32_at(b, 4) as usize, u32_at(b, 16) as usize, u16_at(b, 20) as usize);
    if level > 2 {
        return Err(format!("unknown ksplat compression level {level}"));
    }
    let or = |v: f32, d: f32| if v == 0.0 || !v.is_finite() { d } else { v };
    let (sh_lo, sh_hi) = (or(f32_at(b, 36), -1.5), or(f32_at(b, 40), 1.5));
    let mut base = max_sections.checked_mul(SECTION).and_then(|v| v.checked_add(HEADER)).ok_or("bad section count")?;
    if base > b.len() {
        return Err("file is truncated".into());
    }
    // Offsets of scale, rotation, colour and SH inside a splat, and bytes per SH component.
    let (o_scale, o_rot, o_col, o_sh, sh_bytes) =
        if level == 0 { (12, 24, 40, 44, 4) } else { (6, 12, 20, 24, if level == 1 { 2 } else { 1 }) };

    /// One section's splats and, per splat, the bucket its position is relative to.
    struct Part<'a> {
        data: &'a [u8],
        stride: usize,
        degree: u32,
        buckets: &'a [u8],
        bucket_of: Vec<u32>,
        factor: f32,
        range: f32,
    }
    let mut parts: Vec<Part> = Vec::new();
    let mut total = 0usize;
    for s in 0..max_sections {
        let h = &b[HEADER + s * SECTION..HEADER + (s + 1) * SECTION];
        let u = |k: usize| u32_at(h, k * 4) as usize;
        let (n, bucket_size, bucket_count) = (u(1), u(2), u(3));
        let (block, storage) = (f32_at(h, 16), u16_at(h, 20) as usize);
        let range = if u(6) == 0 { 32767.0 } else { u(6) as f32 };
        let (full, partial) = (u(8), u(9));
        let degree = u32::from(u16_at(h, 40));
        if degree > 2 {
            return Err(format!("ksplat SH degree {degree}"));
        }
        let stride = o_sh + sh_bytes * 3 * ((degree + 1) * (degree + 1) - 1) as usize;
        let take = |base: &mut usize, len: Option<usize>| -> Result<&[u8], String> {
            let end = len.and_then(|l| base.checked_add(l)).ok_or("size overflows")?;
            let r = b.get(*base..end).ok_or("file is truncated")?;
            *base = end;
            Ok(r)
        };
        let lengths = take(&mut base, partial.checked_mul(4))?;
        let buckets = take(&mut base, bucket_count.checked_mul(storage))?;
        let data = take(&mut base, n.checked_mul(stride))?;
        let mut bucket_of = Vec::new();
        if level > 0 && n > 0 {
            if storage != 12 || bucket_size == 0 {
                return Err("unexpected ksplat bucket layout".into());
            }
            bucket_of.reserve(n);
            for i in 0..full.saturating_mul(bucket_size).min(n) {
                bucket_of.push((i / bucket_size) as u32);
            }
            for (k, l) in lengths.as_chunks::<4>().0.iter().enumerate() {
                let l = (u32::from_le_bytes(*l) as usize).min(n - bucket_of.len());
                bucket_of.resize(bucket_of.len() + l, (full + k) as u32);
            }
            if bucket_of.len() != n || bucket_of.iter().any(|&k| k as usize >= bucket_count) {
                return Err("ksplat buckets do not cover the splats".into());
            }
        }
        total += n;
        parts.push(Part { data, stride, degree, buckets, bucket_of, factor: block * 0.5 / range, range });
    }
    if total == 0 {
        return Err("file has no splats".into());
    }
    // A file still being streamed declares more than it holds; the counted splats come first.
    let n = if count == 0 { total } else { count.min(total) };
    let degree = parts.iter().map(|p| p.degree).max().unwrap_or(0);
    let mut starts = Vec::with_capacity(parts.len());
    let mut acc = 0;
    for p in &parts {
        starts.push(acc);
        acc += p.data.len() / p.stride;
    }
    Ok(collect(n, degree, |i, out| {
        let k = starts.partition_point(|&s| s <= i) - 1;
        let (p, j) = (&parts[k], i - starts[k]);
        let r = &p.data[j * p.stride..(j + 1) * p.stride];
        let num = |off: usize, c: usize| if level == 0 { f32_at(r, off + 4 * c) } else { half(u16_at(r, off + 2 * c)) };
        let pos = if level == 0 {
            [num(0, 0), num(0, 1), num(0, 2)]
        } else {
            let bk = p.bucket_of[j] as usize * 12;
            std::array::from_fn(|c| (f32::from(u16_at(r, 2 * c)) - p.range) * p.factor + f32_at(p.buckets, bk + 4 * c))
        };
        let sh = |c: usize| match level {
            0 => f32_at(r, o_sh + 4 * c),
            1 => half(u16_at(r, o_sh + 2 * c)),
            _ => f32::from(r[o_sh + c]) / 255.0 * (sh_hi - sh_lo) + sh_lo,
        };
        // Each degree is stored channel by channel: 3 x 3 values, then 3 x 5.
        for ch in 0..3 {
            for c in 0..if p.degree >= 1 { 3 } else { 0 } {
                out[c * 3 + ch] = sh(ch * 3 + c);
            }
            for c in 0..if p.degree >= 2 { 5 } else { 0 } {
                out[(3 + c) * 3 + ch] = sh(9 + ch * 5 + c);
            }
        }
        One {
            pos,
            scale: std::array::from_fn(|c| num(o_scale, c)),
            rot: std::array::from_fn(|c| num(o_rot, c)),
            color: std::array::from_fn(|c| f32::from(r[o_col + c]) / 255.0),
            opacity: f32::from(r[o_col + 3]) / 255.0,
        }
    }))
}

/// Splats taken out of a glTF, with the file that is left for the converter (`None` when only splats were in it).
pub(crate) struct GltfSplats {
    pub placed: Vec<(SplatData, Vec<DMat4>)>,
    pub rest: Option<Vec<u8>>,
}

/// Pull `KHR_gaussian_splatting` primitives out of a glTF or GLB. `Ok(None)` when it has none.
pub(crate) fn from_gltf(format: Format, bytes: &[u8], base: &Path) -> Result<Option<GltfSplats>, String> {
    let Some((json_bytes, bin)) = gltf_extra::split_container(format, bytes) else { return Ok(None) };
    if !json_bytes.windows(KHR.len()).any(|w| w == KHR.as_bytes()) {
        return Ok(None);
    }
    let mut j: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("glTF JSON: {e}"))?;
    let buffers = gltf_extra::load_buffers(&j, bin, base);
    let worlds = mesh_instances(&j);
    let mut placed = Vec::new();
    let mut kept: Vec<Value> = Vec::new();
    let mut remap: Vec<Option<usize>> = Vec::new();
    for (mi, mesh) in j["meshes"].as_array().into_iter().flatten().enumerate() {
        let mut left = Vec::new();
        for p in mesh["primitives"].as_array().into_iter().flatten() {
            if p["extensions"][KHR].is_null() {
                left.push(p.clone());
                continue;
            }
            let mut s = khr_primitive(&j, &buffers, p)?;
            s.name = mesh["name"].as_str().unwrap_or("splats").into();
            placed.push((s, worlds.get(&mi).cloned().unwrap_or_default()));
        }
        remap.push((!left.is_empty()).then_some(kept.len()));
        if !left.is_empty() {
            let mut m = mesh.clone();
            m["primitives"] = Value::Array(left);
            kept.push(m);
        }
    }
    if placed.is_empty() {
        return Ok(None);
    }
    if kept.is_empty() {
        return Ok(Some(GltfSplats { placed, rest: None }));
    }
    j["meshes"] = Value::Array(kept);
    for node in j["nodes"].as_array_mut().into_iter().flatten() {
        let Some(m) = node["mesh"].as_u64() else { continue };
        match remap.get(m as usize).copied().flatten() {
            Some(k) => node["mesh"] = json!(k),
            None => {
                node.as_object_mut().map(|o| o.remove("mesh"));
            }
        }
    }
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(l) = j[key].as_array_mut() {
            l.retain(|e| !e.as_str().is_some_and(|e| e.starts_with(KHR)));
        }
    }
    let rest = if format == Format::Glb {
        write_glb(&j, bin.unwrap_or(&[]))?
    } else {
        serde_json::to_vec(&j).map_err(|e| e.to_string())?
    };
    Ok(Some(GltfSplats { placed, rest: Some(rest) }))
}

/// World transforms of every node that shows a mesh, by mesh index, in the scene the file opens with.
fn mesh_instances(j: &Value) -> HashMap<usize, Vec<DMat4>> {
    let nodes = j["nodes"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let mut out: HashMap<usize, Vec<DMat4>> = HashMap::new();
    let mut seen = vec![false; nodes.len()];
    let mut stack: Vec<(usize, DMat4)> =
        gltf_extra::scene_roots(j, nodes).into_iter().map(|r| (r, DMat4::IDENTITY)).collect();
    while let Some((i, parent)) = stack.pop() {
        // A node has one parent in a valid file; `seen` also ends cycles in a broken one.
        let Some(node) = nodes.get(i) else { continue };
        if std::mem::replace(&mut seen[i], true) {
            continue;
        }
        let n = gltf_extra::parse_node(i, node);
        let local = n.matrix.map_or_else(
            || {
                DMat4::from_scale_rotation_translation(
                    DVec3::from(n.scale),
                    DQuat::from_array(n.rotation).normalize(),
                    DVec3::from(n.translation),
                )
            },
            |m| DMat4::from_cols_array(&m),
        );
        let world = parent * local;
        if let Some(m) = node["mesh"].as_u64() {
            out.entry(m as usize).or_default().push(world);
        }
        let children = node["children"].as_array().into_iter().flatten();
        stack.extend(children.filter_map(|c| Some((c.as_u64()? as usize, world))));
    }
    out
}

/// A binary glTF from its JSON and binary chunk.
pub(crate) fn write_glb(json: &Value, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut text = serde_json::to_vec(json).map_err(|e| e.to_string())?;
    text.resize(text.len().next_multiple_of(4), b' ');
    let body = bin.len().next_multiple_of(4);
    let total = 12 + 8 + text.len() + if bin.is_empty() { 0 } else { 8 + body };
    let total32 = u32::try_from(total).map_err(|_| "glTF is larger than 4 GiB")?;
    let mut out = Vec::with_capacity(total);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(total32.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(text);
    if !bin.is_empty() {
        out.extend((body as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(bin);
        out.resize(total, 0);
    }
    Ok(out)
}

fn khr_primitive(j: &Value, buffers: &[Vec<u8>], p: &Value) -> Result<SplatData, String> {
    let ext = &p["extensions"][KHR];
    if let Some(k) = ext["kernel"].as_str().filter(|k| *k != "ellipse") {
        return Err(format!("{KHR} kernel \"{k}\" is not supported"));
    }
    if let Some(e) = ext["extensions"].as_object().and_then(|o| o.keys().next()) {
        return Err(format!("compressed splats ({e}) are not supported"));
    }
    let read = |semantic: &str, width: usize| -> Option<Vec<f64>> {
        gltf_extra::read_accessor_f64(j, buffers, p["attributes"][semantic].as_u64()? as usize, width)
    };
    let need = |semantic: &str, width: usize| read(semantic, width).ok_or_else(|| format!("no valid {semantic}"));
    let pos = need("POSITION", 3)?;
    let n = pos.len() / 3;
    let k = |s: &str| format!("{KHR}:{s}");
    let (rot, scale, opacity) = (need(&k("ROTATION"), 4)?, need(&k("SCALE"), 3)?, need(&k("OPACITY"), 1)?);
    let dc = need(&k("SH_DEGREE_0_COEF_0"), 3)?;
    let mut sh: Vec<Vec<f64>> = Vec::new();
    let mut degree = 0;
    for l in 1..=3u32 {
        let band: Option<Vec<_>> = (0..=2 * l).map(|c| read(&k(&format!("SH_DEGREE_{l}_COEF_{c}")), 3)).collect();
        let Some(band) = band else { break };
        sh.extend(band);
        degree = l;
    }
    if [rot.len() / 4, scale.len() / 3, opacity.len(), dc.len() / 3].iter().any(|&c| c != n)
        || sh.iter().any(|c| c.len() != n * 3)
    {
        return Err("splat attributes have different counts".into());
    }
    // Linear-light coefficients would need the renderer to encode after summing; only the base colour is converted.
    let linear = ext["colorSpace"].as_str().is_some_and(|c| c.starts_with("lin_"));
    if linear {
        degree = 0;
        sh.clear();
    }
    Ok(collect(n, degree, |i, out| {
        for (c, v) in sh.iter().enumerate() {
            for ch in 0..3 {
                out[c * 3 + ch] = v[i * 3 + ch] as f32;
            }
        }
        let q = &rot[i * 4..i * 4 + 4];
        One {
            pos: std::array::from_fn(|c| pos[i * 3 + c] as f32),
            scale: std::array::from_fn(|c| scale[i * 3 + c] as f32),
            rot: [q[3] as f32, q[0] as f32, q[1] as f32, q[2] as f32],
            color: std::array::from_fn(|c| {
                let v = 0.5 + C0 * dc[i * 3 + c] as f32;
                if linear { crate::linear_to_srgb(v) } else { v }
            }),
            opacity: opacity[i] as f32,
        }
    }))
}

/// Add extracted splats to a scene, one instance per node that shows them.
pub(crate) fn add_to(scene: &mut Scene, splats: Vec<(SplatData, Vec<DMat4>)>) {
    for (s, worlds) in splats {
        scene.provenance.push(format!("{} Gaussian splats from {KHR} (SH degree {})", s.positions.len(), s.sh_degree));
        let name = s.name.clone();
        scene.splats.push(s.into());
        let geometry = Geometry::Splats(scene.splats.len() - 1);
        for w in worlds {
            scene.instances.push(Instance {
                name: name.clone(),
                geometry,
                material: None,
                transform: w.to_cols_array(),
                visible: true,
                source_id: scene.instances.len() as u64 + 1,
            });
        }
    }
    scene.touch();
}

#[cfg(test)]
mod tests {
    use igv_scene::Loader as _;

    use super::*;

    fn near(a: &[f32], b: &[f32], tol: f32) {
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tol), "{a:?} != {b:?}");
    }

    const Q: [f32; 4] = [0.8, 0.1, -0.2, 0.556_776_4]; // (w, x, y, z), unit length

    /// Smallest-three packing as PlayCanvas writes it: the three kept components, given the index dropped.
    fn pack3(q: [f32; 4]) -> (u32, [f32; 3]) {
        let [w, x, y, z] = q;
        let a = [x, y, z, w];
        let l = (0..4).max_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs())).unwrap();
        let s = a[l].signum();
        let k = match l {
            0 => [w, y, z],
            1 => [w, x, z],
            2 => [w, x, y],
            _ => [x, y, z],
        };
        (l as u32, k.map(|v| v * s))
    }

    /// Every choice of the largest component comes back as the same rotation.
    #[test]
    fn smallest_three_covers_all_cases() {
        for q in [Q, [0.1, 0.9, 0.3, 0.3], [0.1, 0.3, 0.9, 0.3], [0.1, 0.3, 0.3, 0.9]] {
            let len = q.iter().map(|v| v * v).sum::<f32>().sqrt();
            let q = q.map(|v| v / len);
            let (l, [a, b, c]) = pack3(q);
            let r = match l {
                // Decoder argument order: with x largest (1), a = w, b = y, c = z.
                0 => smallest_three(1, a, b, c),
                1 => smallest_three(2, a, b, c),
                2 => smallest_three(3, a, b, c),
                _ => smallest_three(0, a, b, c),
            };
            near(&r, &q, 1e-6);
        }
    }

    #[test]
    fn halves() {
        for (h, v) in [(0x3C00u16, 1.0f32), (0xC000, -2.0), (0x0001, 5.960_464_5e-8), (0x3555, 0.333_251_95), (0, 0.0)]
        {
            assert_eq!(half(h), v);
        }
        assert!(half(0x7C00).is_infinite() && half(0x7E00).is_nan());
    }

    fn compressed(n: u32) -> Vec<u8> {
        let mut b = format!("ply\nformat binary_little_endian 1.0\nelement chunk {}\n", n.div_ceil(256)).into_bytes();
        for k in 0..18 {
            b.extend(format!("property float c{k}\n").bytes());
        }
        b.extend(format!("element vertex {n}\n").bytes());
        for p in ["packed_position", "packed_rotation", "packed_scale", "packed_color"] {
            b.extend(format!("property uint {p}\n").bytes());
        }
        b.extend(format!("element sh {n}\n").bytes());
        for k in 0..9 {
            b.extend(format!("property uchar f_rest_{k}\n").bytes());
        }
        b.extend(b"end_header\n");
        for c in 0..n.div_ceil(256) {
            let x = c as f32 * 10.0;
            for v in [x, 0.0, 0.0, x + 1.0, 2.0, 4.0, -3.0, -3.0, -3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0] {
                b.extend(v.to_le_bytes());
            }
        }
        let u = |v: f32| ((v / std::f32::consts::SQRT_2 + 0.5) * 1023.0).round() as u32;
        let r = u(Q[1]) << 20 | u(Q[2]) << 10 | u(Q[3]);
        for _ in 0..n {
            // Position (1, 0, 1) of its box, scale (0, 0, 1) of its range, colour 255 128 0, half opaque.
            for v in [2047u32 << 21 | 2047, r, 2047, 255 << 24 | 128 << 16 | 128] {
                b.extend(v.to_le_bytes());
            }
        }
        for _ in 0..n {
            b.extend([255u8, 0, 0, 0, 0, 0, 0, 0, 255]);
        }
        b
    }

    #[test]
    fn compressed_ply_decodes() {
        let b = compressed(300);
        let s = compressed_ply(&b).unwrap();
        assert_eq!((s.positions.len(), s.sh_degree, s.sh_rest.len()), (300, 1, 300 * 9));
        near(&s.positions[0], &[1.0, 0.0, 4.0], 1e-5);
        near(&s.positions[299], &[11.0, 0.0, 4.0], 1e-5);
        near(&s.scales[0], &[(-3.0f32).exp(), (-3.0f32).exp(), 1.0], 1e-5);
        near(&s.colors[0], &[2.0, 0.502, 0.0], 1e-3);
        near(&s.rotations[0], &Q, 2e-3);
        assert!((s.opacities[0] - 128.0 / 255.0).abs() < 1e-6);
        // Channel-major bytes: R of coefficient 0 and B of coefficient 2 are +4, the rest -4.
        near(&s.sh_rest[..9], &[4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, -4.0, 4.0], 1e-6);
        for cut in (0..b.len()).step_by(37) {
            let _ = compressed_ply(&b[..cut]);
        }
        // Found by content under the ordinary extension, through the public loader.
        let p = std::env::temp_dir().join(format!("igv-cply-{}.ply", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        let scene = crate::ConverterLoader::new().load_with_options(&p, None, &Default::default()).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!((scene.splats.len(), scene.points.len()), (1, 0));
    }

    fn ksplat_file(level: u16) -> Vec<u8> {
        let mut b = vec![0u8; 4096 + 1024];
        b[1] = 1;
        for (at, v) in [(4, 1u32), (8, 1), (12, 3), (16, 3)] {
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        b[20..22].copy_from_slice(&level.to_le_bytes());
        let h = 4096;
        // Three splats: one full bucket of two, then a partly filled bucket of one.
        for (k, v) in [(0, 3u32), (1, 3), (2, 2), (3, if level > 0 { 2 } else { 0 }), (6, 32767)] {
            b[h + k * 4..h + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        b[h + 16..h + 20].copy_from_slice(&5.0f32.to_le_bytes());
        b[h + 40..h + 42].copy_from_slice(&1u16.to_le_bytes());
        if level > 0 {
            b[h + 20..h + 22].copy_from_slice(&12u16.to_le_bytes());
            b[h + 32..h + 36].copy_from_slice(&1u32.to_le_bytes());
            b[h + 36..h + 40].copy_from_slice(&1u32.to_le_bytes());
            b.extend(1u32.to_le_bytes());
            for v in [0.0f32, 0.0, 0.0, 100.0, 0.0, 0.0] {
                b.extend(v.to_le_bytes());
            }
        }
        for i in 0..3 {
            if level == 0 {
                let x = if i == 2 { 102.5f32 } else { 2.5 };
                for v in [x, 0.0, -2.5, 1.0, 0.5, 2.0, 1.0, 0.0, 0.0, 0.0] {
                    b.extend(v.to_le_bytes());
                }
            } else {
                for v in [65534u16, 32767, 0, 0x3C00, 0x3800, 0x4000, 0x3C00, 0, 0, 0] {
                    b.extend(v.to_le_bytes());
                }
            }
            b.extend([255u8, 0, 51, 255]);
            for c in 0..9 {
                let v = if c == 1 { 1.5f32 } else { -1.5 };
                match level {
                    0 => b.extend(v.to_le_bytes()),
                    1 => b.extend(if c == 1 { 0x3E00u16 } else { 0xBE00 }.to_le_bytes()),
                    _ => b.push(if c == 1 { 255 } else { 0 }),
                }
            }
        }
        b
    }

    /// All three compression levels decode to the same splats, including the bucketed positions.
    #[test]
    fn ksplat_levels_agree() {
        for level in 0..3 {
            let b = ksplat_file(level);
            let s = ksplat(&b).unwrap();
            assert_eq!((s.positions.len(), s.sh_degree), (3, 1), "level {level}");
            near(&s.positions[1], &[2.5, 0.0, -2.5], 1e-4);
            near(&s.positions[2], &[102.5, 0.0, -2.5], 1e-4);
            near(&s.scales[0], &[1.0, 0.5, 2.0], 1e-6);
            near(&s.rotations[0], &[1.0, 0.0, 0.0, 0.0], 1e-6);
            near(&s.colors[0], &[1.0, 0.0, 0.2], 1e-6);
            // Second stored value is R of coefficient 1.
            near(&s.sh_rest[..4], &[-1.5, -1.5, -1.5, 1.5], 1e-5);
            for cut in (0..b.len()).step_by(41) {
                let _ = ksplat(&b[..cut]);
            }
        }
    }

    fn png(px: &[[u8; 4]], w: u32) -> Vec<u8> {
        let img = image::RgbaImage::from_raw(w, px.len() as u32 / w, px.concat()).unwrap();
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// The three SOG versions describe the same splat.
    #[test]
    fn sog_versions_agree() {
        let c = |v: f32| ((v / std::f32::consts::SQRT_2 + 0.5) * 255.0).round() as u8;
        let mut palette = vec![[0u8, 0, 0, 255]; 192 * 2];
        palette[192 + 3] = [255, 0, 0, 255]; // entry 65, coefficient 0, red
        for version in 1..=3 {
            let book = |lo: f64, hi: f64| (0..256).map(|i| lo + (hi - lo) * f64::from(i) / 255.0).collect::<Vec<_>>();
            let part = |lo: f64, hi: f64, files: Value| match version {
                1 => json!({"mins": [lo, lo, lo, lo], "maxs": [hi, hi, hi, hi], "files": files}),
                _ => json!({"codebook": book(lo, hi), "files": files}),
            };
            let meta = json!({
                "version": version, "count": 1,
                "means": {"shape": [1, 3], "mins": [0.0, -1.0, 0.0], "maxs": [1.0, 0.0, 2.0], "files": ["ml", "mu"]},
                "scales": part(-3.0, 0.0, json!(["s"])), "quats": {"files": ["q"]},
                "sh0": part(0.0, 1.0, json!(["c"])), "shN": part(-1.0, 1.0, json!(["p", "l"])),
            });
            let half_turn = |v: f32| {
                // Version 3 stores a rotation vector scaled so that a half turn is 1.
                let ang = Q[0].acos();
                (v / ang.sin() * ang / std::f32::consts::FRAC_PI_2 * 127.0 + 128.0).round() as u8
            };
            let q = if version == 3 {
                [half_turn(Q[1]), half_turn(Q[2]), half_turn(Q[3]), 255]
            } else {
                [c(Q[1]), c(Q[2]), c(Q[3]), 252]
            };
            let alpha = if version == 3 { 204 } else { 255 };
            let file = |name: &str| -> Result<Vec<u8>, String> {
                Ok(match name {
                    "ml" | "mu" => png(&[[255, 0, 0, 255]], 1),
                    "s" => png(&[[255, 0, 0, 255]], 1),
                    "q" => png(&[q], 1),
                    "c" => png(&[[255, 0, 0, alpha]], 1),
                    "p" => png(&palette, 192),
                    "l" => png(&[[65, 0, 0, 255]], 1),
                    _ => return Err("missing".into()),
                })
            };
            let s = sog(meta.to_string().as_bytes(), &file).unwrap();
            near(&s.positions[0], &[1f32.exp() - 1.0, -(1f32.exp() - 1.0), 0.0], 1e-5);
            near(&s.scales[0], &[1.0, (-3f32).exp(), (-3f32).exp()], 1e-5);
            near(&s.rotations[0], &Q, 1e-2);
            near(&s.colors[0], &[0.5 + C0, 0.5, 0.5], 1e-5);
            near(&s.sh_rest[..4], &[1.0, -1.0, -1.0, -1.0], 1e-5);
            let o = if version == 1 { 1.0 / (1.0 + (-1f32).exp()) } else { 1.0 };
            assert!((s.opacities[0] - o).abs() < 1e-5, "version {version}: {}", s.opacities[0]);
        }
    }

    /// A chunked scene gives exactly the splats of its most detailed level.
    #[test]
    fn chunked_sog_reads_level_zero() {
        let d = std::env::temp_dir().join(format!("igv-lod-{}", std::process::id()));
        std::fs::create_dir_all(d.join("a")).unwrap();
        let book: Vec<f64> = (0..256).map(|i| f64::from(i) / 255.0).collect();
        let part = |f: &str| json!({"codebook": book, "files": [f]});
        let meta = json!({
            "version": 2, "count": 4,
            "means": {"mins": [0.0, 0.0, 0.0], "maxs": [1.0, 1.0, 1.0], "files": ["ml", "mu"]},
            "scales": part("s"), "quats": {"files": ["q"]}, "sh0": part("c"),
        });
        std::fs::write(d.join("a/meta.json"), meta.to_string()).unwrap();
        let x = [[0u8, 0, 0, 255], [85, 0, 0, 255], [170, 0, 0, 255], [255, 0, 0, 255]];
        for (f, px) in [("ml", x), ("mu", x), ("s", [[0; 4]; 4]), ("q", [[128, 128, 128, 252]; 4]), ("c", [[9; 4]; 4])]
        {
            std::fs::write(d.join("a").join(f), png(&px, 2)).unwrap();
        }
        let leaf = |at: u32, n: u32| json!({"lods": {"0": {"file": 0, "offset": at, "count": n}}});
        let index = |leaves: Value| {
            json!({"lodLevels": 2, "filenames": ["a/meta.json"], "tree": {"children": leaves}}).to_string()
        };
        let open = |leaves: Value| {
            let p = d.join("lod-meta.json");
            std::fs::write(&p, index(leaves)).unwrap();
            try_load(&p, None).unwrap()
        };
        let whole = open(json!([leaf(2, 2), leaf(0, 2)])).unwrap();
        assert_eq!(whole.splats[0].len(), 4);
        // Splat 2 belongs to a coarser level, so it is left out.
        let some = open(json!([leaf(3, 1), leaf(0, 2)])).unwrap();
        assert_eq!(some.splats[0].positions[2], whole.splats[0].positions[3]);
        assert_eq!(some.splats[0].len(), 3);
        for bad in [json!([leaf(3, 2)]), json!([leaf(0, 2), leaf(1, 1)]), json!([])] {
            assert!(open(bad).is_err());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Splats beside an ordinary triangle: the splat follows its node, and the triangle still loads.
    #[test]
    fn gltf_splats_with_a_mesh() {
        let mut bin: Vec<u8> = Vec::new();
        let mut views = Vec::new();
        let mut accessors = Vec::new();
        let mut add = |v: &[f32], ty: &str, count: usize| {
            views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": v.len() * 4}));
            accessors.push(json!({"bufferView": views.len() - 1, "componentType": 5126, "count": count, "type": ty,
                "min": [0, 0, 0], "max": [1, 1, 1]}));
            v.iter().for_each(|f| bin.extend(f.to_le_bytes()));
        };
        add(&[1.0, 2.0, 3.0], "VEC3", 1);
        add(&[0.0, 0.0, 1.0, 0.0], "VEC4", 1);
        add(&[0.1, 0.2, 0.3], "VEC3", 1);
        add(&[0.75], "SCALAR", 1);
        add(&[1.0, 0.0, -1.0], "VEC3", 1);
        add(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "VEC3", 3);
        let k = |s: &str| format!("{KHR}:{s}");
        let j = json!({"asset": {"version": "2.0"}, "extensionsUsed": [KHR], "extensionsRequired": [KHR],
            "buffers": [{"byteLength": bin.len()}], "bufferViews": views, "accessors": accessors, "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0, "translation": [10, 0, 0]}, {"mesh": 1}],
            "meshes": [{"primitives": [{"mode": 0, "attributes": {"POSITION": 0, k("ROTATION"): 1, k("SCALE"): 2,
                k("OPACITY"): 3, k("SH_DEGREE_0_COEF_0"): 4},
                "extensions": {KHR: {"kernel": "ellipse", "colorSpace": "srgb_rec709_display"}}}]},
                {"primitives": [{"attributes": {"POSITION": 5}}]}]});
        let glb = write_glb(&j, &bin).unwrap();
        let p = std::env::temp_dir().join(format!("igv-khr-{}.glb", std::process::id()));
        std::fs::write(&p, glb).unwrap();
        let s = crate::ConverterLoader::new().load_with_options(&p, None, &Default::default()).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!((s.splats.len(), s.meshes.len(), s.points.len()), (1, 1, 0), "{:?}", s.provenance);
        let sp = &s.splats[0];
        near(&sp.rotations[0], &[0.0, 0.0, 0.0, 1.0], 1e-6);
        near(&sp.scales[0], &[0.1, 0.2, 0.3], 1e-6);
        near(&sp.colors[0], &[0.5 + C0, 0.5, 0.5 - C0], 1e-6);
        let inst = s.instances.iter().find(|i| matches!(i.geometry, Geometry::Splats(_))).unwrap();
        assert_eq!(inst.transform[12], 10.0);
    }
}
