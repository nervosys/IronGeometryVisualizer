//! Colour maps as 256-entry sRGB-encoded RGBA8 lookup tables.
//!
//! A map is selected by a spec string:
//! - a built-in name: F3D's bundled image maps (`cividis`, `cubehelix`, `gist_earth`, `hot`, `inferno`, `magma`,
//!   `plasma`, `seismic`, `viridis`; the exact 256x1 PNGs from F3D, embedded), F3D's default `f3d`, and igv's
//!   `turbo` (Google's polynomial approximation) and `coolwarm` (Moreland's diverging map, tabulated);
//! - `file:<path, file name or stem>`: an image, searched as F3D does (see [`find_file`]);
//! - custom colour stops in F3D's syntax: `val,color,val,color,...` or `val,r,g,b,...` ([`parse_stops`]).
//!
//! Colours are sRGB values, interpolated linearly in that space (as VTK does) and uploaded to an sRGB texture.

#![allow(clippy::excessive_precision)]

use std::path::{Path, PathBuf};

pub const LUT_SIZE: usize = 256;

/// Built-in names plus a description of the other accepted spec forms (used in error messages).
pub const NAMES: [&str; 16] = [
    "f3d",
    "cividis",
    "cubehelix",
    "gist_earth",
    "hot",
    "inferno",
    "magma",
    "plasma",
    "seismic",
    "viridis",
    "turbo",
    "coolwarm",
    "file:<image>",
    "val,color,val,color,...",
    "val,r,g,b,val,r,g,b,...",
    "<image stem>",
];

/// F3D's bundled colour maps, embedded (BSD/CC0/PSF licensed; see `assets/colormaps/licenses.md`).
const BUNDLED: [(&str, &[u8]); 9] = [
    ("cividis", include_bytes!("../assets/colormaps/cividis.png")),
    ("cubehelix", include_bytes!("../assets/colormaps/cubehelix.png")),
    ("gist_earth", include_bytes!("../assets/colormaps/gist_earth.png")),
    ("hot", include_bytes!("../assets/colormaps/hot.png")),
    ("inferno", include_bytes!("../assets/colormaps/inferno.png")),
    ("magma", include_bytes!("../assets/colormaps/magma.png")),
    ("plasma", include_bytes!("../assets/colormaps/plasma.png")),
    ("seismic", include_bytes!("../assets/colormaps/seismic.png")),
    ("viridis", include_bytes!("../assets/colormaps/viridis.png")),
];

fn turbo(x: f32) -> [f32; 3] {
    let v4 = [1.0, x, x * x, x * x * x];
    let v2 = [v4[2] * v4[2], v4[2] * v4[2] * x];
    let r4 = [0.135_721_38, 4.615_392_6, -42.660_322, 132.131_08];
    let r2 = [-152.942_39, 59.286_38];
    let g4 = [0.091_402_61, 2.194_188_4, 4.842_966_6, -14.185_033];
    let g2 = [4.277_298_6, 2.829_566];
    let b4 = [0.106_673_3, 12.641_946, -60.582_05, 110.362_77];
    let b2 = [-89.903_11, 27.348_25];
    let dot4 = |a: &[f32; 4]| a.iter().zip(&v4).map(|(p, q)| p * q).sum::<f32>();
    let dot2 = |a: &[f32; 2]| a.iter().zip(&v2).map(|(p, q)| p * q).sum::<f32>();
    [dot4(&r4) + dot2(&r2), dot4(&g4) + dot2(&g2), dot4(&b4) + dot2(&b2)]
}

fn coolwarm(x: f32) -> [f32; 3] {
    const T: [[f32; 3]; 5] = [
        [0.2298, 0.2987, 0.7537],
        [0.5543, 0.6901, 0.9957],
        [0.8650, 0.8650, 0.8650],
        [0.9567, 0.5984, 0.4779],
        [0.7057, 0.0156, 0.1502],
    ];
    let f = x.clamp(0.0, 1.0) * 4.0;
    let i = (f.floor() as usize).min(3);
    let t = f - i as f32;
    let mut o = [0.0; 3];
    for c in 0..3 {
        o[c] = T[i][c] * (1.0 - t) + T[i + 1][c] * t;
    }
    o
}

/// A colour stop: position in [0, 1] and an sRGB colour.
pub type Stop = (f32, [f32; 3]);

/// F3D's default `--colormap`: `0,#000000, 0.4,0.9,0,0, 0.8,0.9,0.9,0, 1,#ffffff` (black, red, yellow, white).
pub const F3D_DEFAULT: [Stop; 4] =
    [(0.0, [0.0, 0.0, 0.0]), (0.4, [0.9, 0.0, 0.0]), (0.8, [0.9, 0.9, 0.0]), (1.0, [1.0, 1.0, 1.0])];

/// Piecewise-linear evaluation of sorted stops; clamps outside the first and last stop.
pub fn eval_stops(stops: &[Stop], x: f32) -> [f32; 3] {
    let (Some(first), Some(last)) = (stops.first(), stops.last()) else {
        return [0.0; 3];
    };
    if x <= first.0 {
        return first.1;
    }
    for w in stops.windows(2) {
        let ((x0, a), (x1, b)) = (w[0], w[1]);
        if x <= x1 {
            let t = if x1 > x0 { (x - x0) / (x1 - x0) } else { 1.0 };
            return [0, 1, 2].map(|c| a[c] * (1.0 - t) + b[c] * t);
        }
    }
    last.1
}

fn clamp3(c: [f32; 3]) -> [f32; 3] {
    c.map(|v| v.clamp(0.0, 1.0))
}

// ---- colour parsing (F3D "Color" syntax, doc 08) ----

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    let a = s * l.min(1.0 - l);
    let f = |n: f32| {
        let k = (n + h / 30.0).rem_euclid(12.0);
        l - a * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)
    };
    [f(0.0), f(8.0), f(4.0)]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let f = |n: f32| {
        let k = (n + h / 60.0).rem_euclid(6.0);
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [f(5.0), f(3.0), f(1.0)]
}

fn named_color(name: &str) -> Option<[f32; 3]> {
    let b = |r: u8, g: u8, bl: u8| [r as f32 / 255.0, g as f32 / 255.0, bl as f32 / 255.0];
    Some(match name {
        "black" => b(0, 0, 0),
        "white" => b(255, 255, 255),
        "red" => b(255, 0, 0),
        "green" => b(0, 128, 0),
        "lime" => b(0, 255, 0),
        "blue" => b(0, 0, 255),
        "yellow" => b(255, 255, 0),
        "cyan" | "aqua" => b(0, 255, 255),
        "magenta" | "fuchsia" => b(255, 0, 255),
        "gray" | "grey" => b(128, 128, 128),
        "orange" => b(255, 165, 0),
        "purple" => b(128, 0, 128),
        "brown" => b(165, 42, 42),
        "pink" => b(255, 192, 203),
        "navy" => b(0, 0, 128),
        "teal" => b(0, 128, 128),
        "gold" => b(255, 215, 0),
        "silver" => b(192, 192, 192),
        "maroon" => b(128, 0, 0),
        "olive" => b(128, 128, 0),
        "f3d_red" => b(249, 67, 6),
        "f3d_green" => b(122, 255, 122),
        "f3d_blue" => b(120, 139, 255),
        "f3d_yellow" => b(249, 178, 8),
        "f3d_white" => b(244, 244, 244),
        "f3d_grey" => b(84, 84, 84),
        "f3d_black" => b(20, 20, 20),
        _ => return None,
    })
}

/// Parse one F3D colour string (sRGB): `R,G,B` doubles, `#RGB`, `#RRGGBB`, `rgb()`, `hsl()`, `hsv()`, `hwb()`,
/// `cmyk()`, or a name (the CSS basics and `f3d_*`; the full VTK name list is not included).
pub fn parse_color(s: &str) -> Option<[f32; 3]> {
    let s = s.trim().to_ascii_lowercase();
    if let Some(h) = s.strip_prefix('#') {
        let d: Vec<u8> = h.chars().map(|c| c.to_digit(16).map(|v| v as u8)).collect::<Option<_>>()?;
        return match d.len() {
            3 => Some([0, 1, 2].map(|i| (d[i] * 17) as f32 / 255.0)),
            6 => Some([0, 1, 2].map(|i| (d[2 * i] * 16 + d[2 * i + 1]) as f32 / 255.0)),
            _ => None,
        };
    }
    if let Some(open) = s.find('(') {
        let inner = s[open + 1..].strip_suffix(')')?;
        let nums: Vec<f32> =
            inner.split(',').map(|t| t.trim().trim_end_matches('%').parse::<f32>().ok()).collect::<Option<_>>()?;
        return match (&s[..open], nums.len()) {
            ("rgb", 3) if nums.iter().all(|v| (0.0..=255.0).contains(v)) => {
                Some([nums[0] / 255.0, nums[1] / 255.0, nums[2] / 255.0])
            }
            ("hsl", 3) => Some(clamp3(hsl_to_rgb(nums[0], nums[1] / 100.0, nums[2] / 100.0))),
            ("hsv", 3) => Some(clamp3(hsv_to_rgb(nums[0], nums[1] / 100.0, nums[2] / 100.0))),
            ("hwb", 3) => {
                let (w, bl) = (nums[1] / 100.0, nums[2] / 100.0);
                let (w, bl) = if w + bl > 1.0 { (w / (w + bl), bl / (w + bl)) } else { (w, bl) };
                let c = hsv_to_rgb(nums[0], 1.0, 1.0);
                Some(clamp3(c.map(|v| v * (1.0 - w - bl) + w)))
            }
            ("cmyk", 4) => {
                let k = 1.0 - nums[3] / 100.0;
                Some(clamp3([0, 1, 2].map(|i| (1.0 - nums[i] / 100.0) * k)))
            }
            _ => None,
        };
    }
    if s.contains(',') {
        let v: Vec<f32> = s.split(',').map(|t| t.trim().parse::<f32>().ok()).collect::<Option<_>>()?;
        return (v.len() == 3 && v.iter().all(|x| *x >= 0.0)).then(|| [v[0], v[1], v[2]]);
    }
    named_color(&s)
}

/// Parse F3D colour stops: `val, color, val, color, ...` or `val, red, green, blue, ...` with val in [0, 1].
/// Tokens are comma-separated; a colour such as `rgb(230,0,0)` is rebuilt from three tokens exactly as F3D does.
/// Stops are returned sorted by value.
pub fn parse_stops(spec: &str) -> Result<Vec<Stop>, String> {
    let ctx = |m: String| format!("invalid colormap '{spec}': {m}");
    let mut toks = spec.split(',');
    let mut stops: Vec<Stop> = Vec::new();
    while let Some(vt) = toks.next() {
        let val: f32 = vt.trim().parse().map_err(|_| ctx(format!("cannot parse value '{}'", vt.trim())))?;
        if !(0.0..=1.0).contains(&val) {
            return Err(ctx(format!("value {val} is not in [0, 1]")));
        }
        let first = toks.next().ok_or_else(|| ctx("incorrect number of tokens".into()))?;
        let color = if let Some(c) = parse_color(first) {
            c
        } else {
            let (g, b) = (toks.next(), toks.next());
            let (Some(g), Some(b)) = (g, b) else {
                return Err(ctx(format!("cannot parse a colour from '{}'", first.trim())));
            };
            parse_color(&format!("{first},{g},{b}"))
                .ok_or_else(|| ctx(format!("cannot parse colour '{first},{g},{b}'")))?
        };
        stops.push((val, color));
    }
    if stops.is_empty() {
        return Err(ctx("no stops".into()));
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(stops)
}

// ---- image files ----

/// Extensions tried for a bare stem (the formats this build can decode).
pub const IMAGE_EXTS: [&str; 13] =
    [".png", ".ppm", ".pgm", ".pnm", ".tif", ".tiff", ".bmp", ".hdr", ".jpg", ".jpeg", ".tga", ".exr", ".webp"];

/// Directories searched for a name that is not an existing path, in order: the user config dir (`%APPDATA%\f3d\colormaps`,
/// or `$XDG_CONFIG_HOME` / `~/.config` `/f3d/colormaps`), system dirs, then the F3D install `share/f3d/colormaps`
/// (next to the executable, `F3D_INSTALL_DIR`, or `C:\Program Files\F3D`).
pub fn search_dirs() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    let env = |k: &str| std::env::var_os(k).filter(|s| !s.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        if let Some(a) = env("APPDATA") {
            v.push(a.join("f3d").join("colormaps"));
        }
    } else {
        if let Some(x) = env("XDG_CONFIG_HOME") {
            v.push(x.join("f3d").join("colormaps"));
        }
        if let Some(h) = env("HOME") {
            v.push(h.join(".config").join("f3d").join("colormaps"));
        }
        for d in ["/usr/local/etc/f3d/colormaps", "/etc/f3d/colormaps", "/usr/share/f3d/colormaps"] {
            v.push(PathBuf::from(d));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin) = exe.parent() {
            v.push(bin.join("share").join("f3d").join("colormaps"));
            if let Some(root) = bin.parent() {
                v.push(root.join("share").join("f3d").join("colormaps"));
            }
        }
    }
    if let Some(i) = env("F3D_INSTALL_DIR") {
        v.push(i.join("share").join("f3d").join("colormaps"));
    }
    if cfg!(windows) {
        v.push(PathBuf::from(r"C:\Program Files\F3D\share\f3d\colormaps"));
    }
    v
}

/// Locate a colour map image: an existing path (absolute or relative to the current dir) wins; otherwise each
/// directory of [`search_dirs`] is tried (the current directory is not searched for stems, as in F3D), with the
/// supported extensions appended when `name` is a bare stem.
pub fn find_file(name: &str) -> Option<PathBuf> {
    find_file_in(name, &search_dirs())
}

pub fn find_file_in(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    let direct = Path::new(name);
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let is_stem = Path::new(name).file_stem().is_some_and(|s| s == name);
    for dir in dirs {
        if is_stem {
            for ext in IMAGE_EXTS {
                let p = dir.join(format!("{name}{ext}"));
                if p.is_file() {
                    return Some(p);
                }
            }
        } else {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Decode an image into stops along its first row (x = i / (w - 1)), as F3D's `Read1DMap`. Needs >= 3 channels.
fn image_stops(img: image::DynamicImage, what: &str) -> Result<Vec<Stop>, String> {
    if img.color().channel_count() < 3 {
        return Err(format!("colormap {what} must have at least 3 channels"));
    }
    let rgb = img.to_rgb8();
    let w = rgb.width() as usize;
    if w == 0 {
        return Err(format!("colormap {what} is empty"));
    }
    if rgb.height() != 1 {
        log::warn!("colormap {what}: height is not 1, only the first row is used");
    }
    Ok((0..w)
        .map(|i| {
            let p = rgb.get_pixel(i as u32, 0).0;
            let x = if w > 1 { i as f32 / (w - 1) as f32 } else { 0.0 };
            (x, p.map(|v| v as f32 / 255.0))
        })
        .collect())
}

fn bundled_stops(name: &str) -> Option<Result<Vec<Stop>, String>> {
    let (_, bytes) = BUNDLED.iter().find(|(n, _)| *n == name)?;
    Some(
        image::load_from_memory(bytes)
            .map_err(|e| format!("bundled colormap {name}: {e}"))
            .and_then(|i| image_stops(i, name)),
    )
}

/// Largest accepted colour map image (a map is one row; these bounds only stop hostile files).
pub const MAX_WIDTH: u32 = 65536;
pub const MAX_HEIGHT: u32 = 16384;

/// Decode an image file with dimension and allocation limits.
fn open_limited(path: &Path) -> Result<image::DynamicImage, String> {
    let what = path.display();
    let open = || {
        image::ImageReader::open(path)
            .and_then(|r| r.with_guessed_format())
            .map_err(|e| format!("cannot read colormap {what}: {e}"))
    };
    let (w, h) = open()?.into_dimensions().map_err(|e| format!("cannot read colormap {what}: {e}"))?;
    if w > MAX_WIDTH || h > MAX_HEIGHT {
        return Err(format!("colormap {what} is too large ({w}x{h}); the limit is {MAX_WIDTH}x{MAX_HEIGHT}"));
    }
    let mut reader = open()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_WIDTH);
    limits.max_image_height = Some(MAX_HEIGHT);
    limits.max_alloc = Some(512 << 20);
    reader.limits(limits);
    reader.decode().map_err(|e| format!("cannot read colormap {what}: {e}"))
}

/// Read an opacity map image (F3D `--volume-opacity-file`): the first channel of its first row, normalised, as
/// `value, opacity` pairs with value = i / (w - 1), as F3D's `Read1DMap` for opacity.
pub fn opacity_file(path: &Path) -> Result<Vec<f32>, String> {
    let img = open_limited(path)?;
    let w = img.width();
    if w == 0 {
        return Err(format!("opacity map {} is empty", path.display()));
    }
    if img.height() != 1 {
        log::warn!("opacity map {}: height is not 1, only the first row is used", path.display());
    }
    // Channel 0 as stored (a grey image's luminance, a colour image's red), as F3D reads it.
    let chan0 = img.to_rgba32f();
    Ok((0..w)
        .flat_map(|i| {
            let x = if w > 1 { i as f32 / (w - 1) as f32 } else { 0.0 };
            [x, chan0.get_pixel(i, 0).0[0].clamp(0.0, 1.0)]
        })
        .collect())
}

/// Embedded copy of a bundled map for a file spec such as `viridis` or `viridis.png` that no search dir holds.
fn bundled_for_file_spec(name: &str) -> Option<Result<Vec<Stop>, String>> {
    let stem = Path::new(name).file_stem()?.to_string_lossy().to_ascii_lowercase();
    bundled_stops(&stem)
}

fn file_stops(name: &str) -> Result<Vec<Stop>, String> {
    let Some(path) = find_file(name) else {
        return bundled_for_file_spec(name)
            .unwrap_or_else(|| Err(format!("cannot find the colormap image '{name}' (searched {:?})", search_dirs())));
    };
    image_stops(open_limited(&path)?, &path.display().to_string())
}

/// Resolve a spec (see the module docs) to sorted stops.
pub fn resolve_stops(spec: &str) -> Result<Vec<Stop>, String> {
    let key = spec.trim();
    let lower = key.to_ascii_lowercase();
    if let Some(name) = key.strip_prefix("file:") {
        return file_stops(name.trim());
    }
    if lower == "f3d" {
        return Ok(F3D_DEFAULT.to_vec());
    }
    if let Some(r) = bundled_stops(&lower) {
        return r;
    }
    if matches!(lower.as_str(), "turbo" | "coolwarm") {
        let f = if lower == "turbo" { turbo } else { coolwarm };
        return Ok((0..LUT_SIZE).map(|i| (i as f32 / 255.0, clamp3(f(i as f32 / 255.0)))).collect());
    }
    if key.contains(',') {
        return parse_stops(key);
    }
    // Friendly fallback: a bare stem or path of an image in the search dirs.
    if find_file(key).is_some() {
        return file_stops(key);
    }
    Err(format!("unknown colormap '{spec}'; use one of: {}", NAMES.join(", ")))
}

#[cfg(test)]
/// sRGB-encoded colour of the map at `x` in [0, 1]; `None` when the spec cannot be resolved.
pub fn sample(spec: &str, x: f32) -> Option<[f32; 3]> {
    resolve_stops(spec).ok().map(|s| clamp3(eval_stops(&s, x.clamp(0.0, 1.0))))
}

/// RGBA8 (sRGB-encoded) 256x1 table; `Err` explains why the spec could not be resolved.
///
/// `discretization` = N > 0 quantises the table into N bands as VTK's discretizable transfer function does: band
/// k of the range holds the colour of the map at k / (N - 1) (N = 1: the first colour). `None` or 0 is smooth.
pub fn lut_rgba8(spec: &str, discretization: Option<u32>) -> Result<Vec<u8>, String> {
    let stops = resolve_stops(spec)?;
    let bands = discretization.filter(|n| *n > 0);
    let mut out = Vec::with_capacity(LUT_SIZE * 4);
    for i in 0..LUT_SIZE {
        let mut x = i as f32 / (LUT_SIZE - 1) as f32;
        if let Some(n) = bands {
            let band = ((x * n as f32).floor() as u32).min(n - 1);
            x = if n > 1 { band as f32 / (n - 1) as f32 } else { 0.0 };
        }
        let c = clamp3(eval_stops(&stops, x));
        for ch in c {
            out.push((ch * 255.0 + 0.5) as u8);
        }
        out.push(255);
    }
    Ok(out)
}

/// Cache key of a rendered table. `file:` paths keep their case (and include the file's modification time so that
/// edits reload); other specs are case-insensitive. A bare image stem also carries its file's time.
pub fn cache_key(spec: &str, discretization: Option<u32>) -> String {
    let t = spec.trim();
    let mtime = |p: Option<PathBuf>| {
        p.and_then(|p| std::fs::metadata(p).ok()?.modified().ok())
            .and_then(|m| m.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos())
    };
    let base = if let Some(name) = t.strip_prefix("file:") {
        let name = name.trim();
        format!("file:{name}@{}", mtime(find_file(name)))
    } else {
        let lower = t.to_ascii_lowercase();
        let builtin = lower == "f3d"
            || matches!(lower.as_str(), "turbo" | "coolwarm")
            || BUNDLED.iter().any(|(n, _)| *n == lower);
        if builtin || t.contains(',') { lower } else { format!("{lower}@{}", mtime(find_file(t))) }
    };
    format!("{base}|{}", discretization.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < tol)
    }

    #[test]
    fn bundled_maps_match_published_reference_values() {
        // matplotlib reference values (first and last entries of each map).
        let refs: [(&str, [f32; 3], [f32; 3]); 7] = [
            ("viridis", [0.267, 0.005, 0.329], [0.993, 0.906, 0.144]),
            ("plasma", [0.050, 0.030, 0.528], [0.940, 0.975, 0.131]),
            ("inferno", [0.001, 0.000, 0.014], [0.988, 0.998, 0.645]),
            ("magma", [0.001, 0.000, 0.014], [0.987, 0.991, 0.750]),
            ("cividis", [0.0, 0.135, 0.305], [0.996, 0.909, 0.218]),
            ("hot", [0.042, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ("seismic", [0.0, 0.0, 0.3], [0.5, 0.0, 0.0]),
        ];
        for (n, a, b) in refs {
            assert!(close(sample(n, 0.0).unwrap(), a, 0.02), "{n} start {:?}", sample(n, 0.0));
            assert!(close(sample(n, 1.0).unwrap(), b, 0.02), "{n} end {:?}", sample(n, 1.0));
        }
        // Mid-points: viridis(0.5) = #21918c, magma(0.5) = #b73779.
        assert!(close(sample("viridis", 0.5).unwrap(), [0.129, 0.569, 0.549], 0.02));
        assert!(close(sample("magma", 0.5).unwrap(), [0.716, 0.215, 0.475], 0.02));
        assert!(close(sample("seismic", 0.5).unwrap(), [1.0, 1.0, 1.0], 0.02));
        let s0 = sample("cubehelix", 0.0).unwrap();
        let s1 = sample("cubehelix", 1.0).unwrap();
        assert!(s0.iter().all(|v| *v < 0.05) && s1.iter().all(|v| *v > 0.95));
        assert!(sample("gist_earth", 0.0).unwrap().iter().all(|v| *v < 0.05));
    }

    #[test]
    fn all_named_maps_resolve() {
        for n in &NAMES[..12] {
            assert_eq!(lut_rgba8(n, None).unwrap().len(), 1024, "{n}");
        }
        assert!(close(sample("turbo", 0.0).unwrap(), [0.19, 0.07, 0.23], 0.13));
        assert!(lut_rgba8("nope", None).is_err());
        assert!(lut_rgba8("VIRIDIS", None).is_ok());
    }

    #[test]
    fn f3d_default_equals_its_documented_stops() {
        let doc = "0.0,rgb(0,0,0),0.4,rgb(230,0,0),0.8,rgb(230,230,0),1.0,rgb(255,255,255)";
        let a = lut_rgba8(doc, None).unwrap();
        let b = lut_rgba8("f3d", None).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((*x as i32 - *y as i32).abs() <= 2);
        }
    }

    #[test]
    fn custom_stops_interpolate_in_srgb() {
        let s = parse_stops("0,#000000,1,rgb(255,255,255)").unwrap();
        assert!(close(eval_stops(&s, 0.5), [0.5, 0.5, 0.5], 1e-6));
        let s = parse_stops("0,1,0,0,0.5,0,1,0,1,0,0,1").unwrap();
        assert_eq!(s.len(), 3);
        assert!(close(eval_stops(&s, 0.25), [0.5, 0.5, 0.0], 1e-6));
        assert!(close(eval_stops(&s, 1.0), [0.0, 0.0, 1.0], 1e-6));
        let lut = lut_rgba8("0,red,1,blue", None).unwrap();
        assert_eq!(&lut[0..4], &[255, 0, 0, 255]);
        assert_eq!(&lut[1020..1024], &[0, 0, 255, 255]);
    }

    #[test]
    fn stop_errors_are_reported() {
        assert!(parse_stops("2,#000000").is_err());
        assert!(parse_stops("0,#000000,1").is_err());
        assert!(parse_stops("0,notacolor,1,#fff").is_err());
        assert!(parse_stops("a,#000").is_err());
        assert!(parse_color("hsl(120,100%,50%)").is_some_and(|c| close(c, [0.0, 1.0, 0.0], 0.01)));
        assert!(parse_color("#fff").is_some());
    }

    #[test]
    fn image_files_are_found_by_path_name_and_stem() {
        let dir = std::env::temp_dir().join(format!("igv-cm-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut img = image::RgbImage::new(2, 3);
        img.put_pixel(0, 0, image::Rgb([255, 0, 0]));
        img.put_pixel(1, 0, image::Rgb([0, 0, 255]));
        img.save(dir.join("mymap.png")).unwrap();
        let dirs = vec![dir.clone()];
        assert!(find_file_in("mymap", &dirs).is_some());
        assert!(find_file_in("mymap.png", &dirs).is_some());
        assert!(find_file_in("missing", &dirs).is_none());
        let p = find_file_in("mymap", &dirs).unwrap();
        let spec = format!("file:{}", p.display());
        let lut = lut_rgba8(&spec, None).unwrap();
        assert_eq!(&lut[0..3], &[255, 0, 0]);
        assert_eq!(&lut[1020..1023], &[0, 0, 255]);
        assert!(lut_rgba8("file:definitely-not-here", None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_spec_falls_back_to_the_bundled_map() {
        for spec in ["file:viridis", "file:Viridis.PNG", "file:somewhere/inferno.png"] {
            assert_eq!(lut_rgba8(spec, None).unwrap().len(), 1024, "{spec}");
        }
        assert_eq!(lut_rgba8("file:viridis", None).unwrap(), lut_rgba8("viridis", None).unwrap());
        assert!(lut_rgba8("file:no_such_map_xyz", None).is_err());
    }

    #[test]
    fn current_directory_is_not_searched_for_stems() {
        let dir = std::env::temp_dir().join(format!("igv-cm-cwd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbImage::new(2, 1).save(dir.join("zzcwdmap.png")).unwrap();
        // An exact path works; a stem does not unless its directory is a search dir.
        assert!(find_file_in(&dir.join("zzcwdmap.png").to_string_lossy(), &[]).is_some());
        assert!(find_file_in("zzcwdmap", &[]).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_images_are_rejected() {
        let dir = std::env::temp_dir().join(format!("igv-cm-big-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tall.png");
        image::GrayImage::new(1, MAX_HEIGHT + 1).save(&p).unwrap();
        let e = open_limited(&p).unwrap_err();
        assert!(e.contains("too large"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_key_keeps_file_case_and_tracks_mtime() {
        assert_eq!(cache_key("VIRIDIS", None), cache_key("viridis", None));
        assert_ne!(cache_key("file:/A/b.png", None), cache_key("file:/a/b.png", None));
        assert_ne!(cache_key("viridis", Some(4)), cache_key("viridis", None));
        let dir = std::env::temp_dir().join(format!("igv-cm-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.png");
        image::RgbImage::new(2, 1).save(&p).unwrap();
        let spec = format!("file:{}", p.display());
        let k1 = cache_key(&spec, None);
        let f = std::fs::File::options().write(true).open(&p).unwrap();
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5)).unwrap();
        drop(f);
        assert_ne!(k1, cache_key(&spec, None));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discretization_quantises_into_bands() {
        let smooth = lut_rgba8("0,black,1,white", None).unwrap();
        let q = lut_rgba8("0,black,1,white", Some(4)).unwrap();
        let mut distinct: Vec<u8> = (0..LUT_SIZE).map(|i| q[i * 4]).collect();
        distinct.dedup();
        assert_eq!(distinct.len(), 4, "{distinct:?}");
        // Bands hold the colours at k / 3 and the ends are preserved.
        assert_eq!(&q[0..3], &[0, 0, 0]);
        assert_eq!(&q[1020..1023], &[255, 255, 255]);
        assert_eq!(distinct[1], 85);
        assert_eq!(lut_rgba8("0,black,1,white", Some(1)).unwrap()[1020], 0);
        assert_eq!(lut_rgba8("0,black,1,white", Some(0)).unwrap(), smooth);
    }
}
