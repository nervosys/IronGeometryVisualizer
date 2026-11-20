//! Golden-image comparison.

use crate::metric::{self, Score};
use igv_scene::Image;
use std::path::{Path, PathBuf};

/// Acceptance thresholds in CIE76 delta-E.
#[derive(Debug, Clone, Copy)]
pub struct Threshold {
    pub mean: f64,
    pub p99: f64,
}

impl Threshold {
    pub const fn new(mean: f64, p99: f64) -> Self {
        Self { mean, p99 }
    }
    pub fn scaled(self, k: f64) -> Self {
        Self { mean: self.mean * k, p99: self.p99 * k }
    }
}

pub fn blessing() -> bool {
    std::env::var("IGV_BLESS").is_ok_and(|v| !v.is_empty() && v != "0")
}

pub fn golden_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("golden")
}

pub fn is_software_adapter(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["llvmpipe", "lavapipe", "swiftshader", "software", "warp", "microsoft basic"].iter().any(|s| n.contains(s))
}

pub fn load_png(path: &Path) -> Result<Image, String> {
    let img = image::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?.to_rgba8();
    Ok(Image { width: img.width(), height: img.height(), rgba8: img.into_raw() })
}

pub fn save_png(path: &Path, img: &Image) -> Result<(), String> {
    use image::ImageEncoder;
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("mkdir {}: {e}", d.display()))?;
    }
    let rgb: Vec<u8> = img.rgba8.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let f = std::fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    image::codecs::png::PngEncoder::new_with_quality(
        std::io::BufWriter::new(f),
        image::codecs::png::CompressionType::Best,
        image::codecs::png::FilterType::Adaptive,
    )
    .write_image(&rgb, img.width, img.height, image::ExtendedColorType::Rgb8)
    .map_err(|e| format!("encode {}: {e}", path.display()))
}

pub enum Outcome {
    Pass(Score),
    Blessed,
    /// Mismatch on a software adapter without own goldens, downgraded by `IGV_REGRESS_SOFT_ADVISORY`.
    Advisory(String),
}

/// Compare `actual` with `golden/<set>/<case>.png`. For software rasterisers the `llvmpipe` golden set is used
/// when that directory exists; otherwise the `wgpu` goldens are used with 4x tolerance.
pub fn check(set: &str, adapter: &str, case: &str, actual: &Image, th: Threshold) -> Result<Outcome, String> {
    let mut set_dir = std::env::var("IGV_GOLDEN_SET").unwrap_or_else(|_| set.to_string());
    let mut th = th;
    let mut soft_fallback = false;
    if std::env::var_os("IGV_GOLDEN_SET").is_none() && is_software_adapter(adapter) && set == "wgpu" {
        if golden_root().join("llvmpipe").is_dir() {
            set_dir = "llvmpipe".into();
        } else {
            th = th.scaled(4.0);
            soft_fallback = true;
        }
    }
    let path = golden_root().join(&set_dir).join(format!("{case}.png"));
    if blessing() {
        save_png(&path, actual)?;
        println!("BLESSED {}", path.display());
        return Ok(Outcome::Blessed);
    }
    let golden = load_png(&path).map_err(|e| format!("{e} (run with IGV_BLESS=1 to create it)"))?;
    let out = crate::out_dir().join(&set_dir);
    let fail = |msg: String, map: Option<&[f64]>| -> String {
        let _ = save_png(&out.join(format!("{case}.actual.png")), actual);
        if let Some(m) = map {
            let _ = save_png(&out.join(format!("{case}.diff.png")), &metric::heatmap(actual.width, actual.height, m));
        }
        let _ = std::fs::copy(&path, out.join(format!("{case}.golden.png")));
        format!("{msg}; wrote {}", out.join(format!("{case}.actual.png")).display())
    };
    if (golden.width, golden.height) != (actual.width, actual.height) {
        return Err(fail(
            format!("size {}x{} != golden {}x{}", actual.width, actual.height, golden.width, golden.height),
            None,
        ));
    }
    let map = metric::delta_e_map(actual, &golden);
    let s = metric::score_map(&map);
    if s.mean <= th.mean && s.p99 <= th.p99 {
        return Ok(Outcome::Pass(s));
    }
    let msg = fail(
        format!(
            "mean dE {:.3} (max {:.3}), p99 dE {:.3} (max {:.3}), max {:.2}",
            s.mean, th.mean, s.p99, th.p99, s.max
        ),
        Some(&map),
    );
    if soft_fallback && std::env::var_os("IGV_REGRESS_SOFT_ADVISORY").is_some() {
        return Ok(Outcome::Advisory(msg));
    }
    Err(msg)
}
