//! Perceptual image metric: per-pixel CIE76 delta-E (Euclidean distance in CIE L*a*b*, D65), alpha ignored.

use igv_scene::Image;

#[derive(Debug, Clone, Copy)]
pub struct Score {
    /// Mean delta-E over all pixels.
    pub mean: f64,
    /// 99th percentile delta-E.
    pub p99: f64,
    /// Largest delta-E.
    pub max: f64,
}

fn srgb_to_linear(v: u8) -> f64 {
    let c = f64::from(v) / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn lab(p: &[u8]) -> [f64; 3] {
    let (r, g, b) = (srgb_to_linear(p[0]), srgb_to_linear(p[1]), srgb_to_linear(p[2]));
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let f = |t: f64| if t > 216.0 / 24389.0 { t.cbrt() } else { (24389.0 / 27.0 * t + 16.0) / 116.0 };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Per-pixel delta-E map. Images must have equal dimensions.
pub fn delta_e_map(a: &Image, b: &Image) -> Vec<f64> {
    assert_eq!((a.width, a.height), (b.width, b.height), "image sizes differ");
    a.rgba8
        .chunks_exact(4)
        .zip(b.rgba8.chunks_exact(4))
        .map(|(p, q)| {
            if p[..3] == q[..3] {
                return 0.0;
            }
            let (l1, l2) = (lab(p), lab(q));
            ((l1[0] - l2[0]).powi(2) + (l1[1] - l2[1]).powi(2) + (l1[2] - l2[2]).powi(2)).sqrt()
        })
        .collect()
}

pub fn score_map(map: &[f64]) -> Score {
    if map.is_empty() {
        return Score { mean: 0.0, p99: 0.0, max: 0.0 };
    }
    let mut sorted = map.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len() as f64 * 0.99).ceil() as usize).clamp(1, sorted.len()) - 1;
    Score { mean: map.iter().sum::<f64>() / map.len() as f64, p99: sorted[idx], max: *sorted.last().unwrap() }
}

pub fn compare(a: &Image, b: &Image) -> Score {
    score_map(&delta_e_map(a, b))
}

/// Heat-map of a delta-E map: black (0) through red to yellow/white (>= 20).
pub fn heatmap(width: u32, height: u32, map: &[f64]) -> Image {
    let mut rgba8 = Vec::with_capacity(map.len() * 4);
    for &d in map {
        let t = (d / 20.0).clamp(0.0, 1.0);
        let r = (t * 2.0).min(1.0);
        let g = ((t - 0.5) * 2.0).max(0.0);
        let b = ((t - 0.9) * 10.0).max(0.0);
        rgba8.extend_from_slice(&[(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]);
    }
    Image { width, height, rgba8 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(c: [u8; 3]) -> Image {
        Image { width: 4, height: 4, rgba8: (0..16).flat_map(|_| [c[0], c[1], c[2], 255]).collect() }
    }

    #[test]
    fn identical_is_zero_and_black_white_is_100() {
        assert_eq!(compare(&solid([10, 20, 30]), &solid([10, 20, 30])).max, 0.0);
        let s = compare(&solid([0, 0, 0]), &solid([255, 255, 255]));
        assert!((s.mean - 100.0).abs() < 0.1, "{s:?}");
    }
}
