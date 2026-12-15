//! Reference-image comparison (F3D `--reference` and `--reference-threshold`).
//!
//! F3D's `image::compare` is the structural similarity index (VTK's `vtkImageSSIM`) turned into an error: 0 for
//! identical images, growing towards 1, and exactly 1 when the sizes differ. This module computes the same kind of
//! number: a mean SSIM with an 11 x 11 Gaussian window (sigma 1.5, K1 = 0.01, K2 = 0.03, 8-bit range) over the
//! RGB channels, error = 1 - mean SSIM. The Gaussian window and constants are the standard SSIM ones; VTK's
//! exact border handling and the way it folds the per-channel maps into one number are not reproduced, so values
//! are close to F3D's, not identical (the default threshold 0.04 means "almost visually identical" in both).
//!
//! This is deliberately not `igv-regress`'s delta-E metric: that crate is a test harness, and the CLI must not depend
//! on it.

use crate::CommandError;
use igv_scene::Image;
use std::path::Path;

const WINDOW: usize = 11;
const SIGMA: f64 = 1.5;
const RANGE: f64 = 255.0;

fn kernel() -> [f64; WINDOW] {
    let mut k = [0.0; WINDOW];
    let c = (WINDOW / 2) as f64;
    for (i, v) in k.iter_mut().enumerate() {
        let d = i as f64 - c;
        *v = (-d * d / (2.0 * SIGMA * SIGMA)).exp();
    }
    let sum: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k
}

/// Separable Gaussian blur with clamped edges.
fn blur(src: &[f64], w: usize, h: usize, k: &[f64; WINDOW]) -> Vec<f64> {
    let r = (WINDOW / 2) as isize;
    let mut tmp = vec![0.0; src.len()];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut s = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let xx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                s += kv * row[xx];
            }
            tmp[y * w + x] = s;
        }
    }
    let mut out = vec![0.0; src.len()];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (i, kv) in k.iter().enumerate() {
                let yy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
                s += kv * tmp[yy * w + x];
            }
            out[y * w + x] = s;
        }
    }
    out
}

/// Mean SSIM of one channel of two equally sized images.
fn channel_ssim(a: &[f64], b: &[f64], w: usize, h: usize, k: &[f64; WINDOW]) -> f64 {
    let c1 = (0.01 * RANGE).powi(2);
    let c2 = (0.03 * RANGE).powi(2);
    let mul = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p * q).collect::<Vec<f64>>();
    let (mu_a, mu_b) = (blur(a, w, h, k), blur(b, w, h, k));
    let (e_aa, e_bb, e_ab) = (blur(&mul(a, a), w, h, k), blur(&mul(b, b), w, h, k), blur(&mul(a, b), w, h, k));
    let mut sum = 0.0;
    for i in 0..a.len() {
        let var_a = e_aa[i] - mu_a[i] * mu_a[i];
        let var_b = e_bb[i] - mu_b[i] * mu_b[i];
        let cov = e_ab[i] - mu_a[i] * mu_b[i];
        sum += ((2.0 * mu_a[i] * mu_b[i] + c1) * (2.0 * cov + c2))
            / ((mu_a[i] * mu_a[i] + mu_b[i] * mu_b[i] + c1) * (var_a + var_b + c2));
    }
    sum / a.len() as f64
}

/// F3D-style image error: 0 for identical images, towards 1 for very different ones, 1 when the sizes differ.
/// Alpha is ignored.
pub fn image_error(a: &Image, b: &Image) -> f64 {
    if (a.width, a.height) != (b.width, b.height) {
        return 1.0;
    }
    let (w, h) = (a.width as usize, a.height as usize);
    if w == 0 || h == 0 {
        return 0.0;
    }
    if a.rgba8 == b.rgba8 {
        return 0.0;
    }
    let k = kernel();
    let plane =
        |img: &Image, c: usize| img.rgba8.as_chunks::<4>().0.iter().map(|p| f64::from(p[c])).collect::<Vec<f64>>();
    let mean: f64 = (0..3).map(|c| channel_ssim(&plane(a, c), &plane(b, c), w, h, &k)).sum::<f64>() / 3.0;
    (1.0 - mean).max(0.0)
}

/// Read a PNG as RGBA8.
pub fn read_png(path: &Path) -> Result<Image, CommandError> {
    let img = image::open(path)
        .map_err(|e| CommandError::new("io_error", format!("cannot read reference image {}: {e}", path.display())))?
        .to_rgba8();
    Ok(Image { width: img.width(), height: img.height(), rgba8: img.into_raw() })
}

/// Compare `rendered` with the reference PNG, following F3D:
///
/// * a missing reference writes the rendering to `output` (when given) as the new reference, and fails;
/// * an error above `threshold` fails, after writing the rendering to `output` when given;
/// * otherwise returns the error.
pub fn check_reference(
    rendered: &Image,
    reference: &Path,
    threshold: f64,
    output: Option<&Path>,
) -> Result<f64, CommandError> {
    if !reference.exists() {
        return Err(match output {
            None => CommandError::new(
                "reference_missing",
                format!(
                    "Reference image {} does not exist, use the output option to output current rendering into an image file.",
                    reference.display()
                ),
            ),
            Some(out) => {
                crate::write_png(out, rendered)?;
                CommandError::new(
                    "reference_missing",
                    format!(
                        "Reference image {} does not exist, current rendering has been outputted to {}.",
                        reference.display(),
                        out.display()
                    ),
                )
            }
        });
    }
    let error = image_error(rendered, &read_png(reference)?);
    if error > threshold {
        let hint = match output {
            None => " Use the output option to be able to output the current rendering into an image file.".to_string(),
            Some(out) => {
                crate::write_png(out, rendered)?;
                format!(" The current rendering has been outputted to {}.", out.display())
            }
        };
        return Err(CommandError::new(
            "reference_mismatch",
            format!(
                "Current rendering difference with reference image: {error} is higher than the threshold of {threshold}.{hint}"
            ),
        ));
    }
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth gradient with some structure.
    fn pattern(w: u32, h: u32, shift: u8) -> Image {
        let mut rgba8 = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let v = ((x * 7 + y * 3) % 200) as u8;
                rgba8.extend_from_slice(&[v.wrapping_add(shift), v, 255 - v, 255]);
            }
        }
        Image { width: w, height: h, rgba8 }
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("igv-ref-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn identical_is_zero_different_is_large_size_mismatch_is_one() {
        let a = pattern(40, 30, 0);
        assert_eq!(image_error(&a, &a), 0.0);
        let mut noisy = a.clone();
        for (i, p) in noisy.rgba8.iter_mut().enumerate() {
            if i % 4 != 3 && i % 3 == 0 {
                *p = p.wrapping_add(60);
            }
        }
        let e = image_error(&a, &noisy);
        assert!(e > 0.04 && e <= 1.0, "{e}");
        let flat = Image { width: 40, height: 30, rgba8: [128, 128, 128, 255].repeat(1200) };
        assert!(image_error(&a, &flat) > 0.3);
        assert_eq!(image_error(&a, &pattern(41, 30, 0)), 1.0);
        let empty = Image { width: 0, height: 0, rgba8: vec![] };
        assert_eq!(image_error(&empty, &empty), 0.0);
    }

    #[test]
    fn a_tiny_difference_is_below_the_default_threshold() {
        let a = pattern(64, 64, 0);
        let mut b = a.clone();
        b.rgba8[0] = b.rgba8[0].wrapping_add(3);
        let e = image_error(&a, &b);
        assert!(e > 0.0 && e < 0.04, "{e}");
        assert_eq!(image_error(&a, &a), 0.0, "alpha only differences are ignored");
        let mut c = a.clone();
        c.rgba8[3] = 0;
        assert!(image_error(&a, &c).abs() < 1e-12);
    }

    #[test]
    fn reference_pass_fail_and_missing() {
        let d = tmp("check");
        let img = pattern(48, 32, 0);
        let reference = d.join("ref.png");
        let out = d.join("out.png");

        // Missing reference, no output: fails and writes nothing.
        let e = check_reference(&img, &reference, 0.04, None).unwrap_err();
        assert_eq!(e.code, "reference_missing");
        assert!(e.message.contains("does not exist"), "{e:?}");
        assert!(!out.exists());

        // Missing reference with output: the rendering becomes the new reference file, and it still fails.
        let e = check_reference(&img, &reference, 0.04, Some(&out)).unwrap_err();
        assert_eq!(e.code, "reference_missing");
        assert!(out.exists());
        std::fs::rename(&out, &reference).unwrap();

        // Same rendering passes.
        assert_eq!(check_reference(&img, &reference, 0.04, None).unwrap(), 0.0);

        // A different rendering fails, reports the error and writes the output when asked.
        let other = Image { width: 48, height: 32, rgba8: [10, 200, 30, 255].repeat(48 * 32) };
        let e = check_reference(&other, &reference, 0.04, Some(&out)).unwrap_err();
        assert_eq!(e.code, "reference_mismatch");
        assert!(e.message.contains("higher than the threshold of 0.04"), "{e:?}");
        assert_eq!(read_png(&out).unwrap().rgba8, other.rgba8);

        // The threshold decides: a loose one lets it through.
        assert!(check_reference(&other, &reference, 1.0, None).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }
}
