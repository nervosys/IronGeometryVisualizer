//! Scalar bar layout, shared by the GPU bar (the rectangle in `frame.misc4`), the window labels (drawn with egui by
//! igv-app) and the offscreen labels (burnt into the read-back image with [`igv_scene::text`]), so all three agree on
//! where the bar is and where its text goes.
//!
//! It follows F3D's `vtkScalarBarActor` setup (`vtkF3DRenderer::ConfigureScalarBarActorForColoring`): a horizontal
//! bar along the bottom of the view, the title `name (component)` above it and four labels between the two, centred
//! on the bar ends and its thirds, printed with VTK's default `%-#6.3g`. igv sizes the text a little larger than
//! F3D's (an integer multiple of the 5 x 7 font, about 2% of the shorter frame side) so it stays legible in small
//! frames.

use igv_scene::text::{self, Backing};
use igv_scene::{ColorComponent, Image};

pub use igv_scene::text::text_scale;

/// Number of value labels (F3D `SetNumberOfLabels(4)`).
pub const LABELS: usize = 4;

/// The bar gradient rectangle `[x, y, w, h]` in frame pixels (origin top left): 76% of the width, centred, a few
/// pixels above the bottom edge. The GPU draws a one pixel dark border around it.
pub fn bar_rect(width: u32, height: u32, font_scale: f32) -> [f32; 4] {
    let k = text_scale(width, height, font_scale) as f32;
    let (w, h) = (width as f32, height as f32);
    let margin = (h * 0.012).round().max(3.0);
    let bar_h = 6.0 * k + 2.0;
    let x = (w * 0.12).round();
    let bw = (w * 0.88).round() - x;
    [x, h - margin - bar_h, bw.max(1.0), bar_h]
}

/// F3D's scalar bar title: the array name and the component, `U (Magnitude)`, `U (Component #1)`.
pub fn title(name: &str, component: ColorComponent) -> String {
    let comp = match component {
        ColorComponent::Magnitude => "Magnitude".to_string(),
        ColorComponent::Index(i) => format!("Component #{i}"),
        ColorComponent::Direct => "Direct Scalars".to_string(),
    };
    format!("{name} ({comp})")
}

/// A value as C `printf("%#.3g")`, VTK's default scalar bar label format (`%-#6.3g` without the padding): three
/// significant digits, trailing zeros and the decimal point kept, an exponent below 1e-4 or from 1e3 up.
/// `-0` prints as `0.00`.
pub fn format_label(v: f64) -> String {
    const P: i32 = 3;
    if !v.is_finite() {
        return if v.is_nan() {
            "nan".into()
        } else if v > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    if v == 0.0 {
        return "0.00".into();
    }
    // The exponent after rounding to P significant digits decides the style, as in C.
    let e = format!("{:.*e}", (P - 1) as usize, v);
    let (mant, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let x: i32 = exp.parse().unwrap_or(0);
    if !(-4..P).contains(&x) {
        format!("{mant}e{}{:02}", if x < 0 { '-' } else { '+' }, x.abs())
    } else {
        let d = (P - 1 - x) as usize;
        let s = format!("{v:.d$}");
        if d == 0 { s + "." } else { s }
    }
}

/// The label values: the range ends and the points between them, evenly spaced (VTK `ConfigureTicks`).
pub fn label_values(lo: f64, hi: f64) -> [f64; LABELS] {
    std::array::from_fn(|i| lo + (hi - lo) * i as f64 / (LABELS - 1) as f64)
}

/// One line of scalar bar text: horizontally centred on `x`, its baseline (the bottom of the capitals) at
/// `baseline`, both in frame pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct BarLabel {
    pub text: String,
    pub x: f32,
    pub baseline: f32,
}

/// Where the scalar bar and its text go in a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarBarLayout {
    /// The gradient rectangle `[x, y, w, h]`, frame pixels, as [`bar_rect`].
    pub rect: [f32; 4],
    /// Integer font scale: capitals are `7 * scale` pixels tall.
    pub scale: u32,
    pub title: BarLabel,
    /// Value labels, low to high, left to right.
    pub ticks: Vec<BarLabel>,
}

impl ScalarBarLayout {
    /// Lay out the bar of a `width` x `height` frame for the colouring range `lo..hi` and the given title.
    pub fn new(title: String, lo: f64, hi: f64, width: u32, height: u32, font_scale: f32) -> Self {
        let rect = bar_rect(width, height, font_scale);
        let scale = text_scale(width, height, font_scale);
        let k = scale as f32;
        // Labels just above the bar's border; the title above them with room for its descenders.
        let label_base = rect[1] - (2.0 * k + 1.0);
        let title_base = label_base - text::CAP as f32 * k - (k + 1.0) - 2.0 * k;
        let ticks = label_values(lo, hi)
            .iter()
            .enumerate()
            .map(|(i, &v)| BarLabel {
                text: format_label(v),
                x: rect[0] + rect[2] * i as f32 / (LABELS - 1) as f32,
                baseline: label_base,
            })
            .collect();
        let title = BarLabel { text: title, x: rect[0] + rect[2] * 0.5, baseline: title_base };
        Self { rect, scale, title, ticks }
    }

    /// Cap height of the text in frame pixels.
    pub fn cap_height(&self) -> f32 {
        (text::CAP * self.scale) as f32
    }

    /// The title and the value labels.
    pub fn labels(&self) -> impl Iterator<Item = &BarLabel> {
        std::iter::once(&self.title).chain(self.ticks.iter())
    }

    /// Burn the text into a finished frame of the size this layout was made for: `color` (sRGB) glyphs with a
    /// contrasting outline, so they read over dark and light backgrounds and over the model alike.
    pub fn stamp(&self, image: &mut Image, color: [f32; 3]) {
        let fg = text::srgb8(color);
        let outline = text::contrast(color);
        for l in self.labels() {
            stamp_text(image, l, self.scale, fg, outline);
        }
    }
}

/// One label, horizontally centred on its anchor but kept (with its outline) inside the frame when it fits.
fn stamp_text(image: &mut Image, l: &BarLabel, k: u32, fg: [u8; 3], outline: [u8; 3]) {
    let r = i64::from((k / 2).max(1));
    let tw = i64::from(text::text_width(&l.text, k));
    if tw == 0 {
        return;
    }
    let mut left = (f64::from(l.x) - tw as f64 / 2.0).round() as i64;
    left = left.min(i64::from(image.width) - r - tw).max(r);
    let top = l.baseline.round() as i64 - i64::from(text::CAP * k);
    text::stamp(image, &l.text, left, top, k, fg, Backing::Outline(outline));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(lo: f64, hi: f64) -> Vec<String> {
        label_values(lo, hi).iter().map(|&v| format_label(v)).collect()
    }

    #[test]
    fn labels_print_like_vtk() {
        assert_eq!(texts(0.0, 1.0), ["0.00", "0.333", "0.667", "1.00"]);
        assert_eq!(texts(f64::from(-160.7f32), f64::from(58.6f32)), ["-161.", "-87.6", "-14.5", "58.6"]);
        assert_eq!(texts(1e-6, 3e-6), ["1.00e-06", "1.67e-06", "2.33e-06", "3.00e-06"]);
        assert_eq!(texts(12000.0, 98000.0), ["1.20e+04", "4.07e+04", "6.93e+04", "9.80e+04"]);
        assert_eq!(texts(-1.0, 1.0), ["-1.00", "-0.333", "0.333", "1.00"]);
        // Rounding up into the next decade switches style as C does; tiny and -0 values.
        assert_eq!(format_label(999.7), "1.00e+03");
        assert_eq!(format_label(99.96), "100.");
        assert_eq!(format_label(0.0001), "0.000100");
        assert_eq!(format_label(0.00001), "1.00e-05");
        assert_eq!(format_label(-0.0), "0.00");
        assert_eq!(format_label(f64::NAN), "nan");
    }

    #[test]
    fn titles_name_the_component() {
        assert_eq!(title("U", ColorComponent::Magnitude), "U (Magnitude)");
        assert_eq!(title("U", ColorComponent::Index(1)), "U (Component #1)");
        assert_eq!(title("particle time", ColorComponent::from_option(None)), "particle time (Magnitude)");
    }

    #[test]
    fn layout_hangs_off_the_bar() {
        let l = ScalarBarLayout::new("U (Magnitude)".into(), 0.0, 1.0, 320, 200, 1.0);
        let [x, y, w, h] = l.rect;
        assert_eq!(l.rect, bar_rect(320, 200, 1.0));
        assert_eq!((x, w), (38.0, 244.0));
        // Horizontal along the bottom, inside the frame.
        assert!(w > 4.0 * h && y + h < 200.0 && y + h > 190.0, "{:?}", l.rect);
        // Ticks at the bar ends and thirds, just above it; the title centred above the ticks, clear of them.
        let xs: Vec<f32> = l.ticks.iter().map(|t| t.x).collect();
        assert_eq!(xs, [x, x + w / 3.0, x + 2.0 * w / 3.0, x + w]);
        for t in &l.ticks {
            assert!(t.baseline < y && t.baseline > y - 6.0, "{t:?}");
        }
        assert_eq!(l.title.x, x + w / 2.0);
        assert!(l.title.baseline + 2.0 * l.scale as f32 <= l.ticks[0].baseline - l.cap_height());
        // Text grows with the frame; the bar keeps its proportions.
        let big = ScalarBarLayout::new("t".into(), 0.0, 1.0, 1280, 720, 1.0);
        assert_eq!(big.scale, 2);
        assert_eq!(big.rect[2], (1280.0f32 * 0.88).round() - (1280.0f32 * 0.12).round());
        assert_eq!(ScalarBarLayout::new("t".into(), 0.0, 1.0, 1280, 720, 2.0).scale, 4);
    }

    #[test]
    fn stamp_draws_outlined_text_inside_the_frame() {
        let (w, h) = (320u32, 200u32);
        let l = ScalarBarLayout::new("U (Magnitude)".into(), 0.0, 1.0, w, h, 1.0);
        let mut img = Image::new(w, h);
        for px in img.rgba8.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[128, 128, 128, 255]);
        }
        l.stamp(&mut img, [1.0, 1.0, 1.0]);
        let at = |x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            [img.rgba8[i], img.rgba8[i + 1], img.rgba8[i + 2]]
        };
        let (mut white, mut dark) = (0, 0);
        let mut changed_outside = 0;
        let top = (l.title.baseline - l.cap_height() - 2.0) as u32;
        for y in 0..h {
            for x in 0..w {
                let c = at(x, y);
                if c == [128; 3] {
                    continue;
                }
                if y < top || y >= l.rect[1] as u32 {
                    changed_outside += 1;
                }
                if c == [255; 3] {
                    white += 1;
                } else if c[0] < 40 {
                    dark += 1;
                }
            }
        }
        assert_eq!(changed_outside, 0, "text drawn outside the label band");
        assert!(white > 150 && dark > white, "white {white} dark {dark}");
        // A dark font colour gets a light outline; the first label stays inside a narrow frame.
        let mut light = Image::new(60, 40);
        ScalarBarLayout::new("x".into(), 1e-6, 3e-6, 60, 40, 1.0).stamp(&mut light, [0.0, 0.0, 0.0]);
        assert!(light.rgba8.as_chunks::<4>().0.contains(&[255, 255, 255, 217]));
        assert!(light.rgba8.as_chunks::<4>().0.contains(&[0, 0, 0, 255]));
    }
}
