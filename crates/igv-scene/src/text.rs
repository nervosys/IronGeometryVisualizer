//! Text burnt into offscreen frames (the scalar bar and `--axes-grid` labels, the `--filename` line): a small bitmap
//! font and [`stamp`], which draws a line of it into an [`Image`] at an integer scale. Printable ASCII, 5 x 7 pixel
//! glyphs on a 6 pixel advance, with two descender rows below the baseline.
//!
//! The glyph table was drawn for igv (MIT OR Apache-2.0); it is not derived from any existing font.

use crate::{Camera, Image, RenderOptions, Scene};
use glam::DVec4;

/// Glyph columns.
pub const W: u32 = 5;
/// Rows above the baseline (the cap height).
pub const CAP: u32 = 7;
/// Rows in a glyph including the descender.
pub const H: u32 = 9;
/// Horizontal advance per character.
pub const ADVANCE: u32 = 6;

/// One row per entry, bit 4 the leftmost column, rows top to bottom; characters 32 (space) to 126 (`~`).
const GLYPHS: [[u8; H as usize]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // space
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00, 0x00], // !
    [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // "
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A, 0x00, 0x00], // #
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04, 0x00, 0x00], // $
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03, 0x00, 0x00], // %
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D, 0x00, 0x00], // &
    [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // quote
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00, 0x00], // (
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00, 0x00], // )
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00, 0x00, 0x00], // *
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x00, 0x00], // +
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08, 0x00], // ,
    [0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00, 0x00, 0x00], // -
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00, 0x00], // .
    [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00, 0x00, 0x00], // /
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E, 0x00, 0x00], // 0
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00], // 1
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F, 0x00, 0x00], // 2
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E, 0x00, 0x00], // 3
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02, 0x00, 0x00], // 4
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E, 0x00, 0x00], // 5
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E, 0x00, 0x00], // 6
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08, 0x00, 0x00], // 7
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E, 0x00, 0x00], // 8
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C, 0x00, 0x00], // 9
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00, 0x00, 0x00], // :
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08, 0x00, 0x00], // ;
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00], // <
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x00], // =
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08, 0x00, 0x00], // >
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04, 0x00, 0x00], // ?
    [0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E, 0x00, 0x00], // @
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00, 0x00], // A
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E, 0x00, 0x00], // B
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E, 0x00, 0x00], // C
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C, 0x00, 0x00], // D
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F, 0x00, 0x00], // E
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10, 0x00, 0x00], // F
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F, 0x00, 0x00], // G
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00, 0x00], // H
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00], // I
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C, 0x00, 0x00], // J
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11, 0x00, 0x00], // K
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F, 0x00, 0x00], // L
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11, 0x00, 0x00], // M
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x00, 0x00], // N
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00, 0x00], // O
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10, 0x00, 0x00], // P
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D, 0x00, 0x00], // Q
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11, 0x00, 0x00], // R
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E, 0x00, 0x00], // S
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // T
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00, 0x00], // U
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00, 0x00], // V
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A, 0x00, 0x00], // W
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11, 0x00, 0x00], // X
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // Y
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F, 0x00, 0x00], // Z
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E, 0x00, 0x00], // [
    [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00, 0x00, 0x00], // backslash
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E, 0x00, 0x00], // ]
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ^
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F, 0x00], // _
    [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // `
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F, 0x00, 0x00], // a
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E, 0x00, 0x00], // b
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E, 0x00, 0x00], // c
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F, 0x00, 0x00], // d
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E, 0x00, 0x00], // e
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x00, 0x00], // f
    [0x00, 0x00, 0x0F, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E], // g
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11, 0x00, 0x00], // h
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00], // i
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // j
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12, 0x00, 0x00], // k
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00], // l
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11, 0x00, 0x00], // m
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11, 0x00, 0x00], // n
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E, 0x00, 0x00], // o
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x1E, 0x10, 0x10], // p
    [0x00, 0x00, 0x0F, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x01], // q
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10, 0x00, 0x00], // r
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E, 0x00, 0x00], // s
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06, 0x00, 0x00], // t
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D, 0x00, 0x00], // u
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00, 0x00], // v
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A, 0x00, 0x00], // w
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00, 0x00], // x
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E], // y
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F, 0x00, 0x00], // z
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02, 0x00, 0x00], // {
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00], // |
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08, 0x00, 0x00], // }
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00, 0x00], // ~
];

/// The rows of `c`; characters outside printable ASCII draw as `?`.
pub fn glyph(c: char) -> &'static [u8; H as usize] {
    let i = c as u32;
    let i = if (32..127).contains(&i) { i } else { u32::from(b'?') };
    &GLYPHS[(i - 32) as usize]
}

/// Whether pixel (`col`, `row`) of `c` is set.
pub fn pixel(c: char, col: u32, row: u32) -> bool {
    col < W && row < H && glyph(c)[row as usize] >> (W - 1 - col) & 1 == 1
}

/// Width in pixels of `text` at integer `scale` (no trailing gap).
pub fn text_width(text: &str, scale: u32) -> u32 {
    let n = text.chars().count() as u32;
    if n == 0 { 0 } else { (n * ADVANCE - (ADVANCE - W)) * scale }
}

/// Integer text scale for a `width` x `height` frame: one font pixel per 400 frame pixels of the shorter side,
/// times `--font-scale`, at least 1.
pub fn text_scale(width: u32, height: u32, font_scale: f32) -> u32 {
    let fs = if font_scale.is_finite() && font_scale > 0.0 { font_scale } else { 1.0 };
    ((width.min(height) as f32 / 400.0 * fs).round() as u32).max(1)
}

/// Whether any character of `text` has ink below the baseline.
pub fn has_descender(text: &str) -> bool {
    text.chars().any(|c| glyph(c)[CAP as usize..].iter().any(|r| *r != 0))
}

/// sRGB floats in [0, 1] to bytes.
pub fn srgb8(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
}

/// Black or white, whichever contrasts with the sRGB colour `c`.
pub fn contrast(c: [f32; 3]) -> [u8; 3] {
    let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    if lum > 0.5 { [0, 0, 0] } else { [255, 255, 255] }
}

/// What goes behind stamped glyphs so they read over any background.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Backing {
    /// A ring of this colour (85% opaque) around the glyphs, `max(scale / 2, 1)` pixels wide.
    Outline([u8; 3]),
    /// A straight-alpha RGBA rectangle under the text, padded by this many pixels (F3D's overlay backdrop). It
    /// covers the capitals, and the descender rows only when the text has descenders.
    Box([u8; 4], u32),
}

/// Over-composite straight-alpha `rgb` at coverage `a` onto pixel `px`.
pub fn blend(px: &mut [u8], rgb: [u8; 3], a: f32) {
    let pa = f32::from(px[3]) / 255.0;
    let oa = a + pa * (1.0 - a);
    if oa <= 0.0 {
        return;
    }
    for c in 0..3 {
        let v = (f32::from(rgb[c]) * a + f32::from(px[c]) * pa * (1.0 - a)) / oa;
        px[c] = v.round().clamp(0.0, 255.0) as u8;
    }
    px[3] = (oa * 255.0).round().clamp(0.0, 255.0) as u8;
}

/// Draw one line of `text` into `image` at integer `scale`: the left edge of the first glyph at `left` and the top
/// of the capitals at `cap_top`, frame pixels, glyphs in `fg` over `backing`. Pixels outside the frame are skipped.
pub fn stamp(image: &mut Image, text: &str, left: i64, cap_top: i64, scale: u32, fg: [u8; 3], backing: Backing) {
    let k = scale.max(1);
    let (iw, ih) = (i64::from(image.width), i64::from(image.height));
    let tw = i64::from(text_width(text, k));
    if tw == 0 || image.rgba8.len() as i64 != iw * ih * 4 {
        return;
    }
    let th = i64::from(H * k);
    // Room around the glyph cell for the outline or the box padding.
    let r = match backing {
        Backing::Outline(_) => i64::from((k / 2).max(1)),
        Backing::Box(_, pad) => i64::from(pad),
    };
    let (bw, bh) = (tw + 2 * r, th + 2 * r);
    let mut ink = vec![false; (bw * bh) as usize];
    for (ci, ch) in text.chars().enumerate() {
        let x0 = ci as i64 * i64::from(ADVANCE * k);
        for row in 0..H {
            for col in 0..W {
                if !pixel(ch, col, row) {
                    continue;
                }
                for dy in 0..i64::from(k) {
                    for dx in 0..i64::from(k) {
                        let x = r + x0 + i64::from(col * k) + dx;
                        let y = r + i64::from(row * k) + dy;
                        ink[(y * bw + x) as usize] = true;
                    }
                }
            }
        }
    }
    let inked = |x: i64, y: i64| x >= 0 && y >= 0 && x < bw && y < bh && ink[(y * bw + x) as usize];
    let box_h = if has_descender(text) { bh } else { i64::from(CAP * k) + 2 * r };
    for by in 0..bh {
        let y = cap_top - r + by;
        if y < 0 || y >= ih {
            continue;
        }
        for bx in 0..bw {
            let x = left - r + bx;
            if x < 0 || x >= iw {
                continue;
            }
            let i = ((y * iw + x) * 4) as usize;
            let px = &mut image.rgba8[i..i + 4];
            match backing {
                Backing::Box(c, _) if by < box_h => blend(px, [c[0], c[1], c[2]], f32::from(c[3]) / 255.0),
                _ => {}
            }
            if inked(bx, by) {
                blend(px, fg, 1.0);
            } else if let Backing::Outline(o) = backing
                && (-r..=r).any(|dy| (-r..=r).any(|dx| inked(bx + dx, by + dy)))
            {
                blend(px, o, 0.85);
            }
        }
    }
}

/// A world-space [`crate::Annotation`] projected onto screen pixels (origin top-left).
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedAnnotation {
    pub id: String,
    pub label: String,
    pub screen_pos: [f32; 2],
    pub color: [u8; 3],
    pub caveat: Option<String>,
}

/// Project every [`crate::Annotation`] in `scene` that falls inside the camera frustum into pixel coordinates.
pub fn project_annotations(scene: &Scene, camera: &Camera, width: u32, height: u32) -> Vec<ProjectedAnnotation> {
    if scene.annotations.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let mut bounds = scene.bounds();
    for a in &scene.annotations {
        bounds.grow(a.position);
    }
    let (near, far) = camera.clip_planes(&bounds);
    let aspect = f64::from(width) / f64::from(height);
    let vp = camera.proj(aspect, near, far) * camera.view();
    let mut out = Vec::with_capacity(scene.annotations.len());
    for a in &scene.annotations {
        let p = vp * DVec4::new(a.position[0], a.position[1], a.position[2], 1.0);
        if !p.is_finite() || p.w <= 1e-9 {
            continue;
        }
        let ndc = p.truncate() / p.w;
        // Reverse-Z maps near -> 1 and far -> 0.
        if !(-1.05..=1.05).contains(&ndc.x) || !(-1.05..=1.05).contains(&ndc.y) || !(0.0..=1.0).contains(&ndc.z) {
            continue;
        }
        let sx = ((ndc.x * 0.5 + 0.5) * f64::from(width)) as f32;
        let sy = ((0.5 - ndc.y * 0.5) * f64::from(height)) as f32;
        out.push(ProjectedAnnotation {
            id: a.id.clone(),
            label: a.label.clone(),
            screen_pos: [sx, sy],
            color: srgb8([a.color[0], a.color[1], a.color[2]]),
            caveat: a.caveat.clone(),
        });
    }
    out
}

/// Draw a small filled marker dot with a 1-pixel dark border at `(cx, cy)`.
fn stamp_marker(image: &mut Image, cx: i64, cy: i64, radius: i64, rgb: [u8; 3]) {
    let (iw, ih) = (i64::from(image.width), i64::from(image.height));
    if image.rgba8.len() as i64 != iw * ih * 4 {
        return;
    }
    let r_out = radius + 1;
    for dy in -r_out..=r_out {
        let y = cy + dy;
        if y < 0 || y >= ih {
            continue;
        }
        for dx in -r_out..=r_out {
            let x = cx + dx;
            if x < 0 || x >= iw {
                continue;
            }
            let d2 = dx * dx + dy * dy;
            let i = ((y * iw + x) * 4) as usize;
            if d2 <= radius * radius {
                blend(&mut image.rgba8[i..i + 4], rgb, 1.0);
            } else if d2 <= r_out * r_out {
                blend(&mut image.rgba8[i..i + 4], [15, 15, 18], 0.92);
            }
        }
    }
}

/// Truncate `text` with `...` so its pixel width at `scale` fits inside `max_w`.
fn fit_text(text: &str, scale: u32, max_w: u32) -> String {
    if text_width(text, scale) <= max_w {
        return text.to_string();
    }
    let adv = (ADVANCE * scale).max(1);
    let max_chars = (max_w / adv) as usize;
    if max_chars <= 3 {
        return text.chars().take(max_chars.max(1)).collect();
    }
    let mut s: String = text.chars().take(max_chars - 3).collect();
    s.push_str("...");
    s
}

/// Burn `scene.annotations` (at their projected 3D positions) and `scene.banners` (warning banners at top)
/// into an offscreen [`Image`]. No-op when both lists are empty.
pub fn stamp_scene_overlays(image: &mut Image, scene: &Scene, camera: &Camera, options: &RenderOptions) {
    if scene.banners.is_empty() && scene.annotations.is_empty() {
        return;
    }
    let k = text_scale(image.width, image.height, options.font_scale);
    let pad = 2 * k + 1;
    let iw = i64::from(image.width);
    let ih = i64::from(image.height);
    let avail_w = image.width.saturating_sub(2 * pad + 8).max(ADVANCE * k);

    // 1. World-space 3D annotations (e.g. Physicality findings).
    for ann in project_annotations(scene, camera, image.width, image.height) {
        let cx = ann.screen_pos[0].round() as i64;
        let cy = ann.screen_pos[1].round() as i64;
        let radius = i64::from((2 * k).max(2));
        stamp_marker(image, cx, cy, radius, ann.color);
        let text = fit_text(&ann.label, k, avail_w);
        let tw = i64::from(text_width(&text, k));
        let left = (cx + radius + i64::from(pad) + 2).min(iw - i64::from(pad) - tw).max(i64::from(pad));
        let top = (cy - i64::from(CAP * k) / 2).min(ih - i64::from(H * k + pad)).max(i64::from(pad));
        stamp(image, &text, left, top, k, ann.color, Backing::Box([18, 20, 26, 224], pad));
        if let Some(cav) = &ann.caveat {
            let ct = fit_text(cav, k, avail_w);
            let ctop = top + i64::from(H * k + 2 * pad + 1);
            if ctop + i64::from(CAP * k) < ih {
                let ctw = i64::from(text_width(&ct, k));
                let cleft = left.min(iw - i64::from(pad) - ctw).max(i64::from(pad));
                stamp(image, &ct, cleft, ctop, k, [255, 220, 102], Backing::Box([48, 32, 8, 224], pad));
            }
        }
    }

    // 2. Caveat / warning banners stacked near the top of the frame.
    let mut y = if options.filename { i64::from(4 * k + pad + H * k + 2 * pad + 2) } else { i64::from(4 * k + pad) };
    for banner in &scene.banners {
        if y + i64::from(CAP * k) >= ih {
            break;
        }
        let line = fit_text(banner, k, avail_w);
        let tw = i64::from(text_width(&line, k));
        let left = ((iw - tw) / 2).min(iw - i64::from(pad) - tw).max(i64::from(pad));
        stamp(image, &line, left, y, k, [255, 224, 102], Backing::Box([48, 32, 8, 232], pad));
        y += i64::from(H * k + 2 * pad + 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(w: u32, h: u32) -> Image {
        let mut img = Image::new(w, h);
        for px in img.rgba8.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[128, 128, 128, 255]);
        }
        img
    }

    /// Pixels that are no longer the grey background.
    fn changed(img: &Image) -> Vec<(u32, u32)> {
        let w = img.width;
        img.rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, p)| **p != [128, 128, 128, 255])
            .map(|(i, _)| (i as u32 % w, i as u32 / w))
            .collect()
    }

    fn at(img: &Image, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * img.width + x) * 4) as usize;
        [img.rgba8[i], img.rgba8[i + 1], img.rgba8[i + 2]]
    }

    fn extent(px: &[(u32, u32)]) -> (u32, u32, u32, u32) {
        let xs = px.iter().map(|p| p.0);
        let ys = px.iter().map(|p| p.1);
        (xs.clone().min().unwrap(), xs.max().unwrap(), ys.clone().min().unwrap(), ys.max().unwrap())
    }

    #[test]
    fn stamp_places_glyphs_and_backing() {
        // "1" at scale 2 with its cap top at (10, 5): the stem is glyph column 2 (pixels 4..6), rows 0..7.
        let mut img = grey(40, 30);
        stamp(&mut img, "1", 10, 5, 2, [255, 0, 0], Backing::Outline([0, 0, 0]));
        assert_eq!(at(&img, 14, 5), [255, 0, 0]);
        assert_eq!(at(&img, 15, 5 + 13), [255, 0, 0]);
        // The outline is one pixel wide at scale 2 and hugs the glyphs.
        let px = changed(&img);
        let (x0, x1, y0, y1) = extent(&px);
        assert!(x0 >= 9 && x1 <= 10 + 10 && y0 >= 4 && y1 <= 5 + 14, "{px:?}");
        assert!(px.iter().any(|&(x, y)| at(&img, x, y) == [19, 19, 19]));
        // A box covers the padded cap box (no descenders) and the text sits on top of it.
        let mut boxed = grey(40, 30);
        stamp(&mut boxed, "12", 6, 6, 1, [255, 255, 255], Backing::Box([0, 0, 0, 255], 2));
        assert_eq!(extent(&changed(&boxed)), (4, 6 + text_width("12", 1) + 1, 4, 6 + CAP + 1));
        assert_eq!(at(&boxed, 4, 4), [0, 0, 0]);
        assert_eq!(at(&boxed, 6 + 2, 6), [255, 255, 255]);
        // Descenders extend the box; text running off the frame is clipped.
        let mut g = grey(40, 30);
        stamp(&mut g, "g", 6, 6, 1, [255, 255, 255], Backing::Box([0, 0, 0, 255], 2));
        assert_eq!(extent(&changed(&g)).3, 6 + H + 1);
        let mut edge = grey(10, 10);
        stamp(&mut edge, "WWWW", -8, -3, 1, [255, 255, 255], Backing::Outline([0, 0, 0]));
        assert!(!changed(&edge).is_empty());
        assert!(has_descender("sphere.stl") && !has_descender("X 0.25"));
        assert_eq!(text_scale(320, 200, 1.0), 1);
        assert_eq!(text_scale(1280, 720, 2.0), 4);
        assert_eq!(text_scale(10, 10, f32::NAN), 1);
        assert_eq!(contrast([1.0; 3]), [0, 0, 0]);
        assert_eq!(srgb8([0.5, 2.0, -1.0]), [128, 255, 0]);
    }

    fn art(c: char) -> Vec<String> {
        (0..H).map(|r| (0..W).map(|k| if pixel(c, k, r) { '#' } else { '.' }).collect()).collect()
    }

    #[test]
    fn glyphs_read_as_their_characters() {
        assert_eq!(art('1')[..CAP as usize], ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."]);
        assert_eq!(art('e')[2..CAP as usize], [".###.", "#...#", "#####", "#....", ".###."]);
        // Descenders sit below the baseline; digits and capitals do not use those rows.
        assert_eq!(art('g')[8], ".###.");
        for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.+-".chars() {
            assert!(glyph(c)[CAP as usize..].iter().all(|r| *r == 0), "{c}");
        }
        // Every printable character except space has ink; unknown characters fall back to '?'.
        for i in 33u8..127 {
            assert!(glyph(char::from(i)).iter().any(|r| *r != 0), "{}", char::from(i));
        }
        assert_eq!(glyph('é'), glyph('?'));
        assert_eq!(text_width("", 2), 0);
        assert_eq!(text_width("ab", 1), 11);
        assert_eq!(text_width("ab", 3), 33);
    }

    #[test]
    fn scene_overlays_stamp_banners_and_projected_annotations() {
        let mut scene = Scene::new("ann");
        scene.annotations.push(crate::Annotation {
            id: "f1".into(),
            label: "stress 42 MPa".into(),
            position: [0.0, 0.0, 0.0],
            color: [1.0, 0.25, 0.15, 1.0],
            caveat: Some("MESH-DEPENDENT".into()),
        });
        // Behind the camera: must not project.
        scene.annotations.push(crate::Annotation {
            id: "f_behind".into(),
            label: "behind".into(),
            position: [0.0, 0.0, 10.0],
            color: [0.2, 0.8, 1.0, 1.0],
            caveat: None,
        });
        scene.banners.push("PREDICTED: not a verified solve".into());

        let cam = Camera {
            eye: [0.0, 0.0, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            projection: crate::Projection::Perspective { fov_y_deg: 40.0 },
        };
        let projected = project_annotations(&scene, &cam, 320, 200);
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].id, "f1");
        assert!((projected[0].screen_pos[0] - 160.0).abs() < 1.0);
        assert!((projected[0].screen_pos[1] - 100.0).abs() < 1.0);

        let mut img = grey(320, 200);
        let opts = RenderOptions::default();
        stamp_scene_overlays(&mut img, &scene, &cam, &opts);
        // Marker pixel right at the projected origin (160, 100) has the annotation accent colour.
        assert_eq!(at(&img, 160, 100), srgb8([1.0, 0.25, 0.15]));
        // Top band contains the amber banner text colour.
        let top_has_banner = (0..30).any(|y| (0..320).any(|x| at(&img, x, y) == [255, 224, 102]));
        assert!(top_has_banner, "expected amber banner pixels near top of frame");
    }
}
