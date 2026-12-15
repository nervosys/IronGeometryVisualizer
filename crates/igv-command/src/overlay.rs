//! Window text that offscreen frames carry too, burnt into the image with the bitmap font of [`igv_scene::text`]:
//! the `--filename` line. (The scalar bar and `--axes-grid` labels are stamped by the raster backend.)

use igv_scene::text::{self, Backing};
use igv_scene::{Image, RenderOptions};
use std::path::{Path, PathBuf};

/// The final component of a path, or the whole path when it has none.
pub fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string())
}

/// The `--filename` text: the loaded file's name, `name (+2 more)` for several, `(no file)` for none.
pub fn filename_text(files: &[PathBuf]) -> String {
    match files {
        [] => "(no file)".to_string(),
        [f] => file_name(f),
        [f, rest @ ..] => format!("{} (+{} more)", file_name(f), rest.len()),
    }
}

/// Where the filename text goes in a `width` x `height` frame: `(left, cap_top, scale, pad)`, frame pixels. As F3D's
/// `vtkF3DImguiActor::RenderFileName`, a box centred at the top, a small margin below the top edge; the text is kept
/// inside the frame when it fits.
pub fn filename_layout(name: &str, width: u32, height: u32, font_scale: f32) -> (i64, i64, u32, u32) {
    let k = text::text_scale(width, height, font_scale);
    let pad = 2 * k + 1;
    let tw = i64::from(text::text_width(name, k));
    let left = (i64::from(width) - tw) / 2;
    let left = left.min(i64::from(width) - i64::from(pad) - tw).max(i64::from(pad));
    (left, i64::from(4 * k + pad), k, pad)
}

/// Burn `name` into the top centre of a finished frame: `--font-color` text on the `--backdrop-color` box at
/// `--backdrop-opacity` (a contrasting outline instead when the backdrop is fully transparent), sized by
/// `--font-scale`.
pub fn stamp_filename(image: &mut Image, name: &str, options: &RenderOptions) {
    let (left, top, k, pad) = filename_layout(name, image.width, image.height, options.font_scale);
    let alpha = (options.backdrop_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let backing = if alpha > 0 {
        let b = text::srgb8(options.backdrop_color);
        Backing::Box([b[0], b[1], b[2], alpha], pad)
    } else {
        Backing::Outline(text::contrast(options.font_color))
    };
    text::stamp(image, name, left, top, k, text::srgb8(options.font_color), backing);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_text_names_the_first_file() {
        assert_eq!(filename_text(&[]), "(no file)");
        assert_eq!(filename_text(&[PathBuf::from("a/b/sphere.stl")]), "sphere.stl");
        let many = [PathBuf::from("x.obj"), PathBuf::from("y.obj"), PathBuf::from("z.obj")];
        assert_eq!(filename_text(&many), "x.obj (+2 more)");
    }

    #[test]
    fn filename_sits_top_centre_on_a_backdrop() {
        let (w, h) = (320u32, 200u32);
        let (left, top, k, pad) = filename_layout("sphere.stl", w, h, 1.0);
        let tw = i64::from(text::text_width("sphere.stl", k));
        assert_eq!((k, pad), (1, 3));
        assert!((left + tw / 2 - i64::from(w) / 2).abs() <= 1, "centred: {left}");
        assert!(top > 0 && top < 12, "near the top: {top}");
        // A long name is kept inside the frame.
        let long = "a".repeat(80);
        let (l2, ..) = filename_layout(&long, w, h, 1.0);
        assert_eq!(l2, i64::from(pad));
        // Larger frames and --font-scale grow the text.
        assert_eq!(filename_layout("x", 1280, 720, 2.0).2, 4);

        let mut img = Image::new(w, h);
        let mut o = RenderOptions::default();
        stamp_filename(&mut img, "sphere.stl", &o);
        let font = text::srgb8(o.font_color);
        let rows: Vec<u32> = img
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, p)| p[3] > 0)
            .map(|(i, _)| i as u32 / w)
            .collect();
        assert!(*rows.iter().max().unwrap() < 30, "only the top band is drawn");
        assert!(img.rgba8.as_chunks::<4>().0.iter().any(|p| p[..3] == font));
        // The backdrop box (default dark grey, 90% opaque over the transparent frame).
        let b = text::srgb8(o.backdrop_color);
        assert!(img.rgba8.as_chunks::<4>().0.iter().any(|p| *p == [b[0], b[1], b[2], 230]));
        // No backdrop: an outline in the contrasting colour instead.
        o.backdrop_opacity = 0.0;
        let mut bare = Image::new(w, h);
        stamp_filename(&mut bare, "sphere.stl", &o);
        assert!(bare.rgba8.as_chunks::<4>().0.contains(&[0, 0, 0, 217]));
        assert!(!bare.rgba8.as_chunks::<4>().0.iter().any(|p| *p == [b[0], b[1], b[2], 230]));
    }
}
