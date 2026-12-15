//! Load 2D image files (`PNG`, `JPEG`, `BMP`, `TGA`, `HDR`, `WebP`, `EXR`, `TIFF`) directly as unlit textured
//! quad scenes (PLAN.md M10).

use igv_scene::{AlphaMode, AnimationSupport, FormatInfo, LoadError, MeshData, PbrMaterial, Scene, Texture};
use image::{DynamicImage, ImageFormat};
use std::path::Path;

const MAX_IMAGE_DIM: u32 = 16_384;
const MAX_IMAGE_PIXELS: u64 = 67_108_864;

struct ImageEntry {
    name: &'static str,
    format: ImageFormat,
    extensions: &'static [&'static str],
    hdr: bool,
}

const IMAGE_FORMATS: &[ImageEntry] = &[
    ImageEntry { name: "PNG image", format: ImageFormat::Png, extensions: &["png"], hdr: false },
    ImageEntry { name: "JPEG image", format: ImageFormat::Jpeg, extensions: &["jpg", "jpeg"], hdr: false },
    ImageEntry { name: "BMP image", format: ImageFormat::Bmp, extensions: &["bmp"], hdr: false },
    ImageEntry { name: "TGA image", format: ImageFormat::Tga, extensions: &["tga"], hdr: false },
    ImageEntry { name: "Radiance HDR image", format: ImageFormat::Hdr, extensions: &["hdr"], hdr: true },
    ImageEntry { name: "WebP image", format: ImageFormat::WebP, extensions: &["webp"], hdr: false },
    ImageEntry { name: "OpenEXR image", format: ImageFormat::OpenExr, extensions: &["exr"], hdr: true },
    ImageEntry { name: "TIFF image", format: ImageFormat::Tiff, extensions: &["tif", "tiff"], hdr: false },
];

/// Format entries for `--list-readers` / `Loader::formats`.
pub fn format_infos() -> Vec<FormatInfo> {
    IMAGE_FORMATS
        .iter()
        .map(|e| FormatInfo {
            name: e.name.to_string(),
            extensions: e.extensions.iter().map(|s| (*s).to_string()).collect(),
            carries: if e.hdr { "2D high-dynamic-range image quad".into() } else { "2D image quad".into() },
            animation_support: AnimationSupport::None,
        })
        .collect()
}

fn entry_for_ext(ext: &str) -> Option<&'static ImageEntry> {
    let lower = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    IMAGE_FORMATS.iter().find(|e| {
        e.extensions.iter().any(|&x| x == lower)
            || e.name.eq_ignore_ascii_case(&lower)
            || (lower == "openexr" && e.format == ImageFormat::OpenExr)
    })
}

/// Canonical extension for a `--force-reader` image hint, if it names one of the 8 image formats.
pub fn extension_for_hint(hint: &str) -> Option<&'static str> {
    entry_for_ext(hint).map(|e| e.extensions[0])
}

/// Sniff an image format from leading magic bytes (for stdin piping `igv - < photo.png`).
pub fn sniff_extension(bytes: &[u8]) -> Option<&'static str> {
    let fmt = image::guess_format(bytes).ok()?;
    IMAGE_FORMATS.iter().find(|e| e.format == fmt).map(|e| e.extensions[0])
}

/// Resolve an image format from a `--force-reader` hint.
pub(crate) fn format_for_hint(hint: &str) -> Option<(&'static str, ImageFormat)> {
    entry_for_ext(hint).map(|e| (e.name, e.format))
}

/// Resolve an image format from a path's extension.
pub(crate) fn format_for_path(path: &Path) -> Option<(&'static str, ImageFormat)> {
    let ext = path.extension()?.to_str()?;
    entry_for_ext(ext).map(|e| (e.name, e.format))
}

fn linear_to_srgb(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn decode_to_rgba8(img: DynamicImage) -> (u32, u32, Vec<u8>, bool, bool) {
    match img {
        DynamicImage::ImageRgb32F(buf) => {
            let (w, h) = (buf.width(), buf.height());
            let raw = buf.as_raw();
            let peak = raw.iter().copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max);
            let compress = peak > 1.0;
            let mut rgba8 = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for px in raw.as_chunks::<3>().0 {
                for &c in px {
                    let lin = if c.is_finite() { c.max(0.0) } else { 0.0 };
                    let mapped = if compress { lin / (1.0 + lin) } else { lin };
                    rgba8.push((linear_to_srgb(mapped) * 255.0 + 0.5) as u8);
                }
                rgba8.push(255);
            }
            (w, h, rgba8, false, true)
        }
        DynamicImage::ImageRgba32F(buf) => {
            let (w, h) = (buf.width(), buf.height());
            let raw = buf.as_raw();
            let peak = raw
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| p[..3].iter().copied())
                .filter(|v| v.is_finite())
                .fold(0.0f32, f32::max);
            let compress = peak > 1.0;
            let mut rgba8 = Vec::with_capacity((w as usize) * (h as usize) * 4);
            let mut has_alpha = false;
            for px in raw.as_chunks::<4>().0 {
                for &c in &px[..3] {
                    let lin = if c.is_finite() { c.max(0.0) } else { 0.0 };
                    let mapped = if compress { lin / (1.0 + lin) } else { lin };
                    rgba8.push((linear_to_srgb(mapped) * 255.0 + 0.5) as u8);
                }
                let a = if px[3].is_finite() { px[3].clamp(0.0, 1.0) } else { 1.0 };
                let a8 = (a * 255.0 + 0.5) as u8;
                has_alpha |= a8 < 255;
                rgba8.push(a8);
            }
            (w, h, rgba8, has_alpha, true)
        }
        other => {
            let rgba = other.to_rgba8();
            let (w, h) = (rgba.width(), rgba.height());
            let raw = rgba.into_raw();
            let has_alpha = raw.as_chunks::<4>().0.iter().any(|p| p[3] < 255);
            (w, h, raw, has_alpha, false)
        }
    }
}

/// Decode an image file into a centered aspect-correct unlit quad [`Scene`].
pub(crate) fn load(
    path: &Path,
    bytes: &[u8],
    format_name: &str,
    format: ImageFormat,
    forced: Option<&str>,
) -> Result<Scene, LoadError> {
    let mut reader = image::ImageReader::with_format(std::io::Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_IMAGE_PIXELS * 16);
    reader.limits(limits);
    let img = reader
        .decode()
        .map_err(|e| LoadError::Parse(format!("{}: cannot decode {format_name}: {e}", path.display())))?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM || u64::from(w) * u64::from(h) > MAX_IMAGE_PIXELS {
        return Err(LoadError::Parse(format!("{}: unsupported image dimensions {w}x{h}", path.display())));
    }
    let (w, h, rgba8, has_alpha, is_hdr) = decode_to_rgba8(img);
    let stem = path.file_stem().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or("image");
    let mut scene = Scene::new(stem);
    scene.textures.push(Texture { name: stem.to_string(), width: w, height: h, srgb: true, rgba8 });
    scene.materials.push(PbrMaterial {
        name: stem.to_string(),
        base_color: [1.0; 4],
        base_color_texture: Some(0),
        unlit: true,
        double_sided: true,
        alpha_mode: if has_alpha { AlphaMode::Blend } else { AlphaMode::Opaque },
        ..Default::default()
    });
    let aspect = w as f32 / h as f32;
    let hw = 0.5 * aspect;
    let hh = 0.5f32;
    let mesh = MeshData {
        name: stem.to_string(),
        positions: vec![[-hw, -hh, 0.0], [hw, -hh, 0.0], [hw, hh, 0.0], [-hw, hh, 0.0]],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    };
    scene.add_mesh(mesh, Some(0));
    let provenance = match forced {
        Some(hint) => format!("loaded {} as {format_name} ({w}x{h}, forced by --force-reader={hint})", path.display()),
        None => format!("loaded {} as {format_name} ({w}x{h})", path.display()),
    };
    scene.provenance.push(provenance);
    scene.metadata.insert("format".into(), format_name.into());
    scene.metadata.insert("image.width".into(), w.to_string());
    scene.metadata.insert("image.height".into(), h.to_string());
    scene.metadata.insert("image.hdr".into(), if is_hdr { "true" } else { "false" }.into());
    scene.touch();
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConverterLoader;
    use igv_scene::Loader;
    use image::{DynamicImage, Rgb, Rgb32FImage, Rgba, RgbaImage};

    #[test]
    fn loads_all_eight_image_formats_as_aspect_correct_unlit_quads() {
        let dir = std::env::temp_dir().join(format!("igv-img-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let loader = ConverterLoader::new();

        // 8x4 (aspect 2:1) LDR image with transparency for PNG/WebP/TGA/TIFF and opaque for JPEG/BMP.
        let mut rgba = RgbaImage::new(8, 4);
        for y in 0..4 {
            for x in 0..8 {
                let a = if x < 4 { 255 } else { 128 };
                rgba.put_pixel(x, y, Rgba([220, 40, 20, a]));
            }
        }
        let rgb = DynamicImage::ImageRgba8(rgba.clone()).to_rgb8();

        let ldr_cases: &[(&str, ImageFormat, bool)] = &[
            ("sample.png", ImageFormat::Png, true),
            ("sample.jpg", ImageFormat::Jpeg, false),
            ("sample.bmp", ImageFormat::Bmp, false),
            ("sample.tga", ImageFormat::Tga, true),
            ("sample.webp", ImageFormat::WebP, true),
            ("sample.tiff", ImageFormat::Tiff, true),
        ];
        for &(name, fmt, expect_alpha) in ldr_cases {
            let p = dir.join(name);
            if expect_alpha {
                rgba.save_with_format(&p, fmt).unwrap_or_else(|e| panic!("save {name}: {e}"));
            } else {
                rgb.save_with_format(&p, fmt).unwrap_or_else(|e| panic!("save {name}: {e}"));
            }
            let scene = loader.load(&p).unwrap_or_else(|e| panic!("load {name}: {e}"));
            assert_eq!(scene.meshes.len(), 1, "{name}");
            assert_eq!(scene.textures.len(), 1, "{name}");
            assert_eq!((scene.textures[0].width, scene.textures[0].height), (8, 4), "{name}");
            assert!(scene.materials[0].unlit && scene.materials[0].double_sided, "{name}");
            assert_eq!(
                scene.materials[0].alpha_mode,
                if expect_alpha { AlphaMode::Blend } else { AlphaMode::Opaque },
                "{name}"
            );
            let b = scene.bounds();
            assert!(((b.max[0] - b.min[0]) - 2.0).abs() < 1e-5, "{name} width");
            assert!(((b.max[1] - b.min[1]) - 1.0).abs() < 1e-5, "{name} height");
            assert_eq!(scene.metadata.get("image.hdr").map(String::as_str), Some("false"));
            // Check magic-byte sniffing for formats with signatures (all except TGA).
            if fmt != ImageFormat::Tga {
                let bytes = std::fs::read(&p).unwrap();
                assert!(sniff_extension(&bytes).is_some(), "sniff failed for {name}");
            }
        }

        // 8x4 HDR (Radiance .hdr + OpenEXR .exr) with bright values > 1.0.
        let hdr_img = Rgb32FImage::from_pixel(8, 4, Rgb([4.0, 1.0, 0.25]));
        for &(name, fmt) in &[("sky.hdr", ImageFormat::Hdr), ("sky.exr", ImageFormat::OpenExr)] {
            let p = dir.join(name);
            DynamicImage::ImageRgb32F(hdr_img.clone())
                .save_with_format(&p, fmt)
                .unwrap_or_else(|e| panic!("save {name}: {e}"));
            let scene = loader.load(&p).unwrap_or_else(|e| panic!("load {name}: {e}"));
            assert_eq!((scene.textures[0].width, scene.textures[0].height), (8, 4), "{name}");
            assert_eq!(scene.metadata.get("image.hdr").map(String::as_str), Some("true"));
            // Tone-compressed bright red should be brighter than green and blue, not clipped to white.
            let px = &scene.textures[0].rgba8[..4];
            assert!(px[0] > px[1] && px[1] > px[2], "{name}: unexpected tone-mapped pixel {px:?}");
            let bytes = std::fs::read(&p).unwrap();
            assert!(sniff_extension(&bytes).is_some(), "sniff failed for {name}");
        }

        // Forced reader works even with an unknown extension.
        let disguised = dir.join("disguised.dat");
        rgba.save_with_format(&disguised, ImageFormat::Png).unwrap();
        let forced = loader.load_with_format(&disguised, Some("png")).unwrap();
        assert_eq!((forced.textures[0].width, forced.textures[0].height), (8, 4));
        assert!(forced.provenance[0].contains("--force-reader=png"));

        // All 8 image formats appear in formats() (--list-readers).
        let fmts = loader.formats();
        for ext in ["png", "jpg", "bmp", "tga", "hdr", "webp", "exr", "tiff"] {
            assert!(fmts.iter().any(|f| f.extensions.iter().any(|e| e == ext)), "missing format '{ext}'");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
