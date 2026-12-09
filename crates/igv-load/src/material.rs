//! Converter `Material` -> `PbrMaterial`, plus texture decoding.

use igv_scene::{AlphaMode, PbrMaterial, Texture, TextureTransforms, UvTransform};
use iron_formats::gltf::{EmbeddedImage, parse_embedded_reference};
use iron_geom::Material;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum TexKey {
    File {
        path: String,
        srgb: bool,
    },
    /// glTF-packed metallic-roughness synthesised from separate gray maps.
    MetalRough {
        rough: Option<String>,
        metal: Option<String>,
    },
}

/// Collects unique texture requests while materials are converted.
#[derive(Default)]
pub(crate) struct TexRequests {
    keys: Vec<TexKey>,
    index: HashMap<TexKey, usize>,
}

impl TexRequests {
    fn request(&mut self, key: TexKey) -> usize {
        if let Some(&i) = self.index.get(&key) {
            return i;
        }
        self.keys.push(key.clone());
        self.index.insert(key, self.keys.len() - 1);
        self.keys.len() - 1
    }

    /// Decode all requests (in parallel). Returns the textures actually decoded and a
    /// request-index -> texture-index map; failures are reported in `notes`.
    pub(crate) fn decode(
        self,
        base: &Path,
        images: &[Option<EmbeddedImage>],
        notes: &mut Vec<String>,
    ) -> (Vec<Texture>, Vec<Option<usize>>) {
        let results: Vec<Result<Texture, String>> = self.keys.par_iter().map(|k| decode_key(k, base, images)).collect();
        let mut textures = Vec::new();
        let mut map = Vec::with_capacity(results.len());
        for r in results {
            match r {
                Ok(t) => {
                    textures.push(t);
                    map.push(Some(textures.len() - 1));
                }
                Err(e) => {
                    notes.push(format!("texture skipped: {e}"));
                    map.push(None);
                }
            }
        }
        (textures, map)
    }
}

/// Apply a request->texture remap to a material's texture fields.
pub(crate) fn remap(m: &mut PbrMaterial, map: &[Option<usize>]) {
    for t in [
        &mut m.base_color_texture,
        &mut m.metallic_roughness_texture,
        &mut m.normal_texture,
        &mut m.occlusion_texture,
        &mut m.emissive_texture,
    ] {
        if let Some(r) = *t {
            *t = map.get(r).copied().flatten();
        }
    }
}

fn parse_f32(m: &Material, key: &str) -> Option<f32> {
    m.extras.get(key).and_then(|s| s.trim().parse::<f32>().ok())
}

/// Convert one material. Texture fields temporarily hold *request* indices; call [`remap`] afterwards.
pub(crate) fn convert_material(m: &Material, reqs: &mut TexRequests) -> PbrMaterial {
    let mut p = PbrMaterial {
        name: m.name.clone(),
        base_color: m.base_color,
        metallic: m.metallic,
        roughness: m.roughness,
        emissive: m.emissive,
        ior: m.ior,
        double_sided: m.double_sided,
        ..Default::default()
    };
    p.alpha_mode = match m.extras.get("alpha_mode").map(|s| s.to_ascii_uppercase()).as_deref() {
        Some("MASK") => AlphaMode::Mask,
        Some("BLEND") => AlphaMode::Blend,
        Some("OPAQUE") => AlphaMode::Opaque,
        _ if m.base_color[3] < 1.0 => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    };
    if let Some(v) = parse_f32(m, "alpha_cutoff") {
        p.alpha_cutoff = v;
    }
    if let Some(v) = parse_f32(m, "normal_scale") {
        p.normal_scale = v;
    }
    if let Some(v) = parse_f32(m, "transmission") {
        p.transmission = v;
    }
    if let Some(v) = parse_f32(m, "attenuation_distance") {
        p.attenuation_distance = v;
    }
    if let Some(v) = parse_f32(m, "thickness") {
        p.thickness = v;
    }
    if let Some(s) = m.extras.get("attenuation_color") {
        let trimmed = s.trim().trim_start_matches('[').trim_end_matches(']');
        let parts: Vec<f32> = trimmed.split(',').filter_map(|x| x.trim().parse::<f32>().ok()).collect();
        if parts.len() == 3 && parts.iter().all(|x| x.is_finite()) {
            p.attenuation_color = [parts[0].clamp(0.0, 1.0), parts[1].clamp(0.0, 1.0), parts[2].clamp(0.0, 1.0)];
        }
    }
    if let Some(v) = parse_f32(m, "clearcoat") {
        p.clearcoat = v;
    }
    if let Some(v) = parse_f32(m, "clearcoat_roughness") {
        p.clearcoat_roughness = v;
    }
    p.unlit = m.extras.get("unlit").is_some_and(|v| v.trim().eq_ignore_ascii_case("true"));
    let file = |reqs: &mut TexRequests, slot: &str, srgb: bool| {
        m.textures.get(slot).map(|path| reqs.request(TexKey::File { path: path.clone(), srgb }))
    };
    p.base_color_texture = file(reqs, "base_color", true);
    p.normal_texture = file(reqs, "normal", false);
    p.occlusion_texture = file(reqs, "occlusion", false);
    p.emissive_texture = file(reqs, "emissive", true);
    p.metallic_roughness_texture = if let Some(path) = m.textures.get("metallic_roughness") {
        Some(reqs.request(TexKey::File { path: path.clone(), srgb: false }))
    } else {
        let (r, mt) = (m.textures.get("roughness"), m.textures.get("metallic"));
        (r.is_some() || mt.is_some())
            .then(|| reqs.request(TexKey::MetalRough { rough: r.cloned(), metal: mt.cloned() }))
    };
    let xf = |slot: &str| m.extras.get(&format!("{slot}_transform")).and_then(|t| UvTransform::from_json(t));
    p.uv_transforms = TextureTransforms {
        base_color: xf("base_color"),
        metallic_roughness: xf("metallic_roughness"),
        normal: xf("normal"),
        occlusion: xf("occlusion"),
        emissive: xf("emissive"),
    };
    p
}

fn resolve(base: &Path, s: &str) -> Option<PathBuf> {
    let norm = s.replace('\\', "/");
    let p = Path::new(&norm);
    let mut candidates = Vec::new();
    if p.is_absolute() {
        candidates.push(p.to_path_buf());
    } else {
        candidates.push(base.join(p));
    }
    if let Some(name) = p.file_name() {
        candidates.push(base.join(name));
    }
    candidates.into_iter().find(|c| c.is_file())
}

fn open(base: &Path, images: &[Option<EmbeddedImage>], s: &str) -> Result<image::DynamicImage, String> {
    // `embedded:<n>`: an image stored inside the model file (glTF/GLB), still encoded.
    if let Some(i) = parse_embedded_reference(s) {
        let image =
            images.get(i).and_then(Option::as_ref).ok_or_else(|| format!("embedded image {i} is not in the file"))?;
        return image::load_from_memory(&image.bytes)
            .map_err(|e| format!("embedded image {i} ({}): {e}", image.mime_type));
    }
    let path = resolve(base, s).ok_or_else(|| format!("'{s}' not found next to the model"))?;
    image::open(&path).map_err(|e| format!("'{}': {e}", path.display()))
}

fn decode_key(k: &TexKey, base: &Path, images: &[Option<EmbeddedImage>]) -> Result<Texture, String> {
    match k {
        TexKey::File { path, srgb } => {
            let img = open(base, images, path)?.into_rgba8();
            Ok(Texture {
                name: path.clone(),
                width: img.width(),
                height: img.height(),
                srgb: *srgb,
                rgba8: img.into_raw(),
            })
        }
        TexKey::MetalRough { rough, metal } => {
            let r = rough.as_deref().map(|s| open(base, images, s)).transpose()?.map(|i| i.into_luma8());
            let mt = metal.as_deref().map(|s| open(base, images, s)).transpose()?.map(|i| i.into_luma8());
            let (w, h) = match (&r, &mt) {
                (Some(a), _) => (a.width(), a.height()),
                (None, Some(b)) => (b.width(), b.height()),
                _ => return Err("empty metallic-roughness request".into()),
            };
            let fit = |i: image::GrayImage| {
                if i.dimensions() == (w, h) {
                    i
                } else {
                    image::imageops::resize(&i, w, h, image::imageops::FilterType::Triangle)
                }
            };
            let (r, mt) = (r.map(fit), mt.map(fit));
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for i in 0..(w * h) as usize {
                let g = r.as_ref().map_or(255, |t| t.as_raw()[i]);
                let b = mt.as_ref().map_or(255, |t| t.as_raw()[i]);
                out.extend_from_slice(&[255, g, b, 255]);
            }
            let name = format!("{}+{}", rough.as_deref().unwrap_or("-"), metal.as_deref().unwrap_or("-"));
            Ok(Texture { name, width: w, height: h, srgb: false, rgba8: out })
        }
    }
}

#[cfg(test)]
mod unlit_tests {
    use super::*;

    #[test]
    fn unlit_extra_sets_flag() {
        let mut m = Material::default();
        let mut reqs = TexRequests::default();
        assert!(!convert_material(&m, &mut reqs).unlit);
        m.extras.insert("unlit".into(), "true".into());
        assert!(convert_material(&m, &mut reqs).unlit);
        m.extras.insert("unlit".into(), "false".into());
        assert!(!convert_material(&m, &mut reqs).unlit);
    }
}

#[cfg(test)]
mod alpha_transform_tests {
    use super::*;

    fn mode(alpha: f32, extra: Option<&str>) -> AlphaMode {
        let mut m = Material { base_color: [1.0, 1.0, 1.0, alpha], ..Default::default() };
        if let Some(e) = extra {
            m.extras.insert("alpha_mode".into(), e.into());
        }
        convert_material(&m, &mut TexRequests::default()).alpha_mode
    }

    #[test]
    fn alpha_below_one_without_mode_blends() {
        assert_eq!(mode(0.5, None), AlphaMode::Blend);
        assert_eq!(mode(1.0, None), AlphaMode::Opaque);
    }

    #[test]
    fn explicit_alpha_modes_win() {
        assert_eq!(mode(0.5, Some("OPAQUE")), AlphaMode::Opaque);
        assert_eq!(mode(0.5, Some("MASK")), AlphaMode::Mask);
        assert_eq!(mode(0.5, Some("BLEND")), AlphaMode::Blend);
        assert_eq!(mode(1.0, Some("BLEND")), AlphaMode::Blend);
    }

    #[test]
    fn mask_keeps_cutoff() {
        let mut m = Material { base_color: [1.0, 1.0, 1.0, 0.5], ..Default::default() };
        m.extras.insert("alpha_mode".into(), "MASK".into());
        m.extras.insert("alpha_cutoff".into(), "0.25".into());
        let p = convert_material(&m, &mut TexRequests::default());
        assert_eq!((p.alpha_mode, p.alpha_cutoff), (AlphaMode::Mask, 0.25));
    }

    #[test]
    fn texture_transform_extras_are_carried() {
        let mut m = Material::default();
        m.extras.insert(
            "base_color_transform".into(),
            r#"{"offset":[0.5,0.0],"rotation":1.5707964,"scale":[2.0,2.0],"texCoord":1}"#.into(),
        );
        m.extras.insert("normal_transform".into(), r#"{"scale":[3,4]}"#.into());
        m.extras.insert("emissive_transform".into(), "garbage".into());
        let p = convert_material(&m, &mut TexRequests::default());
        let b = p.uv_transforms.base_color.unwrap();
        assert_eq!((b.offset, b.scale), ([0.5, 0.0], [2.0, 2.0]));
        assert!((b.rotation - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert_eq!(p.uv_transforms.normal.unwrap().scale, [3.0, 4.0]);
        assert!(p.uv_transforms.emissive.is_none() && p.uv_transforms.occlusion.is_none());
    }
}
