//! Mapping from F3D / libf3d option names (`render.grid.enable`) to `RenderOptions` keys, and value parsing for the
//! text front-ends (`set`, command scripts, `-D`).

use crate::CommandError;
use serde_json::{Value, json};

/// How an F3D value is converted to the `RenderOptions` representation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Conv {
    /// Parsed according to the type of the current value.
    Plain,
    /// sRGB `r,g,b` to linear `[r, g, b]`.
    Srgb3,
    /// sRGB `r,g,b[,a]` to linear RGBA (alpha defaults to 1).
    SrgbBackground,
    /// Boolean to tone mapping `khronos` / `none`.
    ToneBool,
    /// Boolean to anti-aliasing `fxaa` / `none`.
    AaBool,
    /// Boolean to blending `ddp` / `none`.
    BlendBool,
    /// Boolean to scalar colouring (`""` = first array / `null`).
    SciVisBool,
    /// Colouring component: -1 is the magnitude (`null`), -2 is direct scalars, `n >= 0` is a component.
    ColorComponent,
    /// Integer, where a negative value means unset (`null`): magnitude for a component, smooth for a discretization.
    Component,
    /// F3D `transform2d`: 9 comma-separated floats or `scale:...;translation:...;angle:...`.
    Transform2d,
    /// Comma/space-separated integers (F3D `--animation-indices`; empty or `none` -> `[]`).
    IntList,
}

/// (libf3d name, igv key, conversion).
const TABLE: &[(&str, &str, Conv)] = &[
    ("scene.up_direction", "up", Conv::Plain),
    ("scene.force_reader", "force_reader", Conv::Plain),
    ("model.color.opacity", "opacity", Conv::Plain),
    ("model.color.rgb", "override_color", Conv::Srgb3),
    ("model.material.metallic", "override_metallic", Conv::Plain),
    ("model.material.roughness", "override_roughness", Conv::Plain),
    ("model.material.texture.base_color", "texture_base_color", Conv::Plain),
    ("model.material.texture.material", "texture_material", Conv::Plain),
    ("model.emissive.texture", "texture_emissive", Conv::Plain),
    ("model.emissive.factor", "emissive_factor", Conv::Plain),
    ("model.normal.texture", "texture_normal", Conv::Plain),
    ("model.normal.scale", "normal_scale", Conv::Plain),
    ("model.matcap.texture", "texture_matcap", Conv::Plain),
    ("model.material.base_ior", "base_ior", Conv::Plain),
    ("model.checkerboard", "checkerboard", Conv::Plain),
    ("model.checkerboard.enable", "checkerboard", Conv::Plain),
    ("model.unlit", "unlit", Conv::Plain),
    ("model.textures_transform", "textures_transform", Conv::Transform2d),
    ("render.backface_type", "backface_type", Conv::Plain),
    ("model.scivis.enable", "scalar_coloring", Conv::SciVisBool),
    ("model.scivis.array_name", "scalar_coloring", Conv::Plain),
    ("model.scivis.component", "scalar_component", Conv::ColorComponent),
    ("model.scivis.cells", "coloring_by_cells", Conv::Plain),
    ("model.scivis.range", "scalar_range", Conv::Plain),
    ("model.scivis.colormap", "colormap", Conv::Plain),
    ("model.scivis.discretization", "colormap_discretization", Conv::Component),
    ("model.scivis.opacity_map", "volume_opacity_map", Conv::Plain),
    ("model.volume.enable", "volume", Conv::Plain),
    ("model.volume.inverse", "volume_inverse", Conv::Plain),
    ("render.line_width", "line_width", Conv::Plain),
    ("render.point_size", "point_size", Conv::Plain),
    ("model.normal_glyphs.enable", "normal_glyphs", Conv::Plain),
    ("model.normal_glyphs.scale", "normal_glyphs_scale", Conv::Plain),
    ("render.show_edges", "edges", Conv::Plain),
    ("render.armature.enable", "armature", Conv::Plain),
    ("model.armature.enable", "armature", Conv::Plain),
    ("render.grid.enable", "grid", Conv::Plain),
    ("render.raytracing.enable", "raytracing", Conv::Plain),
    ("render.raytracing.samples", "raytracing_samples", Conv::Plain),
    ("render.raytracing.denoise", "raytracing_denoise", Conv::Plain),
    ("render.light.intensity", "light_intensity", Conv::Plain),
    ("scene.camera.index", "camera_index", Conv::Plain),
    ("scene.animation.indices", "animation_indices", Conv::IntList),
    ("scene.animation.index", "animation_indices", Conv::IntList),
    ("interactor.invert_zoom", "invert_zoom", Conv::Plain),
    ("render.hdri.file", "hdri_file", Conv::Plain),
    ("render.hdri.ambient", "hdri_ambient", Conv::Plain),
    ("render.background.color", "background", Conv::SrgbBackground),
    ("render.background.skybox", "hdri_skybox", Conv::Plain),
    ("render.background.blur.enable", "blur_background", Conv::Plain),
    ("render.background.blur.coc", "blur_coc", Conv::Plain),
    ("render.effect.display_depth", "display_depth", Conv::Plain),
    ("render.effect.ambient_occlusion", "ambient_occlusion", Conv::Plain),
    ("render.effect.final_shader", "final_shader", Conv::Plain),
    ("render.effect.tone_mapping", "tone_mapping", Conv::ToneBool),
    ("render.effect.antialiasing.enable", "anti_aliasing", Conv::AaBool),
    ("render.effect.antialiasing.mode", "anti_aliasing", Conv::Plain),
    ("render.effect.blending.enable", "blending", Conv::BlendBool),
    ("render.effect.blending.mode", "blending", Conv::Plain),
    ("render.effect.translucency_support", "blending", Conv::BlendBool),
    ("render.grid.unit", "grid_unit", Conv::Plain),
    ("render.grid.subdivisions", "grid_subdivisions", Conv::Plain),
    ("render.grid.color", "grid_color", Conv::Srgb3),
    ("render.grid.absolute", "grid_absolute", Conv::Plain),
    ("render.grid.reflection", "grid_reflection", Conv::Plain),
    ("render.axes_grid", "axes_grid", Conv::Plain),
    ("render.axes_grid.enable", "axes_grid", Conv::Plain),
    ("ui.axis", "axes", Conv::Plain),
    ("ui.x_color", "x_color", Conv::Srgb3),
    ("ui.y_color", "y_color", Conv::Srgb3),
    ("ui.z_color", "z_color", Conv::Srgb3),
    ("ui.fps", "fps", Conv::Plain),
    ("ui.filename", "filename", Conv::Plain),
    ("ui.metadata", "metadata", Conv::Plain),
    ("ui.hdri_filename", "hdri_filename", Conv::Plain),
    ("ui.scene_hierarchy", "scene_hierarchy", Conv::Plain),
    ("ui.notifications.enable", "notifications", Conv::Plain),
    ("ui.font_file", "font_file", Conv::Plain),
    ("ui.font_scale", "font_scale", Conv::Plain),
    ("ui.font_color", "font_color", Conv::Plain),
    ("ui.backdrop.color", "backdrop_color", Conv::Plain),
    ("ui.backdrop.opacity", "backdrop_opacity", Conv::Plain),
    ("ui.dpi_aware", "dpi_aware", Conv::Plain),
    ("ui.loader_progress", "loader_progress", Conv::Plain),
    ("ui.animation_progress", "animation_progress", Conv::Plain),
    ("ui.scalar_bar", "scalar_bar", Conv::Plain),
];

/// Every option name `set`, `toggle`, `reset` and `print` accept: libf3d names and the native keys of `options`.
pub fn option_names(options: &Value) -> Vec<String> {
    let mut v: Vec<String> = TABLE.iter().map(|(n, _, _)| (*n).to_string()).collect();
    if let Some(o) = options.as_object() {
        v.extend(o.keys().cloned());
    }
    v.sort();
    v.dedup();
    v
}

/// Resolve an F3D name or a native igv key to `(key, conversion)`.
pub fn resolve(name: &str, options: &Value) -> Result<(String, Conv), CommandError> {
    if let Some((_, key, conv)) = TABLE.iter().find(|(n, _, _)| *n == name) {
        return Ok(((*key).to_string(), *conv));
    }
    if options.get(name).is_some() {
        return Ok((name.to_string(), Conv::Plain));
    }
    Err(CommandError::new("invalid_params", format!("unknown option '{name}'")))
}

fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn parse_bool(s: &str) -> Result<bool, CommandError> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(CommandError::new("invalid_params", format!("'{s}' is not a boolean"))),
    }
}

fn parse_num(s: &str) -> Result<f64, CommandError> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| CommandError::new("invalid_params", format!("'{s}' is not a number")))
}

fn parse_numbers(s: &str) -> Result<Vec<f64>, CommandError> {
    s.split([',', ' ']).filter(|t| !t.is_empty()).map(parse_num).collect()
}

pub(crate) fn parse_int_list(key: &str, s: &str) -> Result<Vec<i32>, CommandError> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    t.split([',', ' '])
        .filter(|tok| !tok.is_empty())
        .map(|tok| {
            tok.parse::<i32>()
                .map_err(|_| CommandError::new("invalid_params", format!("{key} expects integer indices, got '{s}'")))
        })
        .collect()
}

/// True when `name` uses F3D's `Reader.option` syntax for a known reader (e.g. `OCCT.linear_deflection`,
/// `OCCT.read_wire`, `USD.resources_path`, `STL.weld`, `IGV.surface_samples`).
pub fn is_reader_option_name(name: &str) -> bool {
    let Some((reader, opt)) = name.split_once('.') else { return false };
    if reader.is_empty() || opt.is_empty() || !opt.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    {
        return false;
    }
    matches!(
        reader.to_ascii_lowercase().as_str(),
        "occt"
            | "usd"
            | "ifc"
            | "vdb"
            | "quakemdl"
            | "stl"
            | "igv"
            | "alembic"
            | "assimp"
            | "draco"
            | "pdal"
            | "vtk"
            | "native"
            | "gltf"
            | "obj"
            | "ply"
            | "step"
            | "iges"
            | "brep"
            | "xbf"
            | "fbx"
            | "dae"
    )
}

/// Convert the text `value` (several tokens already joined with commas) to the JSON for `key`.
pub fn convert(key: &str, conv: Conv, value: &str, current: &Value) -> Result<Value, CommandError> {
    let bad = |m: String| CommandError::new("invalid_params", m);
    match conv {
        Conv::Srgb3 | Conv::SrgbBackground => {
            if let Some(rgb) = igv_scene::parse_srgb_color(value) {
                let mut out: Vec<f64> = rgb.iter().map(|c| srgb_to_linear(*c)).collect();
                if conv == Conv::SrgbBackground {
                    out.push(1.0);
                }
                return Ok(json!(out));
            }
            let v = parse_numbers(value)?;
            let ok = if conv == Conv::Srgb3 { v.len() == 3 } else { v.len() == 3 || v.len() == 4 };
            if !ok {
                return Err(bad(format!("{key} expects a colour r,g,b or colour name, got '{value}'")));
            }
            let mut out: Vec<f64> = v.iter().take(3).map(|c| srgb_to_linear(*c)).collect();
            if conv == Conv::SrgbBackground {
                out.push(v.get(3).copied().unwrap_or(1.0));
            }
            Ok(json!(out))
        }
        Conv::ToneBool => Ok(json!(if parse_bool(value)? { "khronos" } else { "none" })),
        Conv::AaBool => Ok(json!(if parse_bool(value)? { "fxaa" } else { "none" })),
        Conv::BlendBool => Ok(json!(if parse_bool(value)? { "ddp" } else { "none" })),
        Conv::SciVisBool => Ok(if parse_bool(value)? { json!("") } else { Value::Null }),
        Conv::ColorComponent => {
            let n = parse_num(value)? as i64;
            Ok(match n {
                -2 => json!(-2),
                n if n >= 0 => json!(n),
                _ => Value::Null,
            })
        }
        Conv::Component => {
            let n = parse_num(value)? as i64;
            Ok(if n < 0 { Value::Null } else { json!(n) })
        }
        Conv::Transform2d => {
            let m = igv_scene::parse_transform2d(value).ok_or_else(|| {
                bad(format!("{key} expects a 2D transform (9 numbers or scale/translation/angle), got '{value}'"))
            })?;
            Ok(json!(m))
        }
        Conv::IntList => parse_int_list(key, value).map(|v| json!(v)),
        Conv::Plain if key == "animation_indices" => parse_int_list(key, value).map(|v| json!(v)),
        Conv::Plain if key == "scalar_component" => {
            let n = parse_num(value)? as i64;
            Ok(if n < 0 && n != -2 { Value::Null } else { json!(n) })
        }
        Conv::Plain => match current {
            Value::Bool(_) => Ok(json!(parse_bool(value)?)),
            Value::Number(n) if n.is_f64() => Ok(json!(parse_num(value)?)),
            Value::Number(_) => {
                let f = parse_num(value)?;
                if f.fract() != 0.0 || f < 0.0 {
                    return Err(bad(format!("{key} expects a non-negative integer, got '{value}'")));
                }
                Ok(json!(f as u64))
            }
            Value::Array(_) => Ok(json!(parse_numbers(value)?)),
            Value::String(_)
                if matches!(key, "up" | "tone_mapping" | "anti_aliasing" | "interaction_style" | "blending") =>
            {
                Ok(json!(value.to_ascii_lowercase()))
            }
            Value::String(_) => Ok(json!(value)),
            // Optional options hold null until set: string-typed ones stay strings, the rest are inferred.
            _ if matches!(
                key,
                "hdri_file"
                    | "scalar_coloring"
                    | "final_shader"
                    | "font_file"
                    | "texture_base_color"
                    | "texture_material"
                    | "texture_emissive"
                    | "texture_normal"
                    | "texture_matcap"
                    | "backface_type"
                    | "volume_opacity_file"
                    | "force_reader"
            ) =>
            {
                Ok(json!(value))
            }
            _ => {
                if !matches!(value, "0" | "1") {
                    if let Ok(b) = parse_bool(value) {
                        return Ok(json!(b));
                    }
                }
                if let Ok(n) = value.parse::<f64>() {
                    return Ok(if n.fract() == 0.0 && n >= 0.0 {
                        json!(n as u64)
                    } else if n.fract() == 0.0 && n >= -1e9 {
                        json!(n as i64)
                    } else {
                        json!(n)
                    });
                }
                if value.contains(',') {
                    return Ok(json!(parse_numbers(value)?));
                }
                Ok(json!(value))
            }
        },
    }
}
