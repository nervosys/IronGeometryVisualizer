//! Render options. Names follow F3D's command-line options where one exists (see `docs/F3D_PARITY.md`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AntiAliasing {
    None,
    #[default]
    Fxaa,
    /// Supersampling (render at 2x and downsample).
    Ssaa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapping {
    /// Clamp only (F3D `--tone-mapping=false`).
    None,
    Aces,
    /// Khronos PBR Neutral: F3D's tone mapping (VTK `NeutralPBR`). The default, as in F3D's shipped config.
    #[default]
    Khronos,
}

/// Point sprite type (F3D `--point-sprites`).
///
/// `None` keeps the pre-sprite behaviour: point sets (and mesh vertices when `points_mode` is on) are drawn as flat
/// round discs `point_size` pixels wide. Any other value draws point sets and mesh vertices (it implies
/// `points_mode`) as F3D-style sprites whose size is `point_sprites_size` (scaled by the scene diagonal unless
/// `point_sprites_absolute_size`), shaped per type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointSprites {
    #[default]
    None,
    Sphere,
    Gaussian,
    Circle,
    Stddev,
    Bound,
    Cross,
}

impl PointSprites {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            // F3D's implicit value for a bare `-o`.
            "" | "sphere" => Self::Sphere,
            "gaussian" => Self::Gaussian,
            "circle" => Self::Circle,
            "stddev" => Self::Stddev,
            "bound" => Self::Bound,
            "cross" => Self::Cross,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Sphere => "sphere",
            Self::Gaussian => "gaussian",
            Self::Circle => "circle",
            Self::Stddev => "stddev",
            Self::Bound => "bound",
            Self::Cross => "cross",
        }
    }
}

/// Up direction of the model (F3D `--up`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpAxis {
    #[serde(rename = "+x")]
    PosX,
    #[serde(rename = "-x")]
    NegX,
    #[default]
    #[serde(rename = "+y")]
    PosY,
    #[serde(rename = "-y")]
    NegY,
    #[serde(rename = "+z")]
    PosZ,
    #[serde(rename = "-z")]
    NegZ,
}

impl UpAxis {
    pub fn vector(self) -> [f64; 3] {
        match self {
            Self::PosX => [1.0, 0.0, 0.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::PosY => [0.0, 1.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
            Self::PosZ => [0.0, 0.0, 1.0],
            Self::NegZ => [0.0, 0.0, -1.0],
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "+x" | "x" => Self::PosX,
            "-x" => Self::NegX,
            "+y" | "y" => Self::PosY,
            "-y" => Self::NegY,
            "+z" | "z" => Self::PosZ,
            "-z" => Self::NegZ,
            _ => return None,
        })
    }
}

/// Everything that affects how a frame looks, apart from the scene and camera.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    /// Linear RGBA background (F3D `--background-color`, which is sRGB: the CLI converts).
    pub background: [f32; 4],
    /// F3D `--grid`.
    pub grid: bool,
    /// F3D `--axis`.
    pub axes: bool,
    /// F3D `--edges`.
    pub edges: bool,
    /// Edge colour, linear RGB.
    pub edge_color: [f32; 3],
    /// F3D `--point-size`, in pixels.
    pub point_size: f32,
    /// F3D `--line-width`, in pixels.
    pub line_width: f32,
    /// Render mesh vertices as legacy flat discs (implied on by any `point_sprites` other than `none`).
    pub points_mode: bool,
    /// F3D `--point-sprites`. `None` (default) is the legacy flat disc controlled by `point_size`.
    pub point_sprites: PointSprites,
    /// F3D `--point-sprites-size` (default 10): sprite radius is this times 0.001 of the scene diagonal.
    pub point_sprites_size: f32,
    /// F3D `--point-sprites-absolute-size`: `point_sprites_size` is a radius in world units.
    pub point_sprites_absolute_size: bool,
    /// F3D `--up`.
    pub up: UpAxis,
    /// F3D `--ambient-occlusion`.
    pub ambient_occlusion: bool,
    /// F3D `--light-intensity` (`render.light.intensity`, default 1): scales the light kit and the HDRI ambient light.
    pub light_intensity: f32,
    /// Key-light shadows (igv extension; F3D has no equivalent option).
    pub shadows: bool,
    /// F3D `--tone-mapping`.
    pub tone_mapping: ToneMapping,
    /// Exposure in stops.
    pub exposure: f32,
    /// F3D `--anti-aliasing`.
    pub anti_aliasing: AntiAliasing,
    /// F3D `--hdri-file`: equirectangular HDR environment for image-based lighting.
    pub hdri_file: Option<String>,
    /// F3D `--hdri-skybox`: draw the HDRI as background.
    pub hdri_skybox: bool,
    /// F3D `--hdri-ambient`: light with the HDRI (true when an HDRI is given).
    pub hdri_ambient: bool,
    /// Ignore material colours and use a single colour (F3D `--color`), linear RGB.
    pub override_color: Option<[f32; 3]>,
    /// Override material metallic / roughness (F3D `--metallic`, `--roughness`).
    pub override_metallic: Option<f32>,
    pub override_roughness: Option<f32>,
    /// F3D `--opacity`.
    pub opacity: Option<f32>,
    /// F3D `--scalar-coloring` + `--coloring-array`: colour by the named array (`None` = off). Empty string = first array.
    pub scalar_coloring: Option<String>,
    /// F3D `--coloring-component`: component (`None` = magnitude).
    pub scalar_component: Option<u32>,
    /// F3D `--coloring-range`.
    pub scalar_range: Option<[f32; 2]>,
    /// Colour map spec: a built-in (`f3d` [default, black-red-yellow-white], F3D's bundled `cividis`, `cubehelix`,
    /// `gist_earth`, `hot`, `inferno`, `magma`, `plasma`, `seismic`, `viridis`, plus `turbo`, `coolwarm`),
    /// `file:<path, name or stem>` (F3D `--colormap-file`) or custom stops `val,color,val,color,...` (F3D `--colormap`).
    pub colormap: String,
    /// F3D `--colormap-discretization` (`model.scivis.discretization`): number of distinct colours (`None`, 0 = smooth).
    pub colormap_discretization: Option<u32>,
    /// F3D `--final-shader`: GLSL defining `vec4 pixel(vec2 uv)` (uniforms `source`, `resolution`, `time`), run last
    /// in the wgpu post pipeline. Ignored by the RTX backend.
    pub final_shader: Option<String>,
    /// Value of the final shader's `time` uniform, in seconds (0 for headless renders).
    pub final_shader_time: f32,
    /// F3D `--coloring-scalar-bar`: draw a scalar bar.
    pub scalar_bar: bool,
    /// F3D `--raytracing`: use the ray/path-tracing backend.
    pub raytracing: bool,
    /// F3D `--raytracing-samples`.
    pub raytracing_samples: u32,
    /// F3D `--raytracing-denoise`.
    pub raytracing_denoise: bool,
    /// Maximum path depth for the path tracer.
    pub max_bounces: u32,
    /// Fixed seeds and no temporal accumulation: equal inputs give equal images on the same backend and GPU.
    pub deterministic: bool,
    pub seed: u64,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            // F3D's default background, sRGB 0.2, in linear.
            background: [0.0331, 0.0331, 0.0331, 1.0],
            grid: false,
            axes: false,
            edges: false,
            edge_color: [0.0, 0.0, 0.0],
            // F3D's generic importer draws points 10 px wide unless `--point-size` says otherwise.
            point_size: 10.0,
            line_width: 1.0,
            points_mode: false,
            point_sprites: PointSprites::None,
            point_sprites_size: 10.0,
            point_sprites_absolute_size: false,
            up: UpAxis::PosY,
            ambient_occlusion: false,
            light_intensity: 1.0,
            shadows: false,
            tone_mapping: ToneMapping::Khronos,
            exposure: 0.0,
            anti_aliasing: AntiAliasing::Fxaa,
            hdri_file: None,
            hdri_skybox: false,
            hdri_ambient: true,
            override_color: None,
            override_metallic: None,
            override_roughness: None,
            opacity: None,
            scalar_coloring: None,
            scalar_component: None,
            scalar_range: None,
            colormap: "f3d".into(),
            colormap_discretization: None,
            final_shader: None,
            final_shader_time: 0.0,
            scalar_bar: false,
            raytracing: false,
            raytracing_samples: 64,
            raytracing_denoise: false,
            max_bounces: 6,
            deterministic: false,
            seed: 0,
        }
    }
}

/// F3D's light-intensity step (`IncreaseLightIntensity`): percentage points added or removed per key press, chosen
/// from the current value (when going down the thresholds are compared against `intensity - 1e-6`), then clamped at 0.
pub fn step_light_intensity(intensity: f64, increase: bool) -> f64 {
    let reference = if increase { intensity } else { intensity - 1e-6 };
    let offset_pp: i64 = if reference < 0.5 {
        1
    } else if reference < 1.0 {
        2
    } else if reference < 5.0 {
        5
    } else if reference < 10.0 {
        10
    } else {
        25
    };
    let pct = (intensity * 100.0).round() as i64 + if increase { offset_pp } else { -offset_pp };
    pct.max(0) as f64 / 100.0
}

impl RenderOptions {
    /// Apply a JSON object of option overrides (unknown keys are an error). Used by `set_option` and config files.
    pub fn apply_json(&mut self, patch: &serde_json::Value) -> Result<(), String> {
        let mut current = serde_json::to_value(&*self).map_err(|e| e.to_string())?;
        let (Some(cur), Some(p)) = (current.as_object_mut(), patch.as_object()) else {
            return Err("options patch must be a JSON object".into());
        };
        for (k, v) in p {
            if !cur.contains_key(k) {
                return Err(format!("unknown option '{k}'"));
            }
            cur.insert(k.clone(), v.clone());
        }
        *self = serde_json::from_value(current).map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_intensity_steps_follow_f3d() {
        let step = |v: f64, up: bool| (step_light_intensity(v, up) * 1000.0).round() / 1000.0;
        assert_eq!(step(1.0, true), 1.05);
        assert_eq!(step(1.0, false), 0.98);
        assert_eq!(step(0.5, true), 0.52);
        assert_eq!(step(0.5, false), 0.49);
        assert_eq!(step(0.0, true), 0.01);
        assert_eq!(step(0.0, false), 0.0, "clamped at zero");
        assert_eq!(step(0.01, false), 0.0);
        assert_eq!(step(5.0, true), 5.1);
        assert_eq!(step(5.0, false), 4.95);
        assert_eq!(step(10.0, true), 10.25);
        assert_eq!(step(10.0, false), 9.9);
        assert_eq!(RenderOptions::default().light_intensity, 1.0);
        let mut o = RenderOptions::default();
        o.apply_json(&serde_json::json!({"light_intensity": 2.0})).unwrap();
        assert_eq!(o.light_intensity, 2.0);
    }

    #[test]
    fn patch_options() {
        let mut o = RenderOptions::default();
        o.apply_json(&serde_json::json!({"edges": true, "up": "+z", "width": 64})).unwrap();
        assert!(o.edges);
        assert_eq!(o.up, UpAxis::PosZ);
        assert_eq!(o.width, 64);
        assert!(o.apply_json(&serde_json::json!({"nope": 1})).is_err());
        assert!(o.apply_json(&serde_json::json!({"width": "x"})).is_err());
    }
}
