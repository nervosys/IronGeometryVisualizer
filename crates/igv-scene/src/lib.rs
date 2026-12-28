//! GPU-agnostic scene model for IronGeometryVisualizer.
//!
//! This crate is the contract between loading (`igv-load`), commands (`igv-command`) and the render backends
//! (`igv-render-wgpu`, `igv-render-rtx`). It holds no GPU types.
//!
//! Precision: sources are `f64`; GPU data is `f32`. Each mesh and point set stores its vertices relative to its own
//! `origin` (an `f64` offset), and instances carry `f64` world transforms. Backends compose
//! `view * transform * translate(origin)` in `f64` and only then cast, so large coordinates do not jitter.

pub mod animation;
pub mod boundary;
pub mod calc;
pub mod camera;
pub mod coloring;
pub mod field;
pub mod glyphs;
pub mod lic;
pub mod options;
pub mod pathlines;
pub mod probe;
pub mod report;
pub mod scene;
pub mod streamlines;
pub mod text;
mod timed;
pub mod volume;
pub mod volume_render;
pub mod walk;

pub use animation::{
    AnimationChannel, AnimationClip, AnimationSupport, ChannelPath, Interpolation, MorphBinding, MorphTarget,
    SceneCamera, SceneNode, SkinBinding, animation_support_for_extension, animation_support_for_path,
    mixed_animation_support_warning,
};
pub use boundary::{BoundaryPlot, BoundarySample, boundary_plot};
pub use calc::{CalcError, CalcInfo, calculate_mesh, calculate_volume};
pub use camera::{Camera, Projection, ViewKind, environment_frame};
pub use coloring::{ColorArray, ColorComponent, ColoringState, ColoringTarget};
pub use field::{
    FEATURES as FIELD_FEATURES, FieldLevel, Layer, OCCUPANCY_RES, OCCUPANCY_WORDS, RadianceField, half_to_f32,
};
pub use glyphs::{GlyphOptions, GlyphSample, GlyphShape, glyphs_mesh, glyphs_normals, glyphs_volume};
pub use lic::{Lic, LicOptions, lic_mesh};
pub use options::{
    AntiAliasing, BackfaceType, BlendingMode, Burn, FLOW_ARRAYS, InteractionStyle, Motion, PointSprites, RenderOptions,
    ToneMapping, UpAxis, parse_srgb_color, srgb_to_linear, step_light_intensity,
};
pub use pathlines::{ParticleStop, PathOptions, Pathlines, TraceMode, pathlines};
pub use probe::{
    FieldValue, LineSample, Probe, ProbeMethod, line_plot_mesh, line_plot_volume, probe_mesh, probe_volume,
};
pub use report::{FieldReport, PatchReport, mean_difference, patch_report};
pub use scene::{
    Aabb, AlphaMode, Annotation, Geometry, Instance, Light, LightKind, MeshData, PbrMaterial, PointData, ScalarArray,
    ScalarLocation, Scene, SplatData, Sweep, Texture, TextureTransforms, UvTransform, mul_affine2, parse_transform2d,
};
pub use streamlines::{
    Seeds, StopReason, StreamDirection, StreamInfo, StreamOptions, Streamlines, field_lines, patch_seeds, streamlines,
};
pub use volume::{
    Contours, Levels, Plane, VolumeMesh, clip_mesh, clip_volume, contour_lines, contours, iso_surface, slice_mesh,
    slice_volume,
};
pub use volume_render::{
    ImageVolume, VolumeGrid, image_volume_grid, image_volume_range, opacity_table, resample_volumes, volume_range_all,
};

use serde::{Deserialize, Serialize};
use std::path::Path;

/// An RGBA8 image, row-major, top row first, sRGB-encoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    #[serde(skip)]
    pub rgba8: Vec<u8>,
}

impl Image {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, rgba8: vec![0; (width as usize) * (height as usize) * 4] }
    }

    /// FNV-1a hash of the pixels: a stable fingerprint for deterministic-mode comparisons.
    pub fn hash(&self) -> u64 {
        fnv1a(&self.rgba8)
    }
}

/// Facts about a rendered frame. Agents receive this with every snapshot, so approximations are never hidden.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameMeta {
    /// Backend that produced the frame, e.g. `wgpu-vulkan`, `rtx-pathtracer`.
    pub backend: String,
    /// Samples per pixel accumulated (1 for raster without supersampling).
    pub samples: u32,
    /// Whether a denoiser altered the image.
    pub denoised: bool,
    /// Wall-clock time to produce the frame, in milliseconds.
    pub frame_ms: f64,
    /// Every approximation that affected this image, in words (e.g. "screen-space ambient occlusion").
    pub approximations: Vec<String>,
    /// GPU adapter name.
    pub adapter: String,
}

/// A rendered image and its metadata.
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub image: Image,
    pub meta: FrameMeta,
}

/// Errors returned by render backends.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("no suitable GPU adapter: {0}")]
    NoAdapter(String),
    #[error("backend unavailable: {0}")]
    Unavailable(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("gpu error: {0}")]
    Gpu(String),
}

impl RenderError {
    /// Stable machine-readable code for agents.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NoAdapter(_) => "no_adapter",
            Self::Unavailable(_) => "backend_unavailable",
            Self::Unsupported(_) => "unsupported",
            Self::Gpu(_) => "gpu_error",
        }
    }
}

/// A renderer. Raster and ray-tracing backends implement the same trait so the command layer can switch freely.
pub trait RenderBackend {
    /// Short identifier, e.g. `wgpu` or `rtx`.
    fn name(&self) -> &str;
    /// Render one frame offscreen. Backends may cache GPU resources keyed on `Scene::revision`.
    fn render(&mut self, scene: &Scene, camera: &Camera, options: &RenderOptions) -> Result<RenderOutput, RenderError>;
    /// Run a user final shader (F3D `--final-shader`, GLSL `vec4 pixel(vec2 uv)`) over an already finished,
    /// display-referred 8-bit image. Backends without a GPU post pass return `None`; this lets a backend that has no
    /// such pass of its own (ray tracing) borrow another one's.
    fn apply_final_shader(&mut self, _image: &Image, _source: &str, _time: f32) -> Option<Result<Image, RenderError>> {
        None
    }
    /// Write what later runs reuse (compiled pipelines) to disk now. Called before a process that ends without
    /// dropping its backends.
    fn save_caches(&mut self) {}
}

/// Errors returned when loading files.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("file not found: {0}")]
    NotFound(String),
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("io error: {0}")]
    Io(String),
    #[error("cancelled")]
    Cancelled,
}

impl LoadError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "not_found",
            Self::UnsupportedFormat(_) => "unsupported_format",
            Self::Parse(_) => "parse_error",
            Self::Io(_) => "io_error",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Information about a format the loader can read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatInfo {
    pub name: String,
    pub extensions: Vec<String>,
    pub carries: String,
    /// F3D animation support level (`none`, `unique`, `single`, `multi`).
    #[serde(default)]
    pub animation_support: AnimationSupport,
}

/// Turns files into scenes. Implemented by `igv-load` over IronGeometryConverter.
pub trait Loader: Send + Sync {
    fn load(&self, path: &Path) -> Result<Scene, LoadError>;
    /// Load `path`, optionally overriding format detection with a format name or extension (`--force-reader`).
    fn load_with_format(&self, path: &Path, format: Option<&str>) -> Result<Scene, LoadError> {
        let _ = format;
        self.load(path)
    }
    /// Load `path` with optional format override (`--force-reader`) and per-reader options (`set_reader_option` / `-D`).
    fn load_with_options(
        &self,
        path: &Path,
        format: Option<&str>,
        reader_options: &std::collections::BTreeMap<String, String>,
    ) -> Result<Scene, LoadError> {
        let _ = reader_options;
        self.load_with_format(path, format)
    }
    fn formats(&self) -> Vec<FormatInfo>;
}

/// 64-bit FNV-1a.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
