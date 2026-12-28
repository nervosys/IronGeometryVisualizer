//! Raster PBR backend for IronGeometryVisualizer, built on wgpu.
//!
//! * Camera-relative rendering: per-instance `view * model * translate(origin)` is composed in `f64` and cast.
//! * Reverse-Z depth (`Depth32Float`, clear 0, `Greater`), HDR (`Rgba16Float`) colour, ACES / Khronos tone mapping.
//! * glTF metal-roughness PBR with image-based lighting, shadow map, SSAO, weighted blended OIT, FXAA / SSAA.
//! * 3D Gaussian splats: EWA projection, SH colour, per-frame GPU radix depth sort (CPU fallback), premultiplied-over blending.
//! * Points, lines, wireframe edges, grid, axes and scalar colouring with a scalar bar (labels: [`scalar_bar`]).
//! * Direct volume rendering of tetrahedral volumes: CPU resampling to a 3D texture, GPU ray marching.
//!
//! Every approximation that affects an image is reported in [`igv_scene::FrameMeta::approximations`].

pub mod axes_grid;
mod colormap;
mod env;
mod field;
mod final_shader;
mod gpu_sort;
mod gpu_types;
mod lens;
mod mipmap;
mod pipelines;
mod render;
pub mod scalar_bar;
mod scene_gpu;
mod splats;
mod timer;
mod volume;

pub use render::{WgpuRenderer, backend_preference, instance_flags, required_features};
pub use volume::{PreparedVolumeGrid, VolumeResampleRequest};

/// Test hook: the front-to-back splat order for a view-space z row (`z_view = dot(row, (p, 1))`). Not API.
#[doc(hidden)]
pub fn __splat_order(sd: &igv_scene::SplatData, zrow: [f32; 4], ortho: bool) -> Vec<u32> {
    splats::SplatRenderer::sort_order(sd, sd.len(), zrow, ortho)
}
