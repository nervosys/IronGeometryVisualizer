//! Compatibility layer between IronGeometryVisualizer and the Physicality suite.
//!
//! * [`to_igv_scene`] converts a `physicality_viz_core::Scene` into an `igv_scene::Scene` plus camera and options.
//! * [`PhysicalityRenderer`] wraps any `igv_scene::RenderBackend` and implements `physicality_viz_core::Renderer`.
//! * [`from_igv_mesh`] goes the other way for triangle meshes.
//!
//! Honesty rules (VIZ_PLAN): everything that cannot be represented is recorded in `scene.provenance` as
//! `physicality: <what> not representable`, and field status and units are carried into `scene.metadata`
//! (`field.<name>.status`, `.units`, `.source`, `.caveat`) so an agent reading the scene sees the caveats.

mod convert;
mod polygonise;
mod renderer;

pub use convert::{from_igv_mesh, status_name, to_igv_scene};
pub use renderer::PhysicalityRenderer;

#[cfg(test)]
mod tests;
