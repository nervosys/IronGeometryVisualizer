//! Compatibility layer between IronGeometryVisualizer and the Physicality suite.
//!
//! * [`to_igv_scene`] converts a `physicality_viz_core::Scene` into an `igv_scene::Scene` plus camera and options.
//! * [`add_findings_to_scene`] places verifier `Finding` markers, witness lines, and 3D callout annotations at their
//!   geometric locations.
//! * [`PhysicalityRenderer`] wraps any `igv_scene::RenderBackend` (including a shared-device `WgpuRenderer` for
//!   `physicality-gui`) and implements `physicality_viz_core::Renderer`.
//! * [`VizToolBridge`] forwards Physicality's `viz.*` agent tools to `igv-command` using one shared schema.
//! * [`from_igv_mesh`] goes the other way for triangle meshes.
//!
//! Honesty rules (VIZ_PLAN): everything that cannot be represented is recorded in `scene.provenance` as
//! `physicality: <what> not representable`, non-certified fields are flagged in `scene.metadata`
//! (`field.<name>.status`, `.units`, `.source`, `.caveat`), hatched/dimmed when rendered, and their caveat banners
//! are added to `scene.banners` so both rendered frames and agents see them.

mod agent;
mod convert;
mod polygonise;
mod renderer;

pub use agent::{VizToolBridge, VizToolSpec};
pub use convert::{add_findings_to_scene, from_igv_mesh, status_name, to_igv_scene};
pub use renderer::PhysicalityRenderer;

#[cfg(test)]
mod tests;
