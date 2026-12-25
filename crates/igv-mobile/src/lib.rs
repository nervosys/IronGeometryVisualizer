//! # igv-mobile
//!
//! Runs an IronGeometryVisualizer [`Session`](igv_command::Session) on a phone or tablet.
//!
//! One render thread owns the session, the GPU device and the surface. The host only sends it messages: surface
//! changes, touch movements, files and JSON commands. Touches therefore go from the native view to the camera without
//! passing through JavaScript, and neither a slow file nor a slow command can block the host's UI thread.
//!
//! Frames are drawn on demand: nothing runs while the picture stands still.

mod blit;
mod governor;
mod motion;
mod viewer;

#[cfg(target_os = "android")]
mod android;
#[cfg(target_vendor = "apple")]
mod apple;

pub use governor::Governor;
pub use motion::Motion;
pub use viewer::{SurfaceSource, Viewer};
