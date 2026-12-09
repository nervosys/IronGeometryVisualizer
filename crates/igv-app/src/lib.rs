//! Interactive window of `igv`: winit + wgpu + egui.
//!
//! Every input (mouse, keys, drops, console) becomes a command executed through `igv_command::Session::execute`,
//! so a human session is recorded in the command history exactly like an agent session and can be replayed.
//!
//! * `input`: pure key/pointer to command mapping (unit-tested without a window).
//! * `console`: console-line parsing and small pure helpers.
//! * `gfx`: surface, device, scene texture, blit and egui rendering.
//! * `ui`: overlays (info, FPS, cheat sheet, console, error toasts).
//! * `playback`: the playback clock in the window, with background prefetch of the next snapshot (no window).
//! * `app`: the event loop, rendering policy (redraw only on change; progressive ray tracing) and watch mode.

mod app;
mod console;
mod dialog;
mod gfx;
mod input;
mod playback;
mod ui;
mod userconf;

pub use app::{DeferredScript, ScriptOutcome, run, run_deferred, run_with_files};
pub use input::bindings_text;
pub use userconf::{AppConfig, configure};
