//! Pure input mapping: keys and pointer gestures to commands. No window, no GPU.
//!
//! Every state change is expressed as a command name plus JSON params, executed through `Session::execute`, so a
//! key press is recorded in the history exactly like the same call from an agent.

use egui::{Key, Modifiers};
use igv_scene::{AntiAliasing, InteractionStyle, RenderOptions, ToneMapping};
use serde_json::{Value, json};

/// What an input asks the app to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Run a session command.
    Command {
        name: &'static str,
        params: Value,
    },
    ToggleCheatSheet,
    ToggleInfo,
    ToggleConsole,
    /// F3D `:`: the one-line console.
    OpenMinimalConsole,
    CloseConsole,
    Fullscreen,
    Screenshot,
    /// F3D Ctrl + F12: no grid, axes or scalar bar, transparent background.
    MinimalScreenshot,
    /// Command-script lines from a user key binding in a config file.
    UserScript(Vec<String>),
    /// F3D Left / Right (Ctrl keeps the camera): load the previous or next file group.
    StepFile {
        forward: bool,
        keep_camera: bool,
    },
    Quit,
}

fn cmd(name: &'static str, params: Value) -> Option<Action> {
    Some(Action::Command { name, params })
}

fn set(options: Value) -> Option<Action> {
    cmd("set_options", json!({"options": options}))
}

/// State a key binding may depend on.
pub struct KeyContext<'a> {
    pub options: &'a RenderOptions,
    pub orthographic: bool,
    pub console_open: bool,
}

pub fn next_aa(a: AntiAliasing) -> AntiAliasing {
    match a {
        AntiAliasing::None => AntiAliasing::Fxaa,
        AntiAliasing::Fxaa => AntiAliasing::Ssaa,
        AntiAliasing::Ssaa => AntiAliasing::Taa,
        AntiAliasing::Taa => AntiAliasing::None,
    }
}

/// F3D's T toggles tone mapping on (Khronos neutral, F3D's operator) and off. ACES stays reachable with
/// `set_options` and counts as on, so the key turns it off.
pub fn toggle_tone(t: ToneMapping) -> ToneMapping {
    match t {
        ToneMapping::None => ToneMapping::Khronos,
        ToneMapping::Aces | ToneMapping::Khronos => ToneMapping::None,
    }
}

/// F3D camera hotkeys (`Any+1` .. `Any+9`): named views, 90 degree elevation and roll steps, orthographic toggle.
fn camera_digit(key: Key, c: &KeyContext) -> Option<Action> {
    match key {
        Key::Num1 => cmd("camera_view", json!({"view": "front"})),
        Key::Num2 => cmd("elevation", json!({"angle": -90.0})),
        Key::Num3 => cmd("camera_view", json!({"view": "right"})),
        Key::Num4 => cmd("roll", json!({"angle": -90.0})),
        Key::Num5 => cmd("set_camera", json!({"orthographic": !c.orthographic})),
        Key::Num6 => cmd("roll", json!({"angle": 90.0})),
        Key::Num7 => cmd("camera_view", json!({"view": "top"})),
        Key::Num8 => cmd("elevation", json!({"angle": 90.0})),
        Key::Num9 => cmd("camera_view", json!({"view": "isometric"})),
        _ => None,
    }
}

/// Map a key press to an action (F3D-style bindings; see the cheat sheet).
pub fn key_action(key: Key, mods: Modifiers, c: &KeyContext) -> Option<Action> {
    let o = c.options;
    // F3D binds the camera digits with the `Any` modifier, so they also work with Ctrl or Shift held.
    if let Some(a) = camera_digit(key, c) {
        return Some(a);
    }
    if key == Key::Space {
        // F3D: Space plays or pauses, Ctrl + Shift + Space plays backward.
        return match (mods.ctrl, mods.shift) {
            (false, false) => cmd("toggle_animation", json!({})),
            (true, true) => cmd("toggle_animation_backward", json!({})),
            _ => None,
        };
    }
    if mods.ctrl && !mods.shift {
        return match key {
            Key::P => cmd("increase_opacity", json!({})),
            Key::Y => set(json!({"up": "+y"})),
            Key::Z => set(json!({"up": "+z"})),
            Key::Q => Some(Action::Quit),
            Key::K => set(json!({"notifications": !o.notifications})),
            Key::F12 => Some(Action::MinimalScreenshot),
            Key::ArrowLeft => Some(Action::StepFile { forward: false, keep_camera: true }),
            Key::ArrowRight => Some(Action::StepFile { forward: true, keep_camera: true }),
            _ => None,
        };
    }
    match key {
        // F3D: Esc shows the console, or hides the console (and the minimal console). Quit is Ctrl+Q.
        Key::Escape => Some(if c.console_open { Action::CloseConsole } else { Action::ToggleConsole }),
        Key::Backtick => Some(Action::ToggleConsole),
        Key::Colon => Some(Action::OpenMinimalConsole),
        Key::Semicolon if mods.shift => Some(Action::OpenMinimalConsole),
        Key::Enter => cmd("reset_camera", json!({})),
        Key::E => set(json!({"edges": !o.edges})),
        Key::G => set(json!({"grid": !o.grid})),
        Key::X if mods.shift => set(json!({"axes_grid": !o.axes_grid})),
        Key::X => set(json!({"axes": !o.axes})),
        Key::S => cmd("cycle_coloring", json!({"target": "array"})),
        Key::B => set(json!({"scalar_bar": !o.scalar_bar})),
        Key::Y => cmd("cycle_coloring", json!({"target": "component"})),
        Key::C => cmd("cycle_coloring", json!({"target": "field"})),
        Key::Q => set(json!({"ambient_occlusion": !o.ambient_occlusion})),
        Key::A if mods.shift => set(json!({"armature": !o.armature})),
        Key::A => set(json!({"anti_aliasing": next_aa(o.anti_aliasing)})),
        Key::T => set(json!({"tone_mapping": toggle_tone(o.tone_mapping)})),
        Key::R => set(json!({"raytracing": !o.raytracing})),
        Key::D => set(json!({"raytracing_denoise": !o.raytracing_denoise})),
        Key::U => set(json!({"blur_background": !o.blur_background})),
        // F3D: P cycles the translucency blending mode; Shift + P and Ctrl + P step the opacity.
        Key::P if mods.shift => cmd("decrease_opacity", json!({})),
        Key::P => cmd("cycle_blending", json!({})),
        Key::F => set(json!({"hdri_ambient": !o.hdri_ambient})),
        Key::J => set(json!({"hdri_skybox": !o.hdri_skybox})),
        Key::F11 => Some(Action::Fullscreen),
        Key::Home => cmd("jump_to_frame", json!({"frame": 0})),
        Key::O => cmd("cycle_point_sprites", json!({})),
        Key::K => cmd("cycle_interactor_style", json!({})),
        Key::L if mods.shift => cmd("decrease_light_intensity", json!({})),
        Key::L => cmd("increase_light_intensity", json!({})),
        Key::H if mods.shift => set(json!({"scene_hierarchy": !o.scene_hierarchy})),
        Key::H => Some(Action::ToggleCheatSheet),
        Key::N if mods.shift => set(json!({"hdri_filename": !o.hdri_filename})),
        Key::N => set(json!({"filename": !o.filename})),
        Key::M => set(json!({"metadata": !o.metadata})),
        // F3D: V toggles volume rendering and I inverts its opacity function; the igv info panel moves to Shift + I.
        Key::I if mods.shift => Some(Action::ToggleInfo),
        Key::I => set(json!({"volume_inverse": !o.volume_inverse})),
        Key::Z => set(json!({"fps": !o.fps})),
        Key::V if mods.shift => cmd("cycle_verbose_level", json!({})),
        Key::V => cmd("toggle_volume_rendering", json!({})),
        Key::W => cmd("cycle_animation", json!({})),
        Key::ArrowLeft => Some(Action::StepFile { forward: false, keep_camera: false }),
        Key::ArrowRight => Some(Action::StepFile { forward: true, keep_camera: false }),
        Key::ArrowUp => cmd("reload", json!({})),
        Key::ArrowDown => cmd("add_current_directories", json!({})),
        Key::F12 => Some(Action::Screenshot),
        _ => None,
    }
}

/// One frame of pointer state (egui points).
#[derive(Debug, Clone, Default)]
pub struct PointerFrame {
    pub delta: (f32, f32),
    pub left: bool,
    pub right: bool,
    pub middle: bool,
    pub ctrl: bool,
    pub shift: bool,
    /// Wheel scroll in points, positive = scroll up (zoom in).
    pub scroll_y: f32,
    /// Pointer position in points (`None` when it is outside the window).
    pub pos: Option<(f32, f32)>,
    /// Double click position in points.
    pub double_click: Option<(f32, f32)>,
    /// Position of a left click (press and release without a drag) in points.
    pub click: Option<(f32, f32)>,
    /// Position of a middle click (press and release without a drag) in points.
    pub middle_click: Option<(f32, f32)>,
    /// Viewport size in points.
    pub screen: (f32, f32),
}

/// Degrees of orbit per window height of drag.
pub const ORBIT_DEG_PER_HEIGHT: f64 = 180.0;
/// Zoom exponent per window height of vertical drag.
pub const ZOOM_PER_HEIGHT: f64 = 2.5;
/// Zoom exponent per scroll point (a wheel notch is about 50 points).
pub const ZOOM_PER_SCROLL: f64 = 0.002;

/// Angle in degrees (y up) of a pointer position about the window centre, as VTK's `Spin` computes it.
fn spin_angle(pos: (f32, f32), screen: (f32, f32)) -> f64 {
    let (cx, cy) = (f64::from(screen.0) * 0.5, f64::from(screen.1) * 0.5);
    (-(f64::from(pos.1) - cy)).atan2(f64::from(pos.0) - cx).to_degrees()
}

/// Roll of a Ctrl + left drag: the change of the pointer angle about the window centre (VTK `Spin`, which calls
/// `Roll(newAngle - oldAngle)`), wrapped into (-180, 180].
pub fn spin_roll_deg(p: &PointerFrame) -> Option<f64> {
    let pos = p.pos?;
    let old = (pos.0 - p.delta.0, pos.1 - p.delta.1);
    let mut d = spin_angle(pos, p.screen) - spin_angle(old, p.screen);
    if d > 180.0 {
        d -= 360.0;
    } else if d <= -180.0 {
        d += 360.0;
    }
    Some(d)
}

/// `zoom` params for a factor, anchored at the pointer when Ctrl is held (F3D "zoom to mouse position").
fn zoom_params(p: &PointerFrame, factor: f64) -> Value {
    match (p.ctrl, p.pos) {
        (true, Some((x, y))) => {
            let (w, h) = (f64::from(p.screen.0.max(1.0)), f64::from(p.screen.1.max(1.0)));
            let u = (f64::from(x) / w).clamp(0.0, 1.0);
            let v = (f64::from(y) / h).clamp(0.0, 1.0);
            json!({"factor": factor, "anchor": [u, v]})
        }
        _ => json!({"factor": factor}),
    }
}

/// How pointer gestures are interpreted: the interaction style and the zoom direction.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PointerMode {
    pub style: InteractionStyle,
    /// F3D `--invert-zoom`: invert the right-button zoom drag.
    pub invert_zoom: bool,
    /// Clicks set gaussian splats on fire.
    pub burn: bool,
}

impl PointerMode {
    pub fn from_options(o: &RenderOptions) -> Self {
        Self { style: o.interaction_style, invert_zoom: o.invert_zoom, burn: o.burn_on_click }
    }
}

/// Map pointer gestures to commands (F3D: left orbit, Ctrl+left roll, right zoom, Ctrl+right and Ctrl+wheel zoom to
/// the pointer, middle or Shift+left pan, wheel zoom, middle click centres on the point under the cursor, and
/// Shift + middle click also moves forward or backward). The trackball style rotates freely; the 2D style never
/// rotates or rolls and pans on a left or middle drag.
pub fn pointer_actions(p: &PointerFrame, mode: &PointerMode) -> Vec<Action> {
    let mut out = Vec::new();
    let h = f64::from(p.screen.1.max(1.0));
    let w = f64::from(p.screen.0.max(1.0));
    let (dx, dy) = (f64::from(p.delta.0), f64::from(p.delta.1));
    let two_d = mode.style == InteractionStyle::TwoD;
    if dx != 0.0 || dy != 0.0 {
        if p.middle || (p.left && (p.shift || two_d)) {
            out.extend(cmd("pan", json!({"dx": dx / h, "dy": dy / h})));
        } else if p.left && p.ctrl {
            // Rolling is a rotation, so it is disabled in 2D.
            if let Some(angle) = spin_roll_deg(p).filter(|a| *a != 0.0 && !two_d) {
                out.extend(cmd("roll", json!({"angle": angle})));
            }
        } else if p.right {
            if p.shift && !two_d {
                if dx != 0.0 {
                    out.extend(cmd("rotate_hdri", json!({"angle": dx / w * 360.0})));
                }
            } else {
                let sign = if mode.invert_zoom { 1.0 } else { -1.0 };
                out.extend(cmd("zoom", zoom_params(p, (sign * dy / h * ZOOM_PER_HEIGHT).exp())));
            }
        } else if p.left {
            let (yaw, pitch) = (dx / h * ORBIT_DEG_PER_HEIGHT, dy / h * ORBIT_DEG_PER_HEIGHT);
            if mode.style == InteractionStyle::Trackball {
                out.extend(cmd("orbit", json!({"yaw": yaw, "pitch": pitch, "trackball": true})));
            } else {
                out.extend(cmd("orbit", json!({"yaw": yaw, "pitch": pitch})));
            }
        }
    }
    if p.scroll_y != 0.0 {
        out.extend(cmd("zoom", zoom_params(p, (f64::from(p.scroll_y) * ZOOM_PER_SCROLL).exp())));
    }
    if let Some((x, y)) = p.click.filter(|_| mode.burn) {
        out.extend(cmd(
            "burn",
            json!({"u": (f64::from(x) / w).clamp(0.0, 1.0), "v": (f64::from(y) / h).clamp(0.0, 1.0)}),
        ));
    }
    if let Some((x, y)) = p.double_click {
        out.extend(cmd(
            "pick",
            json!({"u": (f64::from(x) / w).clamp(0.0, 1.0), "v": (f64::from(y) / h).clamp(0.0, 1.0)}),
        ));
    }
    if let Some((x, y)) = p.middle_click {
        out.extend(cmd(
            "center_camera",
            json!({"u": (f64::from(x) / w).clamp(0.0, 1.0), "v": (f64::from(y) / h).clamp(0.0, 1.0), "depth": p.shift}),
        ));
    }
    out
}

/// Cheat sheet rows: key, action.
pub const CHEAT_SHEET: &[(&str, &str)] = &[
    ("Left drag", "Orbit"),
    ("Right drag", "Zoom"),
    ("Shift+Right drag", "Rotate HDRI horizontally"),
    ("Ctrl+Left drag", "Roll the camera"),
    ("Ctrl+Right drag / Ctrl+Wheel", "Zoom to the pointer"),
    ("Middle drag / Shift+Left drag", "Pan"),
    ("Wheel", "Zoom"),
    ("Middle click", "Centre on the point under the cursor"),
    ("Shift+Middle click", "Centre, also moving forward or backward"),
    ("K", "Cycle interaction style: default, trackball, 2d"),
    ("Double click", "Pick (show hit)"),
    ("Enter", "Reset camera"),
    ("E", "Edges"),
    ("G", "Grid"),
    ("X / Shift+X", "Axes / Axes grid"),
    ("S", "Cycle colouring array (ends in off)"),
    ("B", "Scalar bar"),
    ("C", "Cycle point data / cell data colouring"),
    ("Y", "Cycle colouring component (magnitude, components, direct)"),
    ("Q", "Ambient occlusion"),
    ("A / Shift+A", "Cycle anti-aliasing / Toggle armature"),
    ("T", "Toggle tone mapping"),
    ("R", "Ray tracing"),
    ("D", "Denoise"),
    ("Ctrl+P / Shift+P", "Opacity up / down"),
    ("P", "Cycle translucency blending mode (none, ddp, sort, sort_cpu, stochastic)"),
    ("O", "Cycle point sprite type"),
    ("5", "Orthographic"),
    ("1 / 3 / 7 / 9", "Front / right / top / isometric view"),
    ("2 / 8", "Elevation -90 / +90 degrees"),
    ("4 / 6", "Roll -90 / +90 degrees"),
    ("L / Shift+L", "Light intensity up / down"),
    ("F / J", "HDRI ambient lighting / HDRI skybox"),
    ("U", "Blur background (HDRI skybox)"),
    ("F11", "Full screen"),
    ("H / Shift+H", "Cheat sheet / Scene hierarchy"),
    ("V", "Volume rendering (forces colouring)"),
    ("I", "Invert the volume opacity function"),
    ("Shift+I", "Info panel"),
    ("N / Shift+N", "File name / HDRI file name"),
    ("M", "Scene metadata"),
    ("Z", "FPS counter"),
    ("Ctrl+K", "Notifications"),
    ("Shift+V", "Cycle verbosity"),
    ("Left / Right", "Previous / next file group (Ctrl keeps the camera)"),
    ("Space", "Play / pause animation or snapshots (Ctrl+Shift+Space: backward)"),
    ("Home", "Back to the start of the animation or snapshots"),
    ("Click", "Burn gaussian splats down to embers (camera walks, or --burn-on-click)"),
    ("W", "Cycle document animations (0..N, all, none)"),
    ("Up", "Reload"),
    ("Down", "Add the directories of the loaded files, reload"),
    ("F12", "Screenshot (PNG in the pictures folder)"),
    ("Ctrl+F12", "Minimal screenshot: no grid or axes, transparent background"),
    ("Ctrl+Y / Ctrl+Z", "Up axis +Y / +Z"),
    ("Esc / ` (backtick)", "Show or hide the console (Tab completes, Up / Down history)"),
    (": (colon)", "One-line console"),
    ("Ctrl+Q", "Quit"),
    ("Drop file", "Open (an .hdr or .exr sets the HDRI)"),
    ("Ctrl+Drop file", "Open as a scene file (skip HDRI extension check)"),
    ("Shift+Drop file", "Use the file as the HDRI, whatever its extension"),
];

/// The key map in F3D's `--list-bindings` layout: (group, key, what it does). Keys follow F3D's naming (`Shift+V`,
/// `Any+1`, `Return`). Only bindings igv has are listed; config-file bindings are not.
pub const BINDINGS: &[(&str, &str, &str)] = &[
    ("Scene", "C", "Cycle the coloring array"),
    ("Scene", "Y", "Cycle the coloring component"),
    ("Scene", "S", "Toggle scalar coloring"),
    ("Scene", "W", "Cycle animations"),
    ("Scene", "B", "Toggle the scalar bar"),
    ("Scene", "Q", "Toggle ambient occlusion"),
    ("Scene", "A", "Cycle anti-aliasing"),
    ("Scene", "Shift+A", "Toggle armature"),
    ("Scene", "T", "Toggle tone mapping"),
    ("Scene", "E", "Toggle edges display"),
    ("Scene", "X", "Toggle axes display"),
    ("Scene", "Shift+X", "Toggle axes grid display"),
    ("Scene", "G", "Toggle grid display"),
    ("Scene", "N", "Toggle the file name"),
    ("Scene", "M", "Toggle the metadata"),
    ("Scene", "Shift+N", "Toggle the HDRI file name"),
    ("Scene", "Shift+H", "Toggle the scene hierarchy"),
    ("Scene", "Z", "Toggle the FPS counter"),
    ("Scene", "V", "Toggle volume rendering"),
    ("Scene", "I", "Toggle inverse volume opacity"),
    ("Scene", "Shift+I", "Toggle the info panel (igv)"),
    ("Scene", "R", "Toggle ray tracing"),
    ("Scene", "D", "Toggle denoising when ray tracing"),
    ("Scene", "U", "Toggle background blur"),
    ("Scene", "O", "Cycle the point sprites type"),
    ("Scene", "P", "Cycle the translucency blending mode"),
    ("Scene", "K", "Cycle the interaction style"),
    ("Scene", "F", "Toggle HDRI ambient lighting"),
    ("Scene", "J", "Toggle HDRI skybox display"),
    ("Scene", "L", "Increase the lights intensity"),
    ("Scene", "Shift+L", "Decrease the lights intensity"),
    ("Scene", "Ctrl+P", "Increase the opacity"),
    ("Scene", "Shift+P", "Decrease the opacity"),
    ("Scene", "Ctrl+Y", "Set the scene up direction to +Y"),
    ("Scene", "Ctrl+Z", "Set the scene up direction to +Z"),
    ("Camera", "Any+1", "Front view camera"),
    ("Camera", "Any+2", "Rotate the camera down"),
    ("Camera", "Any+3", "Right view camera"),
    ("Camera", "Any+4", "Rotate the camera right"),
    ("Camera", "Any+5", "Toggle the orthographic projection"),
    ("Camera", "Any+6", "Rotate the camera left"),
    ("Camera", "Any+7", "Top view camera"),
    ("Camera", "Any+8", "Rotate the camera up"),
    ("Camera", "Any+9", "Isometric view camera"),
    ("Others", "H", "Cheatsheet"),
    ("Others", "Escape", "Console"),
    ("Others", "Colon", "Minimal console"),
    ("Others", "Ctrl+K", "Toggle notifications"),
    ("Others", "Ctrl+Q", "Stop the interactor"),
    ("Others", "Return", "Reset the camera to its initial parameters"),
    ("Others", "Left", "Load the previous file group"),
    ("Others", "Right", "Load the next file group"),
    ("Others", "Ctrl+Left", "Load the previous file group, keeping the camera"),
    ("Others", "Ctrl+Right", "Load the next file group, keeping the camera"),
    ("Others", "Space", "Play the animation (snapshot groups) if any"),
    ("Others", "Ctrl+Shift+Space", "Play the animation backward if any"),
    ("Others", "Home", "Go back to the start of the animation (igv)"),
    ("Others", "Up", "Reload the current file group"),
    ("Others", "Down", "Add the directories of the loaded files and reload"),
    ("Others", "F11", "Toggle full screen"),
    ("Others", "F12", "Take a screenshot"),
    ("Others", "Ctrl+F12", "Take a minimal screenshot"),
    ("Others", "Drop", "Add the dropped file to the scene, or set an .hdr / .exr as the HDRI"),
    ("Others", "Ctrl+Drop", "Add the dropped file to the scene"),
    ("Others", "Shift+Drop", "Set the dropped file as the HDRI"),
    ("Others", "Shift+V", "Cycle the verbose level"),
];

/// `--list-bindings` output, as F3D prints it: `Bindings:`, then each group (`  Scene:`) with its keys, the key padded
/// to 12 columns, and a blank line after each group.
pub fn bindings_text() -> String {
    use std::fmt::Write;
    let mut out = String::from("Bindings:\n");
    let mut groups: Vec<&str> = Vec::new();
    for (g, _, _) in BINDINGS {
        if !groups.contains(g) {
            groups.push(g);
        }
    }
    for g in groups {
        let _ = writeln!(out, " {g}:");
        for (_, key, doc) in BINDINGS.iter().filter(|(bg, _, _)| *bg == g) {
            let pad = if key.len() > 12 { format!("\n  {:12}", "") } else { String::new() };
            let _ = writeln!(out, "  {key:<12}{pad} {doc}");
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn act(key: Key, mods: Modifiers, o: &RenderOptions) -> Option<Action> {
        key_action(key, mods, &KeyContext { options: o, orthographic: false, console_open: false })
    }

    fn opts(a: Option<Action>) -> Value {
        match a {
            Some(Action::Command { name: "set_options", params }) => params["options"].clone(),
            other => panic!("not a set_options action: {other:?}"),
        }
    }

    #[test]
    fn toggles() {
        let o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(opts(act(Key::E, n, &o)), json!({"edges": true}));
        assert_eq!(opts(act(Key::A, Modifiers { shift: true, ..n }, &o)), json!({"armature": true}));
        assert_eq!(opts(act(Key::G, n, &o)), json!({"grid": true}));
        assert_eq!(opts(act(Key::X, n, &o)), json!({"axes": true}));
        assert_eq!(opts(act(Key::Q, n, &o)), json!({"ambient_occlusion": true}));
        assert_eq!(opts(act(Key::R, n, &o)), json!({"raytracing": true}));
        assert_eq!(opts(act(Key::D, n, &o)), json!({"raytracing_denoise": true}));
        assert_eq!(opts(act(Key::B, n, &o)), json!({"scalar_bar": true}));
        let mut on = o.clone();
        on.edges = true;
        on.scalar_coloring = Some("p".into());
        assert_eq!(opts(act(Key::E, n, &on)), json!({"edges": false}));
        assert_eq!(opts(act(Key::F, n, &o)), json!({"hdri_ambient": false}), "HDRI ambient defaults on");
        assert_eq!(opts(act(Key::F, n, &on)), json!({"hdri_ambient": false}));
        let mut off = o.clone();
        off.hdri_ambient = false;
        assert_eq!(opts(act(Key::F, n, &off)), json!({"hdri_ambient": true}));
    }

    #[test]
    fn cycles() {
        let mut o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(opts(act(Key::A, n, &o)), json!({"anti_aliasing": "ssaa"}));
        o.anti_aliasing = AntiAliasing::Ssaa;
        assert_eq!(opts(act(Key::A, n, &o)), json!({"anti_aliasing": "taa"}));
        o.anti_aliasing = AntiAliasing::Taa;
        assert_eq!(opts(act(Key::A, n, &o)), json!({"anti_aliasing": "none"}));
        o.tone_mapping = ToneMapping::Aces;
        assert_eq!(opts(act(Key::T, n, &o)), json!({"tone_mapping": "none"}), "T toggles; ACES counts as on");
        o.tone_mapping = ToneMapping::None;
        assert_eq!(opts(act(Key::T, n, &o)), json!({"tone_mapping": "khronos"}));
        o.tone_mapping = ToneMapping::Khronos;
        assert_eq!(opts(act(Key::T, n, &o)), json!({"tone_mapping": "none"}));
        let cyc = |k: Key, o: &RenderOptions| match act(k, Modifiers::NONE, o) {
            Some(Action::Command { name, .. }) => name,
            other => panic!("{other:?}"),
        };
        assert_eq!(cyc(Key::O, &o), "cycle_point_sprites");
        assert_eq!(cyc(Key::W, &o), "cycle_animation");
        // F3D: C flips point/cell data, S cycles the array, Y the component; the work is in `cycle_coloring`.
        let cycle = |k: Key| match act(k, Modifiers::NONE, &o) {
            Some(Action::Command { name: "cycle_coloring", params }) => params["target"].as_str().unwrap().to_string(),
            other => panic!("{other:?}"),
        };
        assert_eq!(cycle(Key::C), "field");
        assert_eq!(cycle(Key::S), "array");
        assert_eq!(cycle(Key::Y), "component");
    }

    #[test]
    fn navigation_and_misc() {
        let o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(act(Key::Enter, n, &o), Some(Action::Command { name: "reset_camera", params: json!({}) }));
        assert_eq!(act(Key::ArrowUp, n, &o), Some(Action::Command { name: "reload", params: json!({}) }));
        assert_eq!(act(Key::ArrowLeft, n, &o), Some(Action::StepFile { forward: false, keep_camera: false }));
        assert_eq!(act(Key::ArrowRight, n, &o), Some(Action::StepFile { forward: true, keep_camera: false }));
        let ctrl = Modifiers { ctrl: true, ..Modifiers::NONE };
        assert_eq!(act(Key::ArrowLeft, ctrl, &o), Some(Action::StepFile { forward: false, keep_camera: true }));
        assert_eq!(act(Key::ArrowRight, ctrl, &o), Some(Action::StepFile { forward: true, keep_camera: true }));
        assert_eq!(
            act(Key::ArrowDown, n, &o),
            Some(Action::Command { name: "add_current_directories", params: json!({}) })
        );
        assert_eq!(act(Key::F12, n, &o), Some(Action::Screenshot));
        assert_eq!(act(Key::F11, n, &o), Some(Action::Fullscreen));
        assert_eq!(act(Key::F, n, &o).map(|a| matches!(a, Action::Fullscreen)), Some(false), "F is HDRI ambient now");
        assert_eq!(act(Key::Space, n, &o), Some(Action::Command { name: "toggle_animation", params: json!({}) }));
        let both = Modifiers { ctrl: true, shift: true, ..Default::default() };
        assert_eq!(
            act(Key::Space, both, &o),
            Some(Action::Command { name: "toggle_animation_backward", params: json!({}) })
        );
        assert_eq!(act(Key::Space, ctrl, &o), None);
        assert_eq!(act(Key::Escape, n, &o), Some(Action::ToggleConsole), "Esc shows the console, it no longer quits");
        assert_eq!(act(Key::Q, Modifiers::CTRL, &o), Some(Action::Quit));
        assert_eq!(act(Key::Colon, n, &o), Some(Action::OpenMinimalConsole));
        assert_eq!(act(Key::Semicolon, Modifiers::SHIFT, &o), Some(Action::OpenMinimalConsole));
        assert_eq!(act(Key::Semicolon, n, &o), None);
        let c = KeyContext { options: &o, orthographic: true, console_open: true };
        assert_eq!(key_action(Key::Escape, n, &c), Some(Action::CloseConsole));
    }

    #[test]
    fn f3d_rebinds_o_p_t_f_and_ctrl_p() {
        let o = RenderOptions::default();
        let (n, ctrl, shift) = (Modifiers::NONE, Modifiers::CTRL, Modifiers::SHIFT);
        let cmd_name = |a: Option<Action>| match a {
            Some(Action::Command { name, params }) => (name, params),
            other => panic!("{other:?}"),
        };
        assert_eq!(cmd_name(act(Key::O, n, &o)), ("cycle_point_sprites", json!({})));
        assert_eq!(cmd_name(act(Key::P, ctrl, &o)), ("increase_opacity", json!({})));
        assert_eq!(cmd_name(act(Key::P, shift, &o)), ("decrease_opacity", json!({})));
        assert_eq!(cmd_name(act(Key::P, n, &o)), ("cycle_blending", json!({})));
        assert_ne!(act(Key::P, ctrl, &o), Some(Action::Screenshot), "Ctrl+P no longer takes a screenshot");
        // Orthographic stays on 5 only.
        assert_eq!(cmd_name(act(Key::Num5, n, &o)).0, "set_camera");
    }

    #[test]
    fn every_toggle_is_a_valid_option_patch() {
        let mut o = RenderOptions::default();
        for k in [Key::E, Key::G, Key::X, Key::B, Key::Q, Key::A, Key::T, Key::R, Key::D, Key::F, Key::U, Key::J] {
            let p = opts(act(k, Modifiers::NONE, &o));
            o.apply_json(&p).unwrap_or_else(|e| panic!("{k:?}: {e}"));
        }
    }

    #[test]
    fn pointer_mapping() {
        let base = PointerFrame { screen: (800.0, 600.0), ..Default::default() };
        let orbit = pointer_actions_d(&PointerFrame { delta: (60.0, -30.0), left: true, ..base.clone() });
        let Action::Command { name, params } = &orbit[0] else { panic!() };
        assert_eq!(*name, "orbit");
        assert!((params["yaw"].as_f64().unwrap() - 18.0).abs() < 1e-9);
        assert!((params["pitch"].as_f64().unwrap() + 9.0).abs() < 1e-9);
        let pan = pointer_actions_d(&PointerFrame { delta: (60.0, 0.0), left: true, shift: true, ..base.clone() });
        assert!(matches!(&pan[0], Action::Command { name: "pan", .. }));
        let pan2 = pointer_actions_d(&PointerFrame { delta: (0.0, 6.0), middle: true, ..base.clone() });
        assert!(matches!(&pan2[0], Action::Command { name: "pan", .. }));
        let zoom = pointer_actions_d(&PointerFrame { delta: (0.0, -60.0), right: true, ..base.clone() });
        let Action::Command { name: "zoom", params } = &zoom[0] else { panic!() };
        assert!(params["factor"].as_f64().unwrap() > 1.0, "dragging up zooms in");
        assert!(zoom[0] == Action::Command { name: "zoom", params: json!({"factor": params["factor"]}) });
        let wheel = pointer_actions_d(&PointerFrame { scroll_y: 50.0, ..base.clone() });
        let Action::Command { name: "zoom", params } = &wheel[0] else { panic!() };
        assert!((params["factor"].as_f64().unwrap() - 0.1f64.exp()).abs() < 1e-9);
        assert!(params.get("anchor").is_none(), "plain wheel zooms about the target");
        let pick = pointer_actions_d(&PointerFrame { double_click: Some((400.0, 150.0)), ..base.clone() });
        assert_eq!(pick, vec![Action::Command { name: "pick", params: json!({"u": 0.5, "v": 0.25}) }]);
        assert!(pointer_actions_d(&PointerFrame { delta: (5.0, 5.0), ..base }).is_empty(), "no button, no action");
    }

    fn pointer_actions_d(p: &PointerFrame) -> Vec<Action> {
        pointer_actions(p, &PointerMode::default())
    }

    fn base() -> PointerFrame {
        PointerFrame { screen: (800.0, 600.0), ..Default::default() }
    }

    #[test]
    fn middle_click_centres_and_shift_allows_depth() {
        let click = pointer_actions_d(&PointerFrame { middle_click: Some((200.0, 150.0)), ..base() });
        assert_eq!(
            click,
            vec![Action::Command { name: "center_camera", params: json!({"u": 0.25, "v": 0.25, "depth": false}) }]
        );
        let left = PointerFrame { click: Some((200.0, 150.0)), ..base() };
        assert!(pointer_actions_d(&left).is_empty(), "clicks burn only when asked to");
        assert_eq!(
            pointer_actions(&left, &PointerMode { burn: true, ..Default::default() }),
            vec![Action::Command { name: "burn", params: json!({"u": 0.25, "v": 0.25}) }]
        );
        let shift = pointer_actions_d(&PointerFrame { middle_click: Some((800.0, 600.0)), shift: true, ..base() });
        assert_eq!(
            shift,
            vec![Action::Command { name: "center_camera", params: json!({"u": 1.0, "v": 1.0, "depth": true}) }]
        );
        // A middle drag stays a pan and emits no click.
        let drag = pointer_actions_d(&PointerFrame { delta: (0.0, 6.0), middle: true, ..base() });
        assert!(matches!(&drag[..], [Action::Command { name: "pan", .. }]));
        // The emitted command exists in the command layer.
        assert!(igv_command::specs().iter().any(|s| s.name == "center_camera"));
    }

    #[test]
    fn k_cycles_the_interaction_style() {
        let o = RenderOptions::default();
        assert_eq!(
            act(Key::K, Modifiers::NONE, &o),
            Some(Action::Command { name: "cycle_interactor_style", params: json!({}) })
        );
        assert!(igv_command::specs().iter().any(|s| s.name == "cycle_interactor_style"));
    }

    #[test]
    fn trackball_and_2d_pointer_mapping() {
        let trackball = PointerMode { style: InteractionStyle::Trackball, invert_zoom: false, burn: false };
        let two_d = PointerMode { style: InteractionStyle::TwoD, invert_zoom: false, burn: false };
        let drag = PointerFrame { delta: (60.0, -30.0), left: true, ..base() };
        let (name, params) = cam(pointer_actions(&drag, &trackball).first().cloned());
        assert_eq!(name, "orbit");
        assert_eq!(params["trackball"], true);
        let (name, params) = cam(pointer_actions(&drag, &PointerMode::default()).first().cloned());
        assert_eq!(name, "orbit");
        assert!(params.get("trackball").is_none());
        // 2D: left and middle drags pan, nothing rotates or rolls.
        for f in [
            PointerFrame { delta: (60.0, -30.0), left: true, ..base() },
            PointerFrame { delta: (60.0, -30.0), middle: true, ..base() },
        ] {
            let (name, params) = cam(pointer_actions(&f, &two_d).first().cloned());
            assert_eq!(name, "pan");
            assert!((params["dx"].as_f64().unwrap() - 0.1).abs() < 1e-9);
        }
        let roll = PointerFrame { delta: (0.0, -100.0), pos: Some((500.0, 200.0)), left: true, ctrl: true, ..base() };
        assert!(!pointer_actions(&roll, &PointerMode::default()).is_empty());
        assert!(
            !pointer_actions(&roll, &two_d).iter().any(|a| matches!(a, Action::Command { name: "roll" | "orbit", .. })),
            "no rotation in 2D"
        );
        // Zoom and wheel still work in 2D.
        let zoom = PointerFrame { delta: (0.0, -60.0), right: true, ..base() };
        assert_eq!(cam(pointer_actions(&zoom, &two_d).first().cloned()).0, "zoom");
        let wheel = PointerFrame { scroll_y: 50.0, ..base() };
        assert_eq!(cam(pointer_actions(&wheel, &two_d).first().cloned()).0, "zoom");
        assert_eq!(PointerMode::from_options(&RenderOptions::default()), PointerMode::default());
    }

    #[test]
    fn invert_zoom_flips_the_right_drag_only() {
        let inv = PointerMode { style: InteractionStyle::Default, invert_zoom: true, burn: false };
        let up = PointerFrame { delta: (0.0, -60.0), right: true, ..base() };
        let normal = cam(pointer_actions(&up, &PointerMode::default()).first().cloned()).1["factor"].as_f64().unwrap();
        let inverted = cam(pointer_actions(&up, &inv).first().cloned()).1["factor"].as_f64().unwrap();
        assert!(normal > 1.0 && inverted < 1.0);
        assert!((normal * inverted - 1.0).abs() < 1e-9);
        // Ctrl + right drag inverts too and keeps its anchor; the wheel does not invert.
        let ctrl = PointerFrame { ctrl: true, pos: Some((400.0, 300.0)), ..up.clone() };
        let (_, params) = cam(pointer_actions(&ctrl, &inv).first().cloned());
        assert!(params["factor"].as_f64().unwrap() < 1.0 && params["anchor"] == json!([0.5, 0.5]));
        let wheel = PointerFrame { scroll_y: 50.0, ..base() };
        let (_, params) = cam(pointer_actions(&wheel, &inv).first().cloned());
        assert!(params["factor"].as_f64().unwrap() > 1.0);
        let mut o = RenderOptions::default();
        o.apply_json(&json!({"invert_zoom": true, "interaction_style": "trackball"})).unwrap();
        assert_eq!(
            PointerMode::from_options(&o),
            PointerMode { style: InteractionStyle::Trackball, invert_zoom: true, burn: false }
        );
    }

    fn cam(a: Option<Action>) -> (&'static str, Value) {
        match a {
            Some(Action::Command { name, params }) => (name, params),
            other => panic!("not a command: {other:?}"),
        }
    }

    #[test]
    fn camera_hotkeys_follow_f3d() {
        let o = RenderOptions::default();
        let n = Modifiers::NONE;
        for (key, name, params) in [
            (Key::Num1, "camera_view", json!({"view": "front"})),
            (Key::Num2, "elevation", json!({"angle": -90.0})),
            (Key::Num3, "camera_view", json!({"view": "right"})),
            (Key::Num4, "roll", json!({"angle": -90.0})),
            (Key::Num5, "set_camera", json!({"orthographic": true})),
            (Key::Num6, "roll", json!({"angle": 90.0})),
            (Key::Num7, "camera_view", json!({"view": "top"})),
            (Key::Num8, "elevation", json!({"angle": 90.0})),
            (Key::Num9, "camera_view", json!({"view": "isometric"})),
        ] {
            assert_eq!(act(key, n, &o), Some(Action::Command { name, params: params.clone() }), "{key:?}");
            // F3D binds these with the Any modifier.
            assert_eq!(act(key, Modifiers::CTRL, &o), Some(Action::Command { name, params: params.clone() }));
            assert_eq!(act(key, Modifiers::SHIFT, &o), Some(Action::Command { name, params }));
        }
        assert_eq!(act(Key::Num0, n, &o), None);
    }

    #[test]
    fn camera_hotkey_commands_are_valid_and_scripts_use_f3d_names() {
        // Every command a hotkey emits exists in the command layer's schema list.
        let o = RenderOptions::default();
        let known: Vec<_> = igv_command::specs().iter().map(|s| s.name).collect();
        for key in [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num6, Key::Num7, Key::Num8, Key::Num9, Key::L] {
            let (name, _) = cam(act(key, Modifiers::NONE, &o));
            assert!(known.contains(&name), "{name}");
        }
    }

    #[test]
    fn light_intensity_keys() {
        let o = RenderOptions::default();
        assert_eq!(cam(act(Key::L, Modifiers::NONE, &o)).0, "increase_light_intensity");
        assert_eq!(cam(act(Key::L, Modifiers::SHIFT, &o)).0, "decrease_light_intensity");
    }

    #[test]
    fn ctrl_left_drag_rolls_and_ctrl_zoom_anchors() {
        let base = PointerFrame { screen: (800.0, 600.0), ..Default::default() };
        // Pointer right of centre moving up (screen y decreases): counter-clockwise, positive roll of 90/..
        let roll = pointer_actions_d(&PointerFrame {
            delta: (0.0, -100.0),
            pos: Some((500.0, 200.0)),
            left: true,
            ctrl: true,
            ..base.clone()
        });
        let (name, params) = cam(roll.first().cloned());
        assert_eq!(name, "roll");
        let expect = (-(200.0f64 - 300.0)).atan2(100.0).to_degrees() - (-(300.0f64 - 300.0)).atan2(100.0).to_degrees();
        assert!(expect > 0.0 && (params["angle"].as_f64().unwrap() - expect).abs() < 1e-9);
        // A wrap across the negative x axis stays small.
        let wrap = PointerFrame { delta: (0.0, -10.0), pos: Some((100.0, 295.0)), ..base.clone() };
        assert!(spin_roll_deg(&wrap).unwrap().abs() < 10.0);
        assert_eq!(spin_roll_deg(&base), None);
        // No roll when the pointer position is unknown; Ctrl+left never zooms any more.
        let none = pointer_actions_d(&PointerFrame { delta: (0.0, 5.0), left: true, ctrl: true, ..base.clone() });
        assert!(none.is_empty());
        // Ctrl + wheel and Ctrl + right drag anchor to the pointer (normalised, top-left origin).
        let wheel =
            pointer_actions_d(&PointerFrame { scroll_y: 50.0, ctrl: true, pos: Some((200.0, 150.0)), ..base.clone() });
        let (name, params) = cam(wheel.first().cloned());
        assert_eq!(name, "zoom");
        assert_eq!(params["anchor"], json!([0.25, 0.25]));
        let drag = pointer_actions_d(&PointerFrame {
            delta: (0.0, -60.0),
            right: true,
            ctrl: true,
            pos: Some((800.0, 600.0)),
            ..base.clone()
        });
        let (name, params) = cam(drag.first().cloned());
        assert_eq!(name, "zoom");
        assert_eq!(params["anchor"], json!([1.0, 1.0]));
        assert!(params["factor"].as_f64().unwrap() > 1.0);
    }

    #[test]
    fn overlay_keys_toggle_options() {
        let mut o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(opts(act(Key::Z, n, &o)), json!({"fps": true}));
        assert_eq!(opts(act(Key::N, n, &o)), json!({"filename": true}));
        assert_eq!(opts(act(Key::N, Modifiers::SHIFT, &o)), json!({"hdri_filename": true}));
        assert_eq!(opts(act(Key::M, n, &o)), json!({"metadata": true}));
        assert_eq!(opts(act(Key::K, Modifiers::CTRL, &o)), json!({"notifications": true}));
        assert_eq!(act(Key::I, Modifiers::SHIFT, &o), Some(Action::ToggleInfo));
        assert_eq!(opts(act(Key::I, n, &o)), json!({"volume_inverse": true}));
        assert_eq!(act(Key::V, n, &o), Some(Action::Command { name: "toggle_volume_rendering", params: json!({}) }));
        o.fps = true;
        o.notifications = true;
        assert_eq!(opts(act(Key::Z, n, &o)), json!({"fps": false}));
        assert_eq!(opts(act(Key::K, Modifiers::CTRL, &o)), json!({"notifications": false}));
        assert_eq!(
            act(Key::V, Modifiers::SHIFT, &o),
            Some(Action::Command { name: "cycle_verbose_level", params: json!({}) })
        );
        assert_eq!(act(Key::F12, Modifiers::CTRL, &o), Some(Action::MinimalScreenshot));
        assert_eq!(act(Key::K, n, &o), Some(Action::Command { name: "cycle_interactor_style", params: json!({}) }));
    }

    #[test]
    fn bindings_text_follows_f3d_layout() {
        let t = bindings_text();
        assert!(
            t.starts_with(
                "Bindings:
 Scene:
  C            Cycle"
            ),
            "{t}"
        );
        assert!(t.contains(
            "
 Camera:
  Any+1        Front view camera
"
        ));
        assert!(t.contains(
            "
 Others:
"
        ));
        assert!(t.contains(
            "  Shift+V      Cycle the verbose level
"
        ));
        assert!(
            t.ends_with(
                "

"
            ),
            "a blank line closes each group"
        );
        let mut keys: Vec<_> = BINDINGS.iter().map(|b| (b.0, b.1)).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), BINDINGS.len(), "no duplicate binding within a group");
        // Every plain letter key in the list does something.
        let o = RenderOptions { scalar_coloring: Some("v".into()), ..Default::default() };
        for (_, key, _) in BINDINGS.iter().filter(|b| b.1.len() == 1 && b.1.chars().all(|c| c.is_ascii_uppercase())) {
            let k = egui::Key::from_name(key).unwrap();
            assert!(act(k, Modifiers::NONE, &o).is_some(), "{key} is listed but unbound");
        }
    }

    #[test]
    fn cheat_sheet_unique() {
        let mut keys: Vec<_> = CHEAT_SHEET.iter().map(|r| r.0).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), CHEAT_SHEET.len());
    }

    #[test]
    fn new_f3d_keybinds_and_hdri_drag() {
        let o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(opts(act(Key::X, Modifiers::SHIFT, &o)), json!({"axes_grid": true}));
        assert_eq!(opts(act(Key::J, n, &o)), json!({"hdri_skybox": true}));
        assert_eq!(opts(act(Key::H, Modifiers::SHIFT, &o)), json!({"scene_hierarchy": true}));
        assert_eq!(opts(act(Key::U, n, &o)), json!({"blur_background": true}));
        assert_eq!(act(Key::P, n, &o), Some(Action::Command { name: "cycle_blending", params: json!({}) }));

        let pf = PointerFrame {
            delta: (100.0, 0.0),
            right: true,
            shift: true,
            screen: (400.0, 200.0),
            ..Default::default()
        };
        let a = pointer_actions(&pf, &PointerMode::default());
        assert_eq!(a, vec![Action::Command { name: "rotate_hdri", params: json!({"angle": 90.0}) }]);
        // Disabled in 2D mode: falls back to zoom.
        let a2d = pointer_actions(&pf, &PointerMode { style: InteractionStyle::TwoD, invert_zoom: false, burn: false });
        assert!(matches!(a2d.as_slice(), [Action::Command { name: "zoom", .. }]));
    }
}
