//! Pure input mapping: keys and pointer gestures to commands. No window, no GPU.
//!
//! Every state change is expressed as a command name plus JSON params, executed through `Session::execute`, so a
//! key press is recorded in the history exactly like the same call from an agent.

use egui::{Key, Modifiers};
use igv_scene::{AntiAliasing, RenderOptions, ToneMapping};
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
    ToggleFps,
    ToggleConsole,
    CloseConsole,
    Fullscreen,
    Screenshot,
    /// Command-script lines from a user key binding in a config file.
    UserScript(Vec<String>),
    PrevFile,
    NextFile,
    Quit,
}

fn cmd(name: &'static str, params: Value) -> Option<Action> {
    Some(Action::Command { name, params })
}

fn set(options: Value) -> Option<Action> {
    cmd("set_options", json!({"options": options}))
}

/// A scalar array available for colouring: name and components per tuple.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayInfo {
    pub name: String,
    pub components: u32,
}

/// State a key binding may depend on.
pub struct KeyContext<'a> {
    pub options: &'a RenderOptions,
    pub orthographic: bool,
    pub arrays: &'a [ArrayInfo],
    pub console_open: bool,
}

pub fn next_aa(a: AntiAliasing) -> AntiAliasing {
    match a {
        AntiAliasing::None => AntiAliasing::Fxaa,
        AntiAliasing::Fxaa => AntiAliasing::Ssaa,
        AntiAliasing::Ssaa => AntiAliasing::None,
    }
}

pub fn next_tone(t: ToneMapping) -> ToneMapping {
    match t {
        ToneMapping::None => ToneMapping::Aces,
        ToneMapping::Aces => ToneMapping::Khronos,
        ToneMapping::Khronos => ToneMapping::None,
    }
}

/// Next colouring array name after the current one (`""` = first array). `None` when there are no arrays.
pub fn next_array(current: Option<&str>, arrays: &[ArrayInfo]) -> Option<String> {
    if arrays.is_empty() {
        return None;
    }
    let next = match current {
        None => 0,
        Some("") => 1 % arrays.len(),
        Some(c) => arrays.iter().position(|a| a.name == c).map_or(0, |i| (i + 1) % arrays.len()),
    };
    Some(arrays[next].name.clone())
}

/// Next colouring component: 0, 1, .. components-1, then magnitude (`None`).
pub fn next_component(current: Option<u32>, components: u32) -> Option<u32> {
    match current {
        None => Some(0),
        Some(c) if c + 1 < components => Some(c + 1),
        Some(_) => None,
    }
}

fn coloring_array<'a>(o: &RenderOptions, arrays: &'a [ArrayInfo]) -> Option<&'a ArrayInfo> {
    match o.scalar_coloring.as_deref() {
        None => None,
        Some("") => arrays.first(),
        Some(n) => arrays.iter().find(|a| a.name == n),
    }
}

/// Map a key press to an action (F3D-style bindings; see the cheat sheet).
pub fn key_action(key: Key, mods: Modifiers, c: &KeyContext) -> Option<Action> {
    let o = c.options;
    if mods.ctrl && !mods.shift {
        return match key {
            Key::P => Some(Action::Screenshot),
            Key::Y => set(json!({"up": "+y"})),
            Key::Z => set(json!({"up": "+z"})),
            Key::Q => Some(Action::Quit),
            _ => None,
        };
    }
    match key {
        Key::Escape => Some(if c.console_open { Action::CloseConsole } else { Action::Quit }),
        Key::Backtick => Some(Action::ToggleConsole),
        Key::Enter => cmd("reset_camera", json!({})),
        Key::Space => None, // reserved for animation playback
        Key::E => set(json!({"edges": !o.edges})),
        Key::G => set(json!({"grid": !o.grid})),
        Key::X => set(json!({"axes": !o.axes})),
        Key::S => set(json!({"scalar_coloring": if o.scalar_coloring.is_some() { Value::Null } else { json!("") }})),
        Key::B => set(json!({"scalar_bar": !o.scalar_bar})),
        Key::Y => {
            let comps = coloring_array(o, c.arrays).map_or(1, |a| a.components);
            if comps <= 1 {
                return None;
            }
            set(json!({"scalar_component": next_component(o.scalar_component, comps)}))
        }
        Key::C => next_array(o.scalar_coloring.as_deref(), c.arrays)
            .and_then(|n| set(json!({"scalar_coloring": n, "scalar_component": Value::Null}))),
        Key::Q => set(json!({"ambient_occlusion": !o.ambient_occlusion})),
        Key::A => set(json!({"anti_aliasing": next_aa(o.anti_aliasing)})),
        Key::T => set(json!({"tone_mapping": next_tone(o.tone_mapping)})),
        Key::R => set(json!({"raytracing": !o.raytracing})),
        Key::D => set(json!({"raytracing_denoise": !o.raytracing_denoise})),
        Key::P => set(json!({"opacity": if o.opacity.is_some_and(|v| v < 1.0) { Value::Null } else { json!(0.5) }})),
        Key::F => Some(Action::Fullscreen),
        Key::O | Key::Num5 => cmd("set_camera", json!({"orthographic": !c.orthographic})),
        Key::H => Some(Action::ToggleCheatSheet),
        Key::I | Key::N => Some(Action::ToggleInfo),
        Key::Z => Some(Action::ToggleFps),
        Key::ArrowLeft => Some(Action::PrevFile),
        Key::ArrowRight => Some(Action::NextFile),
        Key::ArrowUp => cmd("reload", json!({})),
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
    /// Double click position in points.
    pub double_click: Option<(f32, f32)>,
    /// Viewport size in points.
    pub screen: (f32, f32),
}

/// Degrees of orbit per window height of drag.
pub const ORBIT_DEG_PER_HEIGHT: f64 = 180.0;
/// Zoom exponent per window height of vertical drag.
pub const ZOOM_PER_HEIGHT: f64 = 2.5;
/// Zoom exponent per scroll point (a wheel notch is about 50 points).
pub const ZOOM_PER_SCROLL: f64 = 0.002;

/// Map pointer gestures to commands (F3D: left orbit, right or Ctrl+left zoom, middle or Shift+left pan, wheel zoom).
pub fn pointer_actions(p: &PointerFrame) -> Vec<Action> {
    let mut out = Vec::new();
    let h = f64::from(p.screen.1.max(1.0));
    let (dx, dy) = (f64::from(p.delta.0), f64::from(p.delta.1));
    if dx != 0.0 || dy != 0.0 {
        if p.middle || (p.left && p.shift) {
            out.extend(cmd("pan", json!({"dx": dx / h, "dy": dy / h})));
        } else if p.right || (p.left && p.ctrl) {
            out.extend(cmd("zoom", json!({"factor": (-dy / h * ZOOM_PER_HEIGHT).exp()})));
        } else if p.left {
            out.extend(cmd(
                "orbit",
                json!({"yaw": dx / h * ORBIT_DEG_PER_HEIGHT, "pitch": dy / h * ORBIT_DEG_PER_HEIGHT}),
            ));
        }
    }
    if p.scroll_y != 0.0 {
        out.extend(cmd("zoom", json!({"factor": (f64::from(p.scroll_y) * ZOOM_PER_SCROLL).exp()})));
    }
    if let Some((x, y)) = p.double_click {
        let w = f64::from(p.screen.0.max(1.0));
        out.extend(cmd(
            "pick",
            json!({"u": (f64::from(x) / w).clamp(0.0, 1.0), "v": (f64::from(y) / h).clamp(0.0, 1.0)}),
        ));
    }
    out
}

/// Cheat sheet rows: key, action.
pub const CHEAT_SHEET: &[(&str, &str)] = &[
    ("Left drag", "Orbit"),
    ("Right drag / Ctrl+Left drag", "Zoom"),
    ("Middle drag / Shift+Left drag", "Pan"),
    ("Wheel", "Zoom"),
    ("Double click", "Pick (show hit)"),
    ("Enter", "Reset camera"),
    ("E", "Edges"),
    ("G", "Grid"),
    ("X", "Axes"),
    ("S", "Scalar colouring on/off"),
    ("B", "Scalar bar"),
    ("C", "Cycle colouring array"),
    ("Y", "Cycle colouring component"),
    ("Q", "Ambient occlusion"),
    ("A", "Cycle anti-aliasing"),
    ("T", "Cycle tone mapping"),
    ("R", "Ray tracing"),
    ("D", "Denoise"),
    ("P", "Translucency"),
    ("O / 5", "Orthographic"),
    ("F", "Full screen"),
    ("H", "Cheat sheet"),
    ("I / N", "Info panel"),
    ("Z", "FPS counter"),
    ("Left / Right", "Previous / next file"),
    ("Up", "Reload"),
    ("F12 / Ctrl+P", "Screenshot (PNG in current directory)"),
    ("Ctrl+Y / Ctrl+Z", "Up axis +Y / +Z"),
    ("` (backtick)", "Console (any command, JSON params)"),
    ("Esc", "Close console, else quit"),
    ("Drop file", "Open"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn arrays() -> Vec<ArrayInfo> {
        vec![ArrayInfo { name: "p".into(), components: 1 }, ArrayInfo { name: "v".into(), components: 3 }]
    }

    fn act(key: Key, mods: Modifiers, o: &RenderOptions) -> Option<Action> {
        let a = arrays();
        key_action(key, mods, &KeyContext { options: o, orthographic: false, arrays: &a, console_open: false })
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
        assert_eq!(opts(act(Key::G, n, &o)), json!({"grid": true}));
        assert_eq!(opts(act(Key::X, n, &o)), json!({"axes": true}));
        assert_eq!(opts(act(Key::Q, n, &o)), json!({"ambient_occlusion": true}));
        assert_eq!(opts(act(Key::R, n, &o)), json!({"raytracing": true}));
        assert_eq!(opts(act(Key::D, n, &o)), json!({"raytracing_denoise": true}));
        assert_eq!(opts(act(Key::B, n, &o)), json!({"scalar_bar": true}));
        assert_eq!(opts(act(Key::S, n, &o)), json!({"scalar_coloring": ""}));
        assert_eq!(opts(act(Key::P, n, &o)), json!({"opacity": 0.5}));
        let mut on = o.clone();
        on.edges = true;
        on.scalar_coloring = Some("p".into());
        on.opacity = Some(0.5);
        assert_eq!(opts(act(Key::E, n, &on)), json!({"edges": false}));
        assert_eq!(opts(act(Key::S, n, &on)), json!({"scalar_coloring": null}));
        assert_eq!(opts(act(Key::P, n, &on)), json!({"opacity": null}));
    }

    #[test]
    fn cycles() {
        let mut o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(opts(act(Key::A, n, &o)), json!({"anti_aliasing": "ssaa"}));
        assert_eq!(opts(act(Key::T, n, &o)), json!({"tone_mapping": "none"}));
        o.scalar_coloring = Some("p".into());
        assert_eq!(opts(act(Key::C, n, &o)), json!({"scalar_coloring": "v", "scalar_component": null}));
        assert_eq!(act(Key::Y, n, &o), None, "p has one component");
        o.scalar_coloring = Some("v".into());
        assert_eq!(opts(act(Key::Y, n, &o)), json!({"scalar_component": 0}));
        o.scalar_component = Some(2);
        assert_eq!(opts(act(Key::Y, n, &o)), json!({"scalar_component": null}));
        assert_eq!(next_array(None, &arrays()).as_deref(), Some("p"));
        assert_eq!(next_array(Some(""), &arrays()).as_deref(), Some("v"));
        assert_eq!(next_array(None, &[]), None);
    }

    #[test]
    fn navigation_and_misc() {
        let o = RenderOptions::default();
        let n = Modifiers::NONE;
        assert_eq!(act(Key::Enter, n, &o), Some(Action::Command { name: "reset_camera", params: json!({}) }));
        assert_eq!(act(Key::ArrowUp, n, &o), Some(Action::Command { name: "reload", params: json!({}) }));
        assert_eq!(act(Key::ArrowLeft, n, &o), Some(Action::PrevFile));
        assert_eq!(act(Key::F12, n, &o), Some(Action::Screenshot));
        assert_eq!(act(Key::P, Modifiers::CTRL, &o), Some(Action::Screenshot));
        assert_eq!(act(Key::Space, n, &o), None);
        assert_eq!(act(Key::Escape, n, &o), Some(Action::Quit));
        assert_eq!(
            act(Key::O, n, &o),
            Some(Action::Command { name: "set_camera", params: json!({"orthographic": true}) })
        );
        let a = arrays();
        let c = KeyContext { options: &o, orthographic: true, arrays: &a, console_open: true };
        assert_eq!(key_action(Key::Escape, n, &c), Some(Action::CloseConsole));
        assert_eq!(
            key_action(Key::O, n, &c),
            Some(Action::Command { name: "set_camera", params: json!({"orthographic": false}) })
        );
    }

    #[test]
    fn every_toggle_is_a_valid_option_patch() {
        let mut o = RenderOptions::default();
        for k in [Key::E, Key::G, Key::X, Key::S, Key::B, Key::Q, Key::A, Key::T, Key::R, Key::D, Key::P] {
            let p = opts(act(k, Modifiers::NONE, &o));
            o.apply_json(&p).unwrap_or_else(|e| panic!("{k:?}: {e}"));
        }
    }

    #[test]
    fn pointer_mapping() {
        let base = PointerFrame { screen: (800.0, 600.0), ..Default::default() };
        let orbit = pointer_actions(&PointerFrame { delta: (60.0, -30.0), left: true, ..base.clone() });
        let Action::Command { name, params } = &orbit[0] else { panic!() };
        assert_eq!(*name, "orbit");
        assert!((params["yaw"].as_f64().unwrap() - 18.0).abs() < 1e-9);
        assert!((params["pitch"].as_f64().unwrap() + 9.0).abs() < 1e-9);
        let pan = pointer_actions(&PointerFrame { delta: (60.0, 0.0), left: true, shift: true, ..base.clone() });
        assert!(matches!(&pan[0], Action::Command { name: "pan", .. }));
        let pan2 = pointer_actions(&PointerFrame { delta: (0.0, 6.0), middle: true, ..base.clone() });
        assert!(matches!(&pan2[0], Action::Command { name: "pan", .. }));
        let zoom = pointer_actions(&PointerFrame { delta: (0.0, -60.0), right: true, ..base.clone() });
        let Action::Command { name: "zoom", params } = &zoom[0] else { panic!() };
        assert!(params["factor"].as_f64().unwrap() > 1.0, "dragging up zooms in");
        let ctrl = pointer_actions(&PointerFrame { delta: (0.0, 5.0), left: true, ctrl: true, ..base.clone() });
        assert!(matches!(&ctrl[0], Action::Command { name: "zoom", .. }));
        let wheel = pointer_actions(&PointerFrame { scroll_y: 50.0, ..base.clone() });
        let Action::Command { name: "zoom", params } = &wheel[0] else { panic!() };
        assert!((params["factor"].as_f64().unwrap() - 0.1f64.exp()).abs() < 1e-9);
        let pick = pointer_actions(&PointerFrame { double_click: Some((400.0, 150.0)), ..base.clone() });
        assert_eq!(pick, vec![Action::Command { name: "pick", params: json!({"u": 0.5, "v": 0.25}) }]);
        assert!(pointer_actions(&PointerFrame { delta: (5.0, 5.0), ..base }).is_empty(), "no button, no action");
    }

    #[test]
    fn cheat_sheet_unique() {
        let mut keys: Vec<_> = CHEAT_SHEET.iter().map(|r| r.0).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), CHEAT_SHEET.len());
    }
}
