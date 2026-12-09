//! User configuration handed to the window by the CLI: key bindings from config files and the screenshot template.

use egui::{Key, Modifiers};
use std::path::PathBuf;
use std::sync::OnceLock;

/// Settings the CLI passes before `run`.
#[derive(Debug, Clone, Default)]
pub struct AppConfig {
    /// `--max-size` in MiB: dropped files and file navigation skip bigger files. Negative or `None`: no limit.
    pub max_size_mib: Option<f64>,
    /// `--screenshot-filename` (a template, see `igv_command::template`).
    pub screenshot_template: Option<String>,
    /// `(bind, commands)` from config `bindings` blocks, e.g. `("Ctrl+Shift+O", ["toggle ui.filename"])`. Each
    /// command is one line of F3D command-script syntax.
    pub bindings: Vec<(String, Vec<String>)>,
    /// `--animation-time`: show the snapshot at this time once the startup files are loaded.
    pub animation_time: Option<f64>,
    /// `--position`: initial window position `(x, y)` in physical pixels.
    pub window_position: Option<[i32; 2]>,
    /// `--interaction-test-record`: record window interactions as a replayable command log.
    pub interaction_test_record: Option<PathBuf>,
    /// `--interaction-test-play`: replay an interaction log after startup files load.
    pub interaction_test_play: Option<PathBuf>,
}

/// A parsed bind.
#[derive(Debug, Clone, PartialEq)]
pub struct Bind {
    pub ctrl: bool,
    pub shift: bool,
    /// `Any+`: matches whatever modifiers are held, but only when no exact bind matches.
    pub any: bool,
    pub key: Key,
}

/// Parse `Ctrl+Shift+O`, `Any+3`, `None+I`, `Enter`. `None` for interactions without a key (`Drop`) or unknown names.
pub fn parse_bind(s: &str) -> Option<Bind> {
    let parts: Vec<&str> = s.split('+').map(str::trim).collect();
    let (mut ctrl, mut shift, mut any) = (false, false, false);
    let mut rest = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        match (p.to_ascii_lowercase().as_str(), i + 1 == parts.len()) {
            ("ctrl", false) => ctrl = true,
            ("shift", false) => shift = true,
            ("any", false) => any = true,
            ("none", false) => {}
            _ => rest.push(*p),
        }
    }
    let name = rest.join("+");
    let key = Key::from_name(&name).or_else(|| Key::from_name(&name.to_ascii_uppercase()))?;
    Some(Bind { ctrl, shift, any, key })
}

struct Parsed {
    max_size_mib: Option<f64>,
    screenshot_template: Option<String>,
    bindings: Vec<(Bind, Vec<String>)>,
    animation_time: Option<f64>,
    window_position: Option<[i32; 2]>,
    interaction_test_record: Option<PathBuf>,
    interaction_test_play: Option<PathBuf>,
}

static CONFIG: OnceLock<Parsed> = OnceLock::new();

/// Install the configuration (first call wins).
pub fn configure(c: AppConfig) {
    let bindings = c
        .bindings
        .into_iter()
        .filter_map(|(b, cmds)| match parse_bind(&b) {
            Some(p) => Some((p, cmds)),
            None => {
                log::debug!("binding '{b}' is not a key interaction, ignored");
                None
            }
        })
        .collect();
    let _ = CONFIG.set(Parsed {
        max_size_mib: c.max_size_mib,
        screenshot_template: c.screenshot_template,
        bindings,
        animation_time: c.animation_time,
        window_position: c.window_position,
        interaction_test_record: c.interaction_test_record,
        interaction_test_play: c.interaction_test_play,
    });
}

/// Commands of the user binding for this key press: an exact modifier match first, then an `Any+` bind.
pub fn lookup(binds: &[(Bind, Vec<String>)], key: Key, mods: Modifiers) -> Option<&[String]> {
    binds
        .iter()
        .find(|(b, _)| !b.any && b.key == key && b.ctrl == mods.ctrl && b.shift == mods.shift)
        .or_else(|| binds.iter().find(|(b, _)| b.any && b.key == key))
        .map(|(_, c)| c.as_slice())
}

/// [`lookup`] against the installed configuration.
pub fn user_binding(key: Key, mods: Modifiers) -> Option<Vec<String>> {
    CONFIG.get().and_then(|c| lookup(&c.bindings, key, mods)).map(<[String]>::to_vec)
}

/// True when `path` is within `--max-size` (or no limit is set). Unreadable sizes pass, so the loader reports why.
pub fn within_max_size(path: &std::path::Path) -> bool {
    let Some(max) = CONFIG.get().and_then(|c| c.max_size_mib).filter(|m| *m >= 0.0) else { return true };
    std::fs::metadata(path).map_or(true, |m| (m.len() as f64) <= max * 1_048_576.0)
}

/// `--animation-time`, if given.
pub fn animation_time() -> Option<f64> {
    CONFIG.get().and_then(|c| c.animation_time)
}

/// `--position`, if given.
pub fn window_position() -> Option<[i32; 2]> {
    CONFIG.get().and_then(|c| c.window_position)
}

/// `--interaction-test-record`, if given.
pub fn interaction_test_record() -> Option<PathBuf> {
    CONFIG.get().and_then(|c| c.interaction_test_record.clone())
}

/// `--interaction-test-play`, if given.
pub fn interaction_test_play() -> Option<PathBuf> {
    CONFIG.get().and_then(|c| c.interaction_test_play.clone())
}

/// The screenshot filename template in effect.
pub fn screenshot_template() -> String {
    CONFIG
        .get()
        .and_then(|c| c.screenshot_template.clone())
        .unwrap_or_else(|| igv_command::template::DEFAULT_SCREENSHOT_TEMPLATE.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_binds() {
        let b = parse_bind("Ctrl+Shift+O").unwrap();
        assert_eq!((b.ctrl, b.shift, b.any, b.key), (true, true, false, Key::O));
        assert_eq!(parse_bind("Any+3").unwrap().key, Key::Num3);
        assert_eq!(parse_bind("None+I").unwrap(), parse_bind("I").unwrap());
        assert_eq!(parse_bind("Enter").unwrap().key, Key::Enter);
        assert_eq!(parse_bind("Delete").unwrap().key, Key::Delete);
        assert!(parse_bind("Drop").is_none());
    }

    #[test]
    fn exact_binds_beat_any() {
        let binds = vec![
            (parse_bind("Any+3").unwrap(), vec!["any".to_string()]),
            (parse_bind("Ctrl+3").unwrap(), vec!["ctrl".to_string()]),
            (parse_bind("O").unwrap(), vec!["plain".to_string()]),
        ];
        let ctrl = Modifiers { ctrl: true, ..Default::default() };
        let shift = Modifiers { shift: true, ..Default::default() };
        assert_eq!(lookup(&binds, Key::Num3, ctrl).unwrap(), ["ctrl"]);
        assert_eq!(lookup(&binds, Key::Num3, shift).unwrap(), ["any"]);
        assert_eq!(lookup(&binds, Key::Num3, Modifiers::NONE).unwrap(), ["any"]);
        assert_eq!(lookup(&binds, Key::O, Modifiers::NONE).unwrap(), ["plain"]);
        assert!(lookup(&binds, Key::O, shift).is_none());
    }
}
