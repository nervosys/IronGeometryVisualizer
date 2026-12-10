//! F3D command scripts (`--command-script`): one command per line, shell-like tokens, `#` comments.
//!
//! Syntax follows F3D's `07-COMMANDS.md`: tokens split on whitespace; quotes (backtick, single, double) group a
//! token and a different quote character inside is literal; a backslash makes the next character literal; an
//! unterminated quote or a trailing backslash is an error; `#` outside quotes starts a comment (`\#` is a literal
//! `#`).

use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Longest alias chain followed before giving up (an alias that names itself, directly or not, is an error).
pub const ALIAS_DEPTH: usize = 8;

/// An alias name is one token of letters, digits, `_`, `-`, `.` or `:`, and is not `alias` itself.
pub fn valid_alias_name(name: &str) -> bool {
    !name.is_empty()
        && name != "alias"
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
}

/// Expand an alias at the start of a command line: the first word is replaced by its target, the rest of the line is
/// kept verbatim, and the result is expanded again (so aliases can name aliases) up to [`ALIAS_DEPTH`] times.
pub fn expand_alias_line(aliases: &BTreeMap<String, String>, line: &str) -> Result<String, String> {
    let mut cur = line.trim().to_string();
    for _ in 0..ALIAS_DEPTH {
        let (word, rest) = match cur.split_once(char::is_whitespace) {
            Some((w, r)) => (w, r.trim_start()),
            None => (cur.as_str(), ""),
        };
        let Some(target) = aliases.get(word) else {
            return Ok(cur);
        };
        cur = if rest.is_empty() { target.clone() } else { format!("{target} {rest}") };
    }
    Err(format!("alias expansion of '{}' is too deep (does an alias refer to itself?)", line.trim()))
}

/// Split one script line into tokens, dropping the comment. Errors describe the syntax problem.
pub fn tokenize(line: &str) -> Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            cur.push(chars.next().ok_or("escape at end of line")?);
            in_token = true;
        } else if quote == Some(c) {
            quote = None;
        } else if quote.is_some() {
            cur.push(c);
        } else if matches!(c, '"' | '\'' | '`') {
            quote = Some(c);
            in_token = true;
        } else if c == '#' {
            break;
        } else if c.is_whitespace() {
            if in_token {
                tokens.push(std::mem::take(&mut cur));
                in_token = false;
            }
        } else {
            cur.push(c);
            in_token = true;
        }
    }
    if let Some(q) = quote {
        return Err(format!("unterminated quote {q}"));
    }
    if in_token {
        tokens.push(cur);
    }
    Ok(tokens)
}

/// Every command name `translate` understands (F3D `07-COMMANDS.md` names and the igv ones scripts accept), for Tab
/// completion.
pub const SCRIPT_COMMANDS: &[&str] = &[
    "set",
    "set_reader_option",
    "toggle",
    "reset",
    "print",
    "print_config_info",
    "print_coloring_info",
    "print_mesh_info",
    "cycle_coloring",
    "reset_camera",
    "reload_current_file_group",
    "cycle_anti_aliasing",
    "cycle_blending",
    "cycle_point_sprites",
    "cycle_verbose_level",
    "toggle_volume_rendering",
    "take_minimal_screenshot",
    "increase_opacity",
    "decrease_opacity",
    "cycle_interactor_style",
    "increase_light_intensity",
    "decrease_light_intensity",
    "print_scene_info",
    "print_options_info",
    "remove_file_groups",
    "remove_current_file_group",
    "load_previous_file_group",
    "load_next_file_group",
    "add_current_directories",
    "help",
    "clear",
    "alias",
    "roll_camera",
    "elevation_camera",
    "azimuth_camera",
    "rotate_hdri",
    "set_camera",
    "add_files",
    "add_files_or_set_hdri",
    "open_file_dialog",
    "take_screenshot",
    "screenshot",
    "render",
    "exit",
    "stop_interactor",
    "toggle_animation",
    "toggle_animation_backward",
    "cycle_animation",
    "jump_to_frame",
    "jump_to_keyframe",
];

/// One translated script command: the igv command(s) it runs, or a request to stop the script.
pub enum Step {
    Run(Vec<(String, Value)>),
    Exit,
}

fn argc(name: &str, args: &[String], min: usize, max: usize) -> Result<(), String> {
    if args.len() < min || args.len() > max {
        let want = if min == max { min.to_string() } else { format!("{min} to {max}") };
        return Err(format!("{name} takes {want} argument(s), got {}", args.len()));
    }
    Ok(())
}

fn angle(name: &str, s: &str) -> Result<f64, String> {
    s.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("{name}: '{s}' is not a number"))
}

/// Map an F3D command and its arguments to igv commands. `Err(None)` is an unknown command; `Err(Some(m))` is bad
/// arguments.
pub fn translate(name: &str, args: &[String]) -> Result<Step, Option<String>> {
    let bad = Some;
    let one = |n: &str, p: Value| Ok(Step::Run(vec![(n.to_string(), p)]));
    match name {
        "set" => {
            if args.len() < 2 {
                return Err(bad("set takes an option name and a value".into()));
            }
            one("set", json!({"option": args[0], "value": args[1..].join(",")}))
        }
        "set_reader_option" => {
            if args.len() < 2 {
                return Err(bad("set_reader_option takes Reader.option and a value".into()));
            }
            one("set_reader_option", json!({"option": args[0], "value": args[1..].join(" ")}))
        }
        "toggle" | "reset" | "print" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one(name, json!({"option": args[0]}))
        }
        "print_config_info"
        | "print_coloring_info"
        | "print_mesh_info"
        | "reset_camera"
        | "reload_current_file_group"
        | "cycle_anti_aliasing"
        | "increase_opacity"
        | "decrease_opacity"
        | "cycle_interactor_style"
        | "increase_light_intensity"
        | "decrease_light_intensity"
        | "print_scene_info"
        | "print_options_info"
        | "remove_file_groups" => {
            argc(name, args, 0, 0).map_err(bad)?;
            let target = match name {
                "reload_current_file_group" => "reload",
                "print_scene_info" => "stats",
                "print_options_info" => "get_options",
                "remove_file_groups" => "clear",
                n => n,
            };
            one(target, json!({}))
        }
        "remove_current_file_group" | "add_current_directories" | "open_file_dialog" => {
            argc(name, args, 0, 0).map_err(bad)?;
            one(name, json!({}))
        }
        "load_previous_file_group" | "load_next_file_group" => {
            argc(name, args, 0, 1).map_err(bad)?;
            let keep = match args.first().map(|a| a.to_ascii_lowercase()) {
                None => false,
                Some(a) if matches!(a.as_str(), "true" | "1" | "yes" | "on") => true,
                Some(a) if matches!(a.as_str(), "false" | "0" | "no" | "off") => false,
                Some(a) => return Err(bad(format!("{name}: '{a}' is not a boolean (keep_camera)"))),
            };
            one(name, json!({"keep_camera": keep}))
        }
        "help" => one("describe", json!({})),
        // F3D's `clear` clears the console. A script has no console, so it does nothing here; the app's console
        // handles it before the line reaches a script. (igv's own `clear`, which empties the scene, is
        // `remove_file_groups` in scripts.)
        "clear" => {
            argc(name, args, 0, 0).map_err(bad)?;
            Ok(Step::Run(Vec::new()))
        }
        "alias" => {
            if args.len() < 2 {
                return Err(bad("alias takes a name and a command".into()));
            }
            one("alias", json!({"name": args[0], "command": args[1..].join(" ")}))
        }
        "toggle_animation" | "toggle_animation_backward" | "cycle_animation" => {
            argc(name, args, 0, 0).map_err(bad)?;
            one(name, json!({}))
        }
        // F3D `jump_to_frame n relative`; steps by snapshot or scene animation frame.
        "jump_to_frame" => {
            argc(name, args, 1, 2).map_err(bad)?;
            let frame =
                args[0].parse::<i64>().map_err(|_| bad(format!("jump_to_frame: '{}' is not an integer", args[0])))?;
            let relative = match args.get(1).map(|a| a.to_ascii_lowercase()) {
                None => false,
                Some(a) if matches!(a.as_str(), "true" | "1" | "yes" | "on") => true,
                Some(a) if matches!(a.as_str(), "false" | "0" | "no" | "off") => false,
                Some(a) => return Err(bad(format!("jump_to_frame: '{a}' is not a boolean (relative)"))),
            };
            one(name, json!({"frame": frame, "relative": relative}))
        }
        "jump_to_keyframe" => {
            argc(name, args, 1, 2).map_err(bad)?;
            let kf = args[0]
                .parse::<i64>()
                .map_err(|_| bad(format!("jump_to_keyframe: '{}' is not an integer", args[0])))?;
            let relative = match args.get(1).map(|a| a.to_ascii_lowercase()) {
                None => false,
                Some(a) if matches!(a.as_str(), "true" | "1" | "yes" | "on") => true,
                Some(a) if matches!(a.as_str(), "false" | "0" | "no" | "off") => false,
                Some(a) => return Err(bad(format!("jump_to_keyframe: '{a}' is not a boolean (relative)"))),
            };
            one(name, json!({"keyframe": kf, "relative": relative}))
        }
        "cycle_point_sprites" | "cycle_verbose_level" | "toggle_volume_rendering" | "cycle_blending" => {
            argc(name, args, 0, 0).map_err(bad)?;
            one(name, json!({}))
        }
        "cycle_coloring" => {
            argc(name, args, 1, 1).map_err(bad)?;
            if igv_scene::ColoringTarget::parse(&args[0]).is_none() {
                return Err(bad(format!("cycle_coloring takes field, array or component, got '{}'", args[0])));
            }
            one("cycle_coloring", json!({"target": args[0]}))
        }
        "roll_camera" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one("roll", json!({"angle": angle(name, &args[0]).map_err(bad)?}))
        }
        "elevation_camera" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one("elevation", json!({"angle": angle(name, &args[0]).map_err(bad)?}))
        }
        "azimuth_camera" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one("azimuth", json!({"angle": angle(name, &args[0]).map_err(bad)?}))
        }
        "rotate_hdri" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one("rotate_hdri", json!({"angle": angle(name, &args[0]).map_err(bad)?}))
        }
        "set_camera" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one("camera_view", json!({"view": args[0]}))
        }
        "add_files" => {
            if args.is_empty() {
                return Err(bad("add_files takes at least one file".into()));
            }
            one("add_files", json!({"paths": args}))
        }
        "add_files_or_set_hdri" => {
            if args.is_empty() {
                return Err(bad("add_files_or_set_hdri takes at least one file".into()));
            }
            one("add_files_or_set_hdri", json!({"paths": args}))
        }
        "take_screenshot" | "screenshot" | "render" => {
            argc(name, args, 0, 1).map_err(bad)?;
            one("render", args.first().map_or_else(|| json!({}), |p| json!({"path": p})))
        }
        "take_minimal_screenshot" => {
            argc(name, args, 0, 1).map_err(bad)?;
            let mut p = json!({"minimal": true});
            if let Some(f) = args.first() {
                p["path"] = json!(f);
            }
            one("render", p)
        }
        "exit" | "stop_interactor" => Ok(Step::Exit),
        _ => Err(None),
    }
}
