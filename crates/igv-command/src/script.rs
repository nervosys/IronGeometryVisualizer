//! F3D command scripts (`--command-script`): one command per line, shell-like tokens, `#` comments.
//!
//! Syntax follows F3D's `07-COMMANDS.md`: tokens split on whitespace; quotes (backtick, single, double) group a
//! token and a different quote character inside is literal; a backslash makes the next character literal; an
//! unterminated quote or a trailing backslash is an error; `#` outside quotes starts a comment (`\#` is a literal
//! `#`).

use crate::CommandError;
use serde_json::{Value, json};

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
        "toggle" | "reset" | "print" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one(name, json!({"option": args[0]}))
        }
        "print_config_info"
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
        "help" => one("describe", json!({})),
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
        "set_camera" => {
            argc(name, args, 1, 1).map_err(bad)?;
            one("camera_view", json!({"view": args[0]}))
        }
        "add_files" => {
            if args.is_empty() {
                return Err(bad("add_files takes at least one file".into()));
            }
            Ok(Step::Run(args.iter().map(|f| ("open".to_string(), json!({"path": f, "append": true}))).collect()))
        }
        "take_screenshot" | "screenshot" | "render" => {
            argc(name, args, 0, 1).map_err(bad)?;
            one("render", args.first().map_or_else(|| json!({}), |p| json!({"path": p})))
        }
        "exit" | "stop_interactor" => Ok(Step::Exit),
        _ => Err(None),
    }
}

/// Parse a whole script into `(line number, command, args)` triples. Blank and comment-only lines are skipped.
pub fn parse(text: &str) -> Result<Vec<(usize, String, Vec<String>)>, CommandError> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        let mut toks = tokenize(line).map_err(|m| CommandError::new("script_syntax", format!("line {n}: {m}")))?;
        if toks.is_empty() {
            continue;
        }
        let name = toks.remove(0);
        out.push((n, name, toks));
    }
    Ok(out)
}
