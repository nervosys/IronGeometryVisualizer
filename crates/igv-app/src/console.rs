//! Console line parsing and small pure helpers (no window needed).

use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// Format only the portion of a command result that fits in the console.
pub fn result_preview(value: &Value) -> String {
    let mut bytes = [0; 4000];
    let mut writer = std::io::Cursor::new(bytes.as_mut_slice());
    let truncated = serde_json::to_writer_pretty(&mut writer, value).is_err();
    let len = writer.position() as usize;
    let end = std::str::from_utf8(&bytes[..len]).err().map_or(len, |error| error.valid_up_to());
    let mut text = String::from_utf8_lossy(&bytes[..end]).into_owned();
    if truncated {
        text.push_str("\n...");
    }
    text
}

/// Parse `name`, `name {json}` or `name key=value ...` into a command name and a params object.
///
/// `key=value` pairs take JSON values when they parse (`yaw=30`, `append=true`) and strings otherwise
/// (`path=model.stl`).
pub fn parse_console(line: &str) -> Result<(String, Value), String> {
    let line = line.trim();
    if line.is_empty() {
        return Err("empty command".into());
    }
    let (name, rest) = match line.split_once(char::is_whitespace) {
        Some((n, r)) => (n, r.trim()),
        None => (line, ""),
    };
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Err(format!("invalid command name '{name}'"));
    }
    if rest.is_empty() {
        return Ok((name.to_string(), json!({})));
    }
    if rest.starts_with('{') {
        let v: Value = serde_json::from_str(rest).map_err(|e| format!("params are not valid JSON: {e}"))?;
        return Ok((name.to_string(), v));
    }
    let mut map = serde_json::Map::new();
    for tok in rest.split_whitespace() {
        let (k, v) = tok.split_once('=').ok_or_else(|| format!("expected key=value or a JSON object, got '{tok}'"))?;
        let val = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()));
        map.insert(k.to_string(), val);
    }
    Ok((name.to_string(), Value::Object(map)))
}

/// Civil date from days since 1970-01-01 (proleptic Gregorian).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `igv-YYYYMMDD-HHMMSS.png` (UTC) for a Unix time in seconds.
pub fn screenshot_name(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!("igv-{y:04}{m:02}{d:02}-{:02}{:02}{:02}.png", rem / 3600, (rem % 3600) / 60, rem % 60)
}

pub fn screenshot_name_now() -> String {
    screenshot_name(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))
}

/// Window title for the loaded files.
pub fn title_for(files: &[PathBuf], time: Option<f64>) -> String {
    let title = match files {
        [] => "igv".to_string(),
        [one] => format!("igv - {}", file_name(one)),
        [first, rest @ ..] => format!("igv - {} (+{})", file_name(first), rest.len()),
    };
    match time {
        Some(time) => format!("{title} | t = {time}"),
        None => title,
    }
}

pub fn file_name(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string())
}

/// Ray-tracing progressive refinement: the sample count to render next, or `None` when converged.
///
/// While the view changes (`dirty`) render `interactive` spp; when it is still, double until `max`.
pub fn rt_next_spp(done: u32, dirty: bool, interactive: u32, max: u32) -> Option<u32> {
    let max = max.max(1);
    if dirty || done == 0 {
        return Some(interactive.clamp(1, max));
    }
    (done < max).then(|| (done * 2).min(max))
}

// ---- interactive console: history, classification, completion ----

/// Longest history kept.
const HISTORY_LIMIT: usize = 500;

/// Command history with Up and Down browsing. The line being typed is kept as a draft while browsing.
#[derive(Debug, Default, Clone)]
pub struct History {
    entries: Vec<String>,
    pos: Option<usize>,
    draft: String,
}

impl History {
    /// Record a submitted line (empty lines and a repeat of the previous line are skipped) and stop browsing.
    pub fn push(&mut self, line: &str) {
        self.pos = None;
        self.draft.clear();
        let line = line.trim();
        if line.is_empty() || self.entries.last().is_some_and(|l| l == line) {
            return;
        }
        self.entries.push(line.to_string());
        if self.entries.len() > HISTORY_LIMIT {
            self.entries.remove(0);
        }
    }

    /// Up arrow: the previous entry (the oldest stays put). `current` is saved as the draft when browsing starts.
    pub fn prev(&mut self, current: &str) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let pos = match self.pos {
            None => {
                self.draft = current.to_string();
                self.entries.len() - 1
            }
            Some(i) => i.saturating_sub(1),
        };
        self.pos = Some(pos);
        Some(self.entries[pos].clone())
    }

    /// Down arrow: the next entry, then the draft; `None` when not browsing.
    pub fn next(&mut self) -> Option<String> {
        let i = self.pos?;
        if i + 1 < self.entries.len() {
            self.pos = Some(i + 1);
            Some(self.entries[i + 1].clone())
        } else {
            self.pos = None;
            Some(std::mem::take(&mut self.draft))
        }
    }

    /// Stop browsing (the user edited the line).
    pub fn reset_browse(&mut self) {
        self.pos = None;
    }
}

/// What a console line asks for.
#[derive(Debug, Clone, PartialEq)]
pub enum ConsoleCmd {
    Empty,
    /// F3D `clear`: empty the console scrollback (not the scene).
    Clear,
    /// F3D `exit` / `stop_interactor`: close the window.
    Exit,
    /// List the commands.
    Help,
    /// An igv command with JSON params (`name {json}` or `name key=value`).
    Run {
        name: String,
        params: Value,
    },
    /// An F3D-syntax line (`set render.grid.enable true`, `roll_camera 30`, ...) for `Session::run_script`.
    Script(String),
}

/// Decide what a console line means. Aliases are expanded first. `igv_commands` are the names of igv's own typed
/// commands: a line `name key=value ...`, `name {json}` or a bare `name` runs that command directly; anything else
/// is F3D command syntax and goes to the script layer.
pub fn classify(
    line: &str,
    aliases: &std::collections::BTreeMap<String, String>,
    igv_commands: &[&str],
) -> Result<ConsoleCmd, String> {
    let line = line.trim();
    if line.is_empty() {
        return Ok(ConsoleCmd::Empty);
    }
    let line = igv_command::expand_alias_line(aliases, line)?;
    let (name, rest) = match line.split_once(char::is_whitespace) {
        Some((n, r)) => (n, r.trim()),
        None => (line.as_str(), ""),
    };
    match (name, rest) {
        ("clear", "") => return Ok(ConsoleCmd::Clear),
        ("exit" | "stop_interactor", "") => return Ok(ConsoleCmd::Exit),
        ("help", "") => return Ok(ConsoleCmd::Help),
        ("clear" | "exit" | "stop_interactor", _) => return Err(format!("{name} takes no arguments")),
        _ => {}
    }
    let one_word = !rest.is_empty() && !rest.contains(char::is_whitespace);
    // `alias name` shows one alias; the igv command takes it as a parameter.
    if name == "alias" && one_word {
        return Ok(ConsoleCmd::Run { name: "alias".into(), params: json!({"name": rest}) });
    }
    let direct = if rest.is_empty() {
        igv_commands.contains(&name)
    } else {
        rest.starts_with('{') || rest.split_whitespace().all(|t| t.contains('='))
    };
    if direct {
        let (name, params) = parse_console(&line)?;
        return Ok(ConsoleCmd::Run { name, params });
    }
    Ok(ConsoleCmd::Script(line))
}

/// Console words that are not igv commands but are understood by `classify`.
pub const CONSOLE_WORDS: &[&str] = &["clear", "exit", "help"];

/// Names, option names and parameter names for Tab completion.
#[derive(Debug, Default, Clone)]
pub struct Completer {
    /// Command words: igv commands, F3D script commands, console words and aliases.
    pub commands: Vec<String>,
    /// Option names for `set`, `toggle`, `reset` and `print`.
    pub options: Vec<String>,
    /// Parameter names per igv command.
    pub params: std::collections::BTreeMap<String, Vec<String>>,
}

/// The result of one Tab press.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// The line after completing (unchanged when nothing matches).
    pub line: String,
    /// All matches when there are several (to list for the user); empty when the completion was unique or absent.
    pub candidates: Vec<String>,
}

fn common_prefix(words: &[&str]) -> String {
    let Some((first, rest)) = words.split_first() else {
        return String::new();
    };
    let mut n = first.len();
    for w in rest {
        n = first.bytes().zip(w.bytes()).take(n).take_while(|(a, b)| a == b).count();
    }
    // Back up to a char boundary (names are ASCII in practice).
    while !first.is_char_boundary(n) {
        n -= 1;
    }
    first[..n].to_string()
}

impl Completer {
    pub fn new(
        igv_commands: &[(String, Vec<String>)],
        script_commands: &[&str],
        aliases: &std::collections::BTreeMap<String, String>,
        option_names: Vec<String>,
    ) -> Self {
        let mut commands: Vec<String> = igv_commands.iter().map(|(n, _)| n.clone()).collect();
        commands.extend(script_commands.iter().map(|s| (*s).to_string()));
        commands.extend(CONSOLE_WORDS.iter().map(|s| (*s).to_string()));
        commands.extend(aliases.keys().cloned());
        commands.sort();
        commands.dedup();
        Self { commands, options: option_names, params: igv_commands.iter().cloned().collect() }
    }

    /// Complete the last word of `line`: a command name for the first word, an option name for the first argument
    /// of `set`, `toggle`, `reset` and `print`, otherwise a parameter name (`yaw=`) of the command. A unique match
    /// gets a trailing space (names) or nothing (`key=`); several matches extend to their common prefix.
    pub fn complete(&self, line: &str) -> Completion {
        let unchanged = || Completion { line: line.to_string(), candidates: Vec::new() };
        let start = line.rfind(char::is_whitespace).map_or(0, |i| i + 1);
        let (head, word) = line.split_at(start);
        let first_word = head.split_whitespace().next();
        let (pool, suffix): (Vec<String>, &str) = match first_word {
            None => (self.commands.clone(), " "),
            Some(_) if head.trim_start().starts_with('{') || word.starts_with('{') => {
                return unchanged();
            }
            Some(cmd)
                if matches!(cmd, "set" | "toggle" | "reset" | "print") && head.split_whitespace().count() == 1 =>
            {
                (self.options.clone(), " ")
            }
            Some(cmd) => {
                if word.contains('=') {
                    return unchanged();
                }
                let given: Vec<&str> =
                    head.split_whitespace().skip(1).filter_map(|t| t.split_once('=').map(|(k, _)| k)).collect();
                let names = self.params.get(cmd).map(|p| p.iter().filter(|n| !given.contains(&n.as_str())));
                (names.into_iter().flatten().map(|n| format!("{n}=")).collect(), "")
            }
        };
        let mut matches: Vec<&str> = pool.iter().map(String::as_str).filter(|c| c.starts_with(word)).collect();
        matches.sort_unstable();
        matches.dedup();
        match matches.as_slice() {
            [] => unchanged(),
            [one] => Completion {
                line: format!("{head}{one}{}", if one.ends_with('=') { "" } else { suffix }),
                candidates: Vec::new(),
            },
            many => Completion {
                line: format!("{head}{}", common_prefix(many)),
                candidates: many.iter().map(|s| (*s).to_string()).collect(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_preview_limits_output_at_a_character_boundary() {
        let prefix = "a".repeat(3998);
        assert_eq!(result_preview(&json!(prefix)), format!("\"{prefix}\""));
        assert_eq!(result_preview(&json!(format!("{prefix}é"))), format!("\"{prefix}\n..."));
    }

    #[test]
    fn parses_console_lines() {
        assert_eq!(parse_console("fit").unwrap(), ("fit".into(), json!({})));
        assert_eq!(parse_console("orbit {\"yaw\": 30}").unwrap(), ("orbit".into(), json!({"yaw": 30})));
        assert_eq!(
            parse_console("orbit yaw=30 pitch=-5.5").unwrap(),
            ("orbit".into(), json!({"yaw": 30, "pitch": -5.5}))
        );
        assert_eq!(
            parse_console("open path=a.stl append=true").unwrap(),
            ("open".into(), json!({"path": "a.stl", "append": true}))
        );
        assert!(parse_console("").is_err());
        assert!(parse_console("orbit {bad").is_err());
        assert!(parse_console("orbit yaw").is_err());
        assert!(parse_console("a-b").is_err());
    }

    #[test]
    fn screenshot_names() {
        assert_eq!(screenshot_name(0), "igv-19700101-000000.png");
        assert_eq!(screenshot_name(1_700_000_000), "igv-20231114-221320.png");
        assert_eq!(screenshot_name(951_782_400 + 3661), "igv-20000229-010101.png");
    }

    #[test]
    fn titles() {
        assert_eq!(title_for(&[], None), "igv");
        assert_eq!(title_for(&[PathBuf::from("a/b/dragon.stl")], None), "igv - dragon.stl");
        assert_eq!(title_for(&[PathBuf::from("x.obj"), PathBuf::from("y.obj")], None), "igv - x.obj (+1)");
        assert_eq!(title_for(&[PathBuf::from("x.vtm")], Some(0.5)), "igv - x.vtm | t = 0.5");
    }

    #[test]
    fn rt_refinement() {
        assert_eq!(rt_next_spp(0, false, 2, 64), Some(2));
        assert_eq!(rt_next_spp(8, true, 2, 64), Some(2));
        assert_eq!(rt_next_spp(2, false, 2, 64), Some(4));
        assert_eq!(rt_next_spp(48, false, 2, 64), Some(64));
        assert_eq!(rt_next_spp(64, false, 2, 64), None);
        assert_eq!(rt_next_spp(0, false, 4, 1), Some(1));
    }

    fn aliases(pairs: &[(&str, &str)]) -> std::collections::BTreeMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    const IGV: &[&str] = &["fit", "orbit", "open", "alias", "set_options", "set", "toggle"];

    #[test]
    fn history_browsing_keeps_the_draft() {
        let mut h = History::default();
        assert_eq!(h.prev("x"), None);
        assert_eq!(h.next(), None);
        h.push("fit");
        h.push("  orbit yaw=3  ");
        h.push("orbit yaw=3");
        h.push("");
        assert_eq!(h.entries, ["fit", "orbit yaw=3"], "trimmed, no empty line, no repeat of the last");
        assert_eq!(h.prev("dra").as_deref(), Some("orbit yaw=3"));
        assert_eq!(h.prev("ignored").as_deref(), Some("fit"));
        assert_eq!(h.prev("ignored").as_deref(), Some("fit"), "the oldest stays put");
        assert_eq!(h.next().as_deref(), Some("orbit yaw=3"));
        assert_eq!(h.next().as_deref(), Some("dra"), "back to the draft");
        assert_eq!(h.next(), None, "not browsing any more");
        h.prev("");
        h.push("fit");
        assert_eq!(h.next(), None, "a submit stops browsing");
        assert_eq!(h.entries.len(), 3, "a repeat of an older line is kept");
    }

    #[test]
    fn history_is_capped() {
        let mut h = History::default();
        for i in 0..HISTORY_LIMIT + 10 {
            h.push(&format!("c{i}"));
        }
        assert_eq!(h.entries.len(), HISTORY_LIMIT);
        assert_eq!(h.entries[0], "c10");
    }

    #[test]
    fn classify_meta_commands() {
        let none = aliases(&[]);
        assert_eq!(classify("  ", &none, IGV).unwrap(), ConsoleCmd::Empty);
        assert_eq!(classify("clear", &none, IGV).unwrap(), ConsoleCmd::Clear);
        assert_eq!(classify("exit", &none, IGV).unwrap(), ConsoleCmd::Exit);
        assert_eq!(classify("stop_interactor", &none, IGV).unwrap(), ConsoleCmd::Exit);
        assert_eq!(classify("help", &none, IGV).unwrap(), ConsoleCmd::Help);
        assert!(classify("clear all", &none, IGV).is_err());
        assert!(classify("exit now", &none, IGV).is_err());
    }

    #[test]
    fn classify_routes_igv_and_f3d_syntax() {
        let none = aliases(&[]);
        assert_eq!(classify("fit", &none, IGV).unwrap(), ConsoleCmd::Run { name: "fit".into(), params: json!({}) });
        assert_eq!(
            classify("orbit yaw=30", &none, IGV).unwrap(),
            ConsoleCmd::Run { name: "orbit".into(), params: json!({"yaw": 30}) }
        );
        assert_eq!(
            classify("orbit {\"yaw\": 30}", &none, IGV).unwrap(),
            ConsoleCmd::Run { name: "orbit".into(), params: json!({"yaw": 30}) }
        );
        assert_eq!(
            classify("set render.grid.enable true", &none, IGV).unwrap(),
            ConsoleCmd::Script("set render.grid.enable true".into())
        );
        assert_eq!(classify("roll_camera 30", &none, IGV).unwrap(), ConsoleCmd::Script("roll_camera 30".into()));
        // A bare F3D command that is not an igv command goes to the script layer too.
        assert_eq!(classify("print_scene_info", &none, IGV).unwrap(), ConsoleCmd::Script("print_scene_info".into()));
        assert!(classify("orbit {bad", &none, IGV).is_err());
    }

    #[test]
    fn classify_alias_forms() {
        let a = aliases(&[("g", "toggle render.grid.enable"), ("o", "orbit yaw=10"), ("c", "clear")]);
        assert_eq!(classify("g", &a, IGV).unwrap(), ConsoleCmd::Script("toggle render.grid.enable".into()));
        assert_eq!(
            classify("o pitch=5", &a, IGV).unwrap(),
            ConsoleCmd::Run { name: "orbit".into(), params: json!({"yaw": 10, "pitch": 5}) }
        );
        assert_eq!(classify("c", &a, IGV).unwrap(), ConsoleCmd::Clear, "an alias can name a console word");
        // `alias` itself: list, show one, define.
        assert_eq!(classify("alias", &a, IGV).unwrap(), ConsoleCmd::Run { name: "alias".into(), params: json!({}) });
        assert_eq!(
            classify("alias g", &a, IGV).unwrap(),
            ConsoleCmd::Run { name: "alias".into(), params: json!({"name": "g"}) }
        );
        assert_eq!(
            classify("alias x \"toggle edges\"", &a, IGV).unwrap(),
            ConsoleCmd::Script("alias x \"toggle edges\"".into())
        );
        let looped = aliases(&[("a", "a")]);
        assert!(classify("a", &looped, IGV).is_err());
    }

    fn completer() -> Completer {
        let cmds = vec![
            ("orbit".to_string(), vec!["yaw".to_string(), "pitch".to_string(), "trackball".to_string()]),
            ("open".to_string(), vec!["path".to_string(), "append".to_string()]),
            ("fit".to_string(), vec![]),
            ("set".to_string(), vec!["option".to_string(), "value".to_string()]),
        ];
        Completer::new(
            &cmds,
            &["roll_camera", "exit", "toggle"],
            &aliases(&[("grid", "toggle ui.grid")]),
            vec!["edges".to_string(), "render.grid.enable".to_string(), "render.hdri.ambient".to_string()],
        )
    }

    #[test]
    fn completes_command_names() {
        let c = completer();
        let one = |l: &str| c.complete(l);
        assert_eq!(one("fi"), Completion { line: "fit ".into(), candidates: vec![] });
        assert_eq!(one("gr").line, "grid ", "aliases complete");
        assert_eq!(one("cl").line, "clear ", "console words complete");
        let o = one("o");
        assert_eq!(o.line, "o", "orbit and open share only 'o'");
        assert_eq!(o.candidates, ["open", "orbit"]);
        assert_eq!(one("orb").line, "orbit ");
        assert_eq!(one("zzz"), Completion { line: "zzz".into(), candidates: vec![] });
        let all = one("");
        assert!(all.candidates.len() > 5 && all.line.is_empty());
        assert_eq!(one("  fi").line, "  fit ", "leading blanks are kept");
    }

    #[test]
    fn completes_arguments() {
        let c = completer();
        assert_eq!(c.complete("orbit y").line, "orbit yaw=");
        assert_eq!(c.complete("orbit yaw=3 p").line, "orbit yaw=3 pitch=");
        assert_eq!(c.complete("orbit yaw=3 y").line, "orbit yaw=3 y", "a parameter already given is not offered");
        assert_eq!(c.complete("orbit yaw=").line, "orbit yaw=", "values are not completed");
        assert_eq!(c.complete("orbit {\"y").line, "orbit {\"y", "JSON params are left alone");
        let t = c.complete("orbit ");
        assert_eq!(t.candidates, ["pitch=", "trackball=", "yaw="]);
        // Option names for set / toggle / reset / print, first argument only.
        assert_eq!(c.complete("toggle ed").line, "toggle edges ");
        let r = c.complete("set render.");
        assert_eq!(r.line, "set render.", "grid and hdri differ right after the dot");
        assert_eq!(r.candidates, ["render.grid.enable", "render.hdri.ambient"]);
        assert_eq!(c.complete("set render.g").line, "set render.grid.enable ");
        assert_eq!(c.complete("set edges tr").line, "set edges tr", "no completion for the value");
        assert_eq!(c.complete("fit x").line, "fit x");
    }

    #[test]
    fn common_prefixes() {
        assert_eq!(common_prefix(&[]), "");
        assert_eq!(common_prefix(&["abc", "abd", "abx"]), "ab");
        assert_eq!(common_prefix(&["abc"]), "abc");
        assert_eq!(common_prefix(&["ab", "abc"]), "ab");
        assert_eq!(common_prefix(&["x", "y"]), "");
    }
}
