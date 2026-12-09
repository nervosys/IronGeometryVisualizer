//! Interaction recording and playback (F3D `--interaction-test-record` and `--interaction-test-play`).
//!
//! Recorded logs are portable UTF-8 JSON Lines (`.jsonl` / `.log`), one semantic command per line:
//! `{"command":"orbit","params":{"yaw":15.0,"pitch":-5.0}}`
//! Playback also accepts blank lines, `#` comments, and plain F3D command-script lines (`set ...`, `roll_camera 45`).

use crate::{CommandError, Session};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

/// One parsed entry in an interaction log.
#[derive(Debug, Clone, PartialEq)]
pub enum InteractionEntry {
    /// A JSON-recorded igv command and its parameters.
    Command { name: String, params: Value },
    /// A plain F3D command-script line.
    Script(String),
}

/// Summary returned by [`Session::play_interaction_log`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayReport {
    pub executed: usize,
    pub exit: bool,
    pub output: Vec<String>,
}

/// Line-flushed writer for `--interaction-test-record`.
pub struct InteractionRecorder {
    writer: BufWriter<File>,
}

impl InteractionRecorder {
    pub fn create(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        writeln!(writer, "# igv interaction log v1").map_err(|e| format!("{}: {e}", path.display()))?;
        writer.flush().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self { writer })
    }

    /// Record one executed command (skips read-only queries so the log captures user interactions).
    pub fn record(&mut self, command: &str, params: &Value) -> Result<(), String> {
        if matches!(command, "describe" | "stats" | "get_options" | "get_camera" | "history" | "list_scene") {
            return Ok(());
        }
        let line = serde_json::to_string(&json!({"command": command, "params": params}))
            .map_err(|e| format!("serialize interaction: {e}"))?;
        writeln!(self.writer, "{line}").map_err(|e| format!("write interaction log: {e}"))?;
        self.writer.flush().map_err(|e| format!("flush interaction log: {e}"))
    }
}

/// Parse an interaction log file's contents into entries.
pub fn parse_interaction_log(text: &str) -> Result<Vec<(usize, InteractionEntry)>, String> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('{') {
            let v: Value = serde_json::from_str(trimmed).map_err(|e| format!("line {line_no}: invalid JSON: {e}"))?;
            let name = v
                .get("command")
                .or_else(|| v.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| format!("line {line_no}: missing 'command' string"))?
                .to_string();
            let params = v.get("params").cloned().unwrap_or_else(|| json!({}));
            out.push((line_no, InteractionEntry::Command { name, params }));
        } else {
            out.push((line_no, InteractionEntry::Script(trimmed.to_string())));
        }
    }
    Ok(out)
}

impl Session {
    /// Replay an interaction log recorded by `--interaction-test-record` (or containing F3D script commands).
    pub fn play_interaction_log(&mut self, path: &Path) -> Result<PlayReport, CommandError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| CommandError::new("io_error", format!("{}: {e}", path.display())))?;
        let entries = parse_interaction_log(&text)
            .map_err(|e| CommandError::new("invalid_params", format!("{}: {e}", path.display())))?;
        let mut report = PlayReport::default();
        for (line_no, entry) in entries {
            match entry {
                InteractionEntry::Command { name, params } => {
                    if name == "exit" || name == "stop_interactor" {
                        report.exit = true;
                        break;
                    }
                    self.execute(&name, params).map_err(|e| {
                        CommandError::new(e.code, format!("{}: line {line_no}: {}", path.display(), e.message))
                    })?;
                    report.executed += 1;
                }
                InteractionEntry::Script(line) => {
                    let r = self.run_script(&line).map_err(|e| {
                        CommandError::new(e.code, format!("{}: line {line_no}: {}", path.display(), e.message))
                    })?;
                    if let Some(arr) = r["output"].as_array() {
                        for item in arr.iter().filter_map(Value::as_str) {
                            report.output.push(item.to_string());
                        }
                    }
                    report.executed += 1;
                    if r["exit"] == true {
                        report.exit = true;
                        break;
                    }
                }
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_parse_roundtrip() {
        let dir = std::env::temp_dir().join(format!("igv_interact_log_{}", std::process::id()));
        let path = dir.join("session.log");
        let mut rec = InteractionRecorder::create(&path).unwrap();
        rec.record("orbit", &json!({"yaw": 15.0, "pitch": -5.0})).unwrap();
        rec.record("stats", &json!({})).unwrap(); // read-only query skipped
        rec.record("set_options", &json!({"options": {"grid": true}})).unwrap();
        drop(rec);

        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str("set render.axes.enable true\n");
        let entries = parse_interaction_log(&text).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(
            entries[0].1,
            InteractionEntry::Command { name: "orbit".into(), params: json!({"yaw": 15.0, "pitch": -5.0}) }
        );
        assert_eq!(
            entries[1].1,
            InteractionEntry::Command { name: "set_options".into(), params: json!({"options": {"grid": true}}) }
        );
        assert_eq!(entries[2].1, InteractionEntry::Script("set render.axes.enable true".into()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
