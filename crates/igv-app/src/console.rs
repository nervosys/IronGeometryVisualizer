//! Console line parsing and small pure helpers (no window needed).

use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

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
pub fn title_for(files: &[PathBuf]) -> String {
    match files {
        [] => "igv".to_string(),
        [one] => format!("igv - {}", file_name(one)),
        [first, rest @ ..] => format!("igv - {} (+{})", file_name(first), rest.len()),
    }
}

pub fn file_name(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string())
}

/// Next/previous index in a file list. `cur == None` means "all files merged" (the start-up state).
pub fn step_index(cur: Option<usize>, n: usize, forward: bool) -> Option<usize> {
    if n <= 1 {
        return None;
    }
    Some(match (cur, forward) {
        (None, true) => 0,
        (None, false) => n - 1,
        (Some(i), true) => (i + 1) % n,
        (Some(i), false) => (i + n - 1) % n,
    })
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(title_for(&[]), "igv");
        assert_eq!(title_for(&[PathBuf::from("a/b/dragon.stl")]), "igv - dragon.stl");
        assert_eq!(title_for(&[PathBuf::from("x.obj"), PathBuf::from("y.obj")]), "igv - x.obj (+1)");
    }

    #[test]
    fn file_stepping() {
        assert_eq!(step_index(None, 1, true), None);
        assert_eq!(step_index(None, 3, true), Some(0));
        assert_eq!(step_index(None, 3, false), Some(2));
        assert_eq!(step_index(Some(2), 3, true), Some(0));
        assert_eq!(step_index(Some(0), 3, false), Some(2));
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
}
