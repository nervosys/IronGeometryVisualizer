//! Filename templating for `--output` and `--screenshot-filename` (F3D `03-OPTIONS.md`, "Filename templating"),
//! and the default screenshot directory (F3D `04-INTERACTIONS.md`, "Taking Screenshots").
//!
//! Variables: `{app}`, `{version}`, `{version_full}`, `{model}`, `{model.ext}`, `{model_ext}`, `{date}`,
//! `{date:format}` (strftime), `{n}`, `{n:W}` (auto-incremented so no file is overwritten), `{frame}`, `{frame:W}`.
//! `{{` and `}}` are literal braces. An unknown variable (or `{frame}` without a frame) is left as written.

use std::path::{Path, PathBuf};

/// Upper bound on `{n}` attempts, as F3D.
pub const MAX_NUMBERING_ATTEMPTS: u64 = 1_000_000;
/// F3D's default `--screenshot-filename`.
pub const DEFAULT_SCREENSHOT_TEMPLATE: &str = "{app}/{model}_{n}.png";

/// Broken-down calendar time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DateTime {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
    /// 0 = Sunday.
    pub weekday: u32,
    /// 1-based day of the year.
    pub yday: u32,
}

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

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

impl DateTime {
    /// From seconds since the Unix epoch (already shifted to the wanted time zone).
    pub fn from_unix(secs: i64) -> Self {
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        const CUM: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let mut yday = CUM[(month - 1) as usize] + day;
        if month > 2 && is_leap(year) {
            yday += 1;
        }
        Self {
            year,
            month,
            day,
            hour: (rem / 3600) as u32,
            minute: ((rem % 3600) / 60) as u32,
            second: (rem % 60) as u32,
            weekday: (days + 4).rem_euclid(7) as u32,
            yday,
        }
    }

    /// The current local time (Windows: `GetLocalTime`; elsewhere UTC).
    pub fn now() -> Self {
        #[cfg(windows)]
        {
            #[repr(C)]
            #[derive(Default)]
            struct SystemTime {
                year: u16,
                month: u16,
                dow: u16,
                day: u16,
                hour: u16,
                minute: u16,
                second: u16,
                ms: u16,
            }
            unsafe extern "system" {
                fn GetLocalTime(t: *mut SystemTime);
            }
            let mut t = SystemTime::default();
            // SAFETY: `t` is a valid, correctly laid out SYSTEMTIME.
            unsafe { GetLocalTime(&mut t) };
            let mut d = Self::from_unix(0);
            d.year = i64::from(t.year);
            d.month = u32::from(t.month);
            d.day = u32::from(t.day);
            d.hour = u32::from(t.hour);
            d.minute = u32::from(t.minute);
            d.second = u32::from(t.second);
            d.weekday = u32::from(t.dow);
            // Recompute the day of the year from the calendar date.
            d.yday = Self::from_unix(
                days_from_civil(d.year, d.month, d.day) * 86_400, // midnight of that date
            )
            .yday;
            d
        }
        #[cfg(not(windows))]
        {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            Self::from_unix(secs)
        }
    }

    /// `strftime`-style formatting. Supported: `%Y %y %C %m %d %e %H %I %M %S %p %j %a %A %b %B %h %F %T %D %R %u %w
    /// %n %t %%`. Unknown conversions are copied through unchanged.
    pub fn format(&self, fmt: &str) -> String {
        const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
        const MONTHS: [&str; 12] = [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ];
        let mut out = String::new();
        let mut it = fmt.chars();
        while let Some(c) = it.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            let Some(f) = it.next() else {
                out.push('%');
                break;
            };
            let h12 = if self.hour.is_multiple_of(12) { 12 } else { self.hour % 12 };
            match f {
                'Y' => out += &format!("{:04}", self.year),
                'y' => out += &format!("{:02}", self.year.rem_euclid(100)),
                'C' => out += &format!("{:02}", self.year.div_euclid(100)),
                'm' => out += &format!("{:02}", self.month),
                'd' => out += &format!("{:02}", self.day),
                'e' => out += &format!("{:2}", self.day),
                'H' => out += &format!("{:02}", self.hour),
                'I' => out += &format!("{h12:02}"),
                'M' => out += &format!("{:02}", self.minute),
                'S' => out += &format!("{:02}", self.second),
                'p' => out += if self.hour < 12 { "AM" } else { "PM" },
                'j' => out += &format!("{:03}", self.yday),
                'a' => out += &DAYS[self.weekday as usize][..3],
                'A' => out += DAYS[self.weekday as usize],
                'b' | 'h' => out += &MONTHS[(self.month - 1) as usize][..3],
                'B' => out += MONTHS[(self.month - 1) as usize],
                'F' => out += &format!("{:04}-{:02}-{:02}", self.year, self.month, self.day),
                'T' => out += &format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second),
                'D' => out += &format!("{:02}/{:02}/{:02}", self.month, self.day, self.year.rem_euclid(100)),
                'R' => out += &format!("{:02}:{:02}", self.hour, self.minute),
                'u' => out += &format!("{}", if self.weekday == 0 { 7 } else { self.weekday }),
                'w' => out += &format!("{}", self.weekday),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                '%' => out.push('%'),
                other => {
                    out.push('%');
                    out.push(other);
                }
            }
        }
        out
    }
}

#[cfg(windows)]
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = i64::from(if m > 2 { m - 3 } else { m + 9 });
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Values the template variables expand to.
#[derive(Debug, Clone)]
pub struct TemplateCtx {
    pub app: String,
    pub version: String,
    pub version_full: String,
    /// Loaded model files: none gives `no_file`, several give `multi_file`.
    pub models: Vec<PathBuf>,
    pub date: DateTime,
    pub frame: Option<u64>,
}

impl TemplateCtx {
    /// Context for igv with the current local time.
    pub fn new(models: &[PathBuf]) -> Self {
        Self {
            app: "igv".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            version_full: env!("CARGO_PKG_VERSION").into(),
            models: models.to_vec(),
            date: DateTime::now(),
            frame: None,
        }
    }

    fn model_part(&self, f: impl Fn(&Path) -> String) -> String {
        match self.models.as_slice() {
            [] => "no_file".into(),
            [one] => f(one),
            _ => "multi_file".into(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Token {
    Lit(String),
    /// Variable name (before `:`) and optional argument (after the first `:`), plus the original text.
    Var(String, Option<String>, String),
}

fn tokenize(t: &str) -> Vec<Token> {
    let chars: Vec<char> = t.chars().collect();
    let mut out = Vec::new();
    let mut lit = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '{' && chars.get(i + 1) == Some(&'{') {
            lit.push('{');
            i += 2;
        } else if c == '}' && chars.get(i + 1) == Some(&'}') {
            lit.push('}');
            i += 2;
        } else if c == '{' {
            if let Some(end) = chars[i + 1..].iter().position(|&x| x == '}') {
                let body: String = chars[i + 1..i + 1 + end].iter().collect();
                if !lit.is_empty() {
                    out.push(Token::Lit(std::mem::take(&mut lit)));
                }
                let (name, arg) = match body.split_once(':') {
                    Some((n, a)) => (n.to_string(), Some(a.to_string())),
                    None => (body.clone(), None),
                };
                out.push(Token::Var(name, arg, format!("{{{body}}}")));
                i += end + 2;
            } else {
                lit.push(c);
                i += 1;
            }
        } else {
            lit.push(c);
            i += 1;
        }
    }
    if !lit.is_empty() {
        out.push(Token::Lit(lit));
    }
    out
}

fn padded(value: u64, width: Option<&str>) -> String {
    match width.and_then(|w| w.trim().parse::<usize>().ok()) {
        Some(w) => format!("{value:0w$}"),
        None => value.to_string(),
    }
}

/// True when `template` contains a `{frame}` or `{frame:W}` placeholder (triggers multi-frame animation export).
pub fn has_frame_placeholder(template: &str) -> bool {
    tokenize(template).iter().any(|t| matches!(t, Token::Var(name, _, _) if name == "frame"))
}

/// Expand every variable except `{n}`; `n_value` fills `{n}` (left as written when `None`).
fn expand_tokens(tokens: &[Token], ctx: &TemplateCtx, n_value: Option<u64>) -> String {
    let mut out = String::new();
    for t in tokens {
        match t {
            Token::Lit(s) => out += s,
            Token::Var(name, arg, orig) => {
                let v = match (name.as_str(), arg) {
                    ("app", None) => Some(ctx.app.clone()),
                    ("version", None) => Some(ctx.version.clone()),
                    ("version_full", None) => Some(ctx.version_full.clone()),
                    ("model", None) => Some(
                        ctx.model_part(|p| p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()),
                    ),
                    ("model.ext", None) => Some(
                        ctx.model_part(|p| p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()),
                    ),
                    ("model_ext", None) => Some(
                        ctx.model_part(|p| p.extension().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()),
                    ),
                    ("date", None) => Some(ctx.date.format("%Y%m%d")),
                    ("date", Some(f)) => Some(ctx.date.format(f)),
                    ("frame", a) => ctx.frame.map(|f| padded(f, a.as_deref())),
                    ("n", a) => n_value.map(|n| padded(n, a.as_deref())),
                    _ => None,
                };
                out += &v.unwrap_or_else(|| orig.clone());
            }
        }
    }
    out
}

/// Does the template contain a `{n}` / `{n:W}` variable?
pub fn has_numbering(template: &str) -> bool {
    tokenize(template).iter().any(|t| matches!(t, Token::Var(n, _, _) if n == "n"))
}

/// Expand `template`. With `{n}`, the smallest number from 1 for which `exists(candidate)` is false is used.
pub fn expand(template: &str, ctx: &TemplateCtx, exists: &dyn Fn(&str) -> bool) -> Result<String, String> {
    let tokens = tokenize(template);
    if !tokens.iter().any(|t| matches!(t, Token::Var(n, _, _) if n == "n")) {
        return Ok(expand_tokens(&tokens, ctx, None));
    }
    for n in 1..=MAX_NUMBERING_ATTEMPTS {
        let candidate = expand_tokens(&tokens, ctx, Some(n));
        if !exists(&candidate) {
            return Ok(candidate);
        }
    }
    Err(format!("could not find an available unique filename after {MAX_NUMBERING_ATTEMPTS} attempts"))
}

/// [`expand`] checking the real file system.
pub fn expand_fs(template: &str, ctx: &TemplateCtx) -> Result<String, String> {
    expand(template, ctx, &|p| Path::new(p).exists())
}

/// Base directory for relative screenshot templates: `%USERPROFILE%\Pictures` on Windows, `$XDG_PICTURES_DIR` or
/// `$HOME` on Linux, `$HOME` on macOS. `None` when no home directory is known.
pub fn screenshot_base_dir() -> Option<PathBuf> {
    fn var(k: &str) -> Option<PathBuf> {
        std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from)
    }
    if cfg!(windows) {
        var("USERPROFILE").map(|h| h.join("Pictures"))
    } else if cfg!(target_os = "macos") {
        var("HOME")
    } else {
        var("XDG_PICTURES_DIR").or_else(|| var("HOME"))
    }
}

/// Resolve a screenshot filename template to a path and make sure its directory exists. Absolute templates are used
/// as they are; relative ones go under [`screenshot_base_dir`] (the current directory when that is unknown).
pub fn screenshot_path(template: &str, ctx: &TemplateCtx) -> Result<PathBuf, String> {
    screenshot_path_in(template, ctx, screenshot_base_dir())
}

pub fn screenshot_path_in(template: &str, ctx: &TemplateCtx, base: Option<PathBuf>) -> Result<PathBuf, String> {
    let rel_or_abs = PathBuf::from(&expand_unresolved_base(template, ctx, base.as_deref())?);
    if let Some(dir) = rel_or_abs.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    Ok(rel_or_abs)
}

/// Expansion whose uniqueness check looks at the final location (base directory joined for relative templates).
fn expand_unresolved_base(template: &str, ctx: &TemplateCtx, base: Option<&Path>) -> Result<String, String> {
    let joined = |p: &str| -> PathBuf {
        let p = Path::new(p);
        match base {
            Some(b) if !p.is_absolute() => b.join(p),
            _ => p.to_path_buf(),
        }
    };
    let name = expand(template, ctx, &|c| joined(c).exists())?;
    Ok(joined(&name).to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(models: &[&str]) -> TemplateCtx {
        TemplateCtx {
            app: "igv".into(),
            version: "1.2.3".into(),
            version_full: "1.2.3-abc".into(),
            models: models.iter().map(PathBuf::from).collect(),
            // Wednesday 2024-03-06 07:08:09.
            date: DateTime::from_unix(1_709_708_889),
            frame: None,
        }
    }

    fn none(_: &str) -> bool {
        false
    }

    #[test]
    fn date_breakdown() {
        let d = DateTime::from_unix(1_709_708_889);
        assert_eq!((d.year, d.month, d.day, d.hour, d.minute, d.second), (2024, 3, 6, 7, 8, 9));
        assert_eq!(d.weekday, 3);
        assert_eq!(d.yday, 31 + 29 + 6);
        assert_eq!(DateTime::from_unix(0).weekday, 4);
        assert_eq!(DateTime::from_unix(951_782_400).yday, 31 + 28 + 1);
    }

    #[test]
    fn strftime_formats() {
        let d = DateTime::from_unix(1_709_708_889);
        assert_eq!(d.format("%Y-%m-%d_%H-%M-%S"), "2024-03-06_07-08-09");
        assert_eq!(d.format("%F %T"), "2024-03-06 07:08:09");
        assert_eq!(d.format("%a %A %b %B %j %y %I%p"), "Wed Wednesday Mar March 066 24 07AM");
        assert_eq!(d.format("100%% %q"), "100% %q");
    }

    #[test]
    fn model_variables() {
        let c = ctx(&["/home/user/foo.glb"]);
        let e = |t: &str| expand(t, &c, &none).unwrap();
        assert_eq!(e("{model}"), "foo");
        assert_eq!(e("{model.ext}"), "foo.glb");
        assert_eq!(e("{model_ext}"), "glb");
        assert_eq!(e("{app}-{version}-{version_full}"), "igv-1.2.3-1.2.3-abc");
        assert_eq!(expand("{model}", &ctx(&[]), &none).unwrap(), "no_file");
        assert_eq!(expand("{model}", &ctx(&["a.stl", "b.stl"]), &none).unwrap(), "multi_file");
    }

    #[test]
    fn date_variable() {
        let c = ctx(&[]);
        assert_eq!(expand("{date}.png", &c, &none).unwrap(), "20240306.png");
        assert_eq!(expand("{date:%H%M}.png", &c, &none).unwrap(), "0708.png");
    }

    #[test]
    fn brace_escaping_and_unknowns() {
        let c = ctx(&["x.stl"]);
        assert_eq!(expand("{{model}}.png", &c, &none).unwrap(), "{model}.png");
        assert_eq!(expand("{nope}_{model}", &c, &none).unwrap(), "{nope}_x");
        assert_eq!(expand("a{b", &c, &none).unwrap(), "a{b");
        assert_eq!(expand("{frame}", &c, &none).unwrap(), "{frame}");
    }

    #[test]
    fn frames_are_padded() {
        let mut c = ctx(&["x.stl"]);
        c.frame = Some(7);
        assert_eq!(expand("f{frame}", &c, &none).unwrap(), "f7");
        assert_eq!(expand("f{frame:4}", &c, &none).unwrap(), "f0007");
        assert_eq!(expand("f{frame:bad}", &c, &none).unwrap(), "f7");
    }

    #[test]
    fn numbering_skips_existing() {
        let c = ctx(&["hello.glb"]);
        let taken = ["out_1.png", "out_2.png"];
        let exists = |p: &str| taken.contains(&p);
        assert_eq!(expand("out_{n}.png", &c, &exists).unwrap(), "out_3.png");
        assert_eq!(expand("out_{n:3}.png", &c, &none).unwrap(), "out_001.png");
        assert!(has_numbering("a_{n:2}"));
        assert!(!has_numbering("a_{{n}}"));
        assert!(!has_numbering("a_{model}"));
    }

    #[test]
    fn numbering_gives_up() {
        let c = ctx(&[]);
        assert!(expand("{n}", &c, &|_| true).is_err());
    }

    #[test]
    fn screenshot_defaults_land_under_the_base_directory() {
        let dir = std::env::temp_dir().join(format!("igv-shot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let c = ctx(&["/m/hello.glb"]);
        let p = screenshot_path_in(DEFAULT_SCREENSHOT_TEMPLATE, &c, Some(dir.clone())).unwrap();
        assert_eq!(p, dir.join("igv").join("hello_1.png"));
        assert!(dir.join("igv").is_dir());
        std::fs::write(&p, b"x").unwrap();
        let p2 = screenshot_path_in(DEFAULT_SCREENSHOT_TEMPLATE, &c, Some(dir.clone())).unwrap();
        assert_eq!(p2, dir.join("igv").join("hello_2.png"));
        // Absolute templates ignore the base directory.
        let abs = dir.join("abs").join("{model}.png");
        let p3 = screenshot_path_in(&abs.to_string_lossy(), &c, Some(PathBuf::from("/nonexistent"))).unwrap();
        assert_eq!(p3, dir.join("abs").join("hello.png"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
