//! F3D verbosity levels (`--verbose`, Shift + V, `cycle_verbose_level`) on top of the `log` crate's global maximum
//! level, so they work whichever logger the binary installed.

use log::LevelFilter;

/// F3D's level names, in its cycle order.
pub const LEVELS: [&str; 5] = ["debug", "info", "warning", "error", "quiet"];

/// Parse a level name (`warn` is accepted for `warning`).
pub fn parse(s: &str) -> Option<LevelFilter> {
    Some(match s.trim().to_ascii_lowercase().as_str() {
        "debug" => LevelFilter::Debug,
        "info" => LevelFilter::Info,
        "warning" | "warn" => LevelFilter::Warn,
        "error" => LevelFilter::Error,
        "quiet" => LevelFilter::Off,
        _ => return None,
    })
}

/// F3D name of a level filter (`trace` counts as debug).
pub fn name(l: LevelFilter) -> &'static str {
    match l {
        LevelFilter::Trace | LevelFilter::Debug => "debug",
        LevelFilter::Info => "info",
        LevelFilter::Warn => "warning",
        LevelFilter::Error => "error",
        LevelFilter::Off => "quiet",
    }
}

/// The level after `l` in F3D's cycle: debug, info, warning, error, quiet, debug.
pub fn next(l: LevelFilter) -> LevelFilter {
    match l {
        LevelFilter::Trace | LevelFilter::Debug => LevelFilter::Info,
        LevelFilter::Info => LevelFilter::Warn,
        LevelFilter::Warn => LevelFilter::Error,
        LevelFilter::Error => LevelFilter::Off,
        LevelFilter::Off => LevelFilter::Debug,
    }
}

/// Current level name.
pub fn current() -> &'static str {
    name(log::max_level())
}

/// Switch to the next level; returns its name.
pub fn cycle() -> &'static str {
    let n = next(log::max_level());
    log::set_max_level(n);
    name(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycle_order_and_names() {
        let mut l = LevelFilter::Debug;
        let mut seen = Vec::new();
        for _ in 0..6 {
            seen.push(name(l));
            l = next(l);
        }
        assert_eq!(seen, ["debug", "info", "warning", "error", "quiet", "debug"]);
        for n in LEVELS {
            assert_eq!(name(parse(n).unwrap()), n);
        }
        assert_eq!(parse("WARN"), Some(LevelFilter::Warn));
        assert_eq!(parse("loud"), None);
    }
}
