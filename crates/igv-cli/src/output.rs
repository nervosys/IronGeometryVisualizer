//! `--output`: filename templates (`{model}`, `{n}`, ...), `--output=-` for stdout, and the render itself.

use crate::{Cli, emit, mark};
use igv_command::template::{self, TemplateCtx};
use igv_command::{CommandError, Session};
use serde_json::json;

/// Resolve `--output`: `-` stays `-`; anything else goes through the filename template.
pub fn resolve_output(cli: &Cli, out: &str) -> Result<String, CommandError> {
    if out == "-" {
        return Ok("-".into());
    }
    let ctx = TemplateCtx::new(&cli.files);
    template::expand_fs(out, &ctx).map_err(|e| CommandError::new("invalid_params", format!("--output: {e}")))
}

/// Render and write the image to the `--output` target, then report.
pub fn write_output(session: &mut Session, cli: &Cli) -> Result<(), CommandError> {
    let raw = cli.output.as_ref().map(|o| o.to_string_lossy().to_string()).unwrap_or_default();
    let target = resolve_output(cli, &raw)?;
    let to_stdout = target == "-";
    let mut p = json!({});
    if !to_stdout {
        p["path"] = json!(target);
    }
    if let Some(b) = &cli.backend {
        p["backend"] = json!(b);
    }
    if cli.no_background {
        p["no_background"] = json!(true);
    }
    let r = session.execute("render", p)?;
    if to_stdout {
        let img = session
            .last_frame
            .as_ref()
            .map(|f| &f.image)
            .ok_or_else(|| CommandError::new("render_error", "no frame was rendered"))?;
        let png = igv_command::encode_png(img)?;
        crate::pipe::write_stdout(&png).map_err(|e| CommandError::new("io_error", e))?;
    }
    mark("rendered and written");
    // stdout carries the image in `-` mode, so `--json` output would corrupt it.
    if !to_stdout {
        emit(cli, "render", &r);
    }
    if !cli.json || to_stdout {
        let m = &r["meta"];
        eprintln!(
            "igv: wrote {} ({}x{}, {} backend, {} spp{}, {:.1} ms)",
            if to_stdout { "PNG to stdout" } else { &target },
            r["width"],
            r["height"],
            m["backend"].as_str().unwrap_or("?"),
            m["samples"],
            if m["denoised"].as_bool() == Some(true) { ", denoised" } else { "" },
            m["frame_ms"].as_f64().unwrap_or(0.0)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn output_templates_and_stdout() {
        let cli = Cli::try_parse_from(["igv", "/m/hello.glb", "-o", "x"]).unwrap();
        assert_eq!(resolve_output(&cli, "-").unwrap(), "-");
        assert_eq!(resolve_output(&cli, "plain.png").unwrap(), "plain.png");
        assert_eq!(resolve_output(&cli, "{model}_{model_ext}.png").unwrap(), "hello_glb.png");
        assert_eq!(resolve_output(&cli, "{{model}}.png").unwrap(), "{model}.png");
        let unique = std::env::temp_dir().join(format!("igv-out-test-{}-{{n:2}}.png", std::process::id()));
        let first = resolve_output(&cli, &unique.to_string_lossy()).unwrap();
        assert!(first.ends_with("-01.png"), "{first}");
        std::fs::write(&first, b"x").unwrap();
        let second = resolve_output(&cli, &unique.to_string_lossy()).unwrap();
        assert!(second.ends_with("-02.png"), "{second}");
        let _ = std::fs::remove_file(first);
    }
}
