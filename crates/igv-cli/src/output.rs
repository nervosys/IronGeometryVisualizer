//! `--output`: filename templates (`{model}`, `{n}`, ...), `--output=-` for stdout, and the render itself.

use crate::{Cli, emit, mark};
use igv_command::shutter::{Exposure, Shutter};
use igv_command::template::{self, TemplateCtx};
use igv_command::{CommandError, Session};
use serde_json::json;

/// Resolve `--output`: `-` stays `-`; anything else goes through the filename template.
pub fn resolve_output(cli: &Cli, out: &str) -> Result<String, CommandError> {
    resolve_output_frame(cli, out, None)
}

/// Resolve `--output` with an optional animation frame number for `{frame}` / `{frame:W}`.
pub fn resolve_output_frame(cli: &Cli, out: &str, frame: Option<u64>) -> Result<String, CommandError> {
    if out == "-" {
        return Ok("-".into());
    }
    let mut ctx = TemplateCtx::new(&cli.files);
    ctx.frame = frame;
    template::expand_fs(out, &ctx).map_err(|e| CommandError::new("invalid_params", format!("--output: {e}")))
}

/// Whether `--output` names a Gaussian-splat file to write rather than a picture to render.
pub fn is_splat_output(out: &std::path::Path) -> bool {
    out.extension().is_some_and(|e| e.eq_ignore_ascii_case("sog")) || igv_load::is_chunked(out)
}

fn write_splats(session: &Session, cli: &Cli, target: &str) -> Result<(), CommandError> {
    let path = std::path::Path::new(target);
    let (n, bytes) = igv_load::write_sog(&session.scene, path).map_err(|e| CommandError::new("export_error", e))?;
    mark("splats written");
    emit(cli, "export", &json!({"path": target, "splats": n, "bytes": bytes}));
    if !cli.json {
        eprintln!("igv: wrote {target} ({n} splats, {:.1} MB)", bytes as f64 / 1e6);
    }
    Ok(())
}

/// Render and write the image(s) to the `--output` target, then report.
///
/// When `--output` contains `{frame}` (or `{frame:W}`), exports every frame of the active snapshot / file-group
/// timeline (starting from `--animation-time` if given) while keeping the camera fixed across frames.
pub fn write_output(session: &mut Session, cli: &Cli) -> Result<(), CommandError> {
    let raw = cli.output.as_ref().map(|o| o.to_string_lossy().to_string()).unwrap_or_default();
    if raw != "-" && template::has_frame_placeholder(&raw) {
        return write_animation_frames(session, cli, &raw);
    }
    let target = resolve_output(cli, &raw)?;
    match shutter(cli)? {
        Some(shutter) if session.uses_scene_animation() => {
            let time = session.playback.time.unwrap_or(0.0);
            write_exposed(session, cli, &target, time, shutter)
        }
        Some(_) => {
            log::warn!("nothing moves in this scene, so --shutter and --rolling-shutter do nothing");
            render_single_output(session, cli, &target)
        }
        None => render_single_output(session, cli, &target),
    }
}

/// The shutter asked for, if any.
fn shutter(cli: &Cli) -> Result<Option<Shutter>, CommandError> {
    let phone = |v| if cli.phone_camera { v } else { 0.0 };
    match (cli.shutter.unwrap_or(phone(0.0125)), cli.rolling_shutter.unwrap_or(phone(0.016))) {
        (0.0, 0.0) => Ok(None),
        (exposure, readout) => Shutter::new(exposure, readout, cli.shutter_samples.unwrap_or(16))
            .map(Some)
            .map_err(|e| CommandError::new("invalid_params", e)),
    }
}

fn write_animation_frames(session: &mut Session, cli: &Cli, raw: &str) -> Result<(), CommandError> {
    if session.uses_scene_animation() {
        let Some((lo, hi)) = session.scene_animation_range() else {
            let target = resolve_output_frame(cli, raw, Some(0))?;
            return render_single_output(session, cli, &target);
        };
        let fps = if session.playback.frame_rate.is_finite() && session.playback.frame_rate > 0.0 {
            session.playback.frame_rate
        } else {
            30.0
        };
        let start_t = cli.animation_time.map_or(lo, |t| t.clamp(lo, hi));
        let shutter = shutter(cli)?;
        let count = (((hi - start_t).max(0.0) * fps).floor() as usize).saturating_add(1).max(1);
        for frame in 0..count {
            let t = (start_t + frame as f64 / fps).min(hi);
            let target = resolve_output_frame(cli, raw, Some(frame as u64))?;
            if let Some(shutter) = shutter {
                write_exposed(session, cli, &target, t, shutter)?;
            } else {
                session.apply_scene_animation(t);
                render_single_output(session, cli, &target)?;
            }
        }
        return Ok(());
    }
    let tl = igv_command::Timeline::from_groups(&session.groups, session.playback.frame_rate);
    if tl.len() <= 1 {
        let target = resolve_output_frame(cli, raw, Some(0))?;
        return render_single_output(session, cli, &target);
    }
    let start = match cli.animation_time {
        Some(t) => tl.frame_at(t),
        None => 0,
    };
    session.stepping = true;
    for (exported, pos) in (start..tl.len()).enumerate() {
        let group_idx = tl.group(pos);
        if session.groups.current() != Some(group_idx) {
            session.execute("load_file_group", json!({"index": group_idx, "keep_camera": true}))?;
        }
        let target = resolve_output_frame(cli, raw, Some(exported as u64))?;
        render_single_output(session, cli, &target)?;
    }
    Ok(())
}

/// Render the frame that starts at `time` as a camera with this shutter would take it.
fn write_exposed(
    session: &mut Session,
    cli: &Cli,
    target: &str,
    time: f64,
    shutter: Shutter,
) -> Result<(), CommandError> {
    let mut sum: Option<Exposure> = None;
    let params = render_params(cli);
    for i in 0..shutter.samples {
        session.apply_scene_animation(time + shutter.time(i));
        session.execute("render", params.clone())?;
        let img = session.last_frame.as_ref().map(|f| &f.image);
        let img = img.ok_or_else(|| CommandError::new("render_error", "no frame was rendered"))?;
        sum.get_or_insert_with(|| Exposure::new(shutter, img.width, img.height)).add(i, img);
    }
    let img = sum.ok_or_else(|| CommandError::new("render_error", "no frame was rendered"))?.develop();
    if target == "-" {
        let png = igv_command::encode_png(&img)?;
        return crate::pipe::write_stdout(&png).map_err(|e| CommandError::new("io_error", e));
    }
    igv_command::write_png(target.as_ref(), &img)?;
    let r = json!({"path": target, "width": img.width, "height": img.height, "time": time, "samples": shutter.samples});
    emit(cli, "render", &r);
    if !cli.json {
        eprintln!("igv: wrote {target} ({}x{}, {} pictures)", img.width, img.height, shutter.samples);
    }
    Ok(())
}

fn render_params(cli: &Cli) -> serde_json::Value {
    let mut p = json!({});
    if let Some(b) = &cli.backend {
        p["backend"] = json!(b);
    }
    if cli.no_background.unwrap_or(false) {
        p["no_background"] = json!(true);
    }
    p
}

fn render_single_output(session: &mut Session, cli: &Cli, target: &str) -> Result<(), CommandError> {
    if is_splat_output(target.as_ref()) {
        return write_splats(session, cli, target);
    }
    let to_stdout = target == "-";
    let mut p = render_params(cli);
    if !to_stdout {
        p["path"] = json!(target);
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
            if to_stdout { "PNG to stdout" } else { target },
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

/// `--reference`: render, compare with the reference PNG and fail when the error exceeds the threshold (F3D
/// `--reference` / `--reference-threshold`). With `--output` the rendering is written when the reference is missing
/// or the comparison fails; a passing run writes nothing, as in F3D.
pub fn check_reference(session: &mut Session, cli: &Cli) -> Result<(), CommandError> {
    let reference = cli.reference.as_ref().ok_or_else(|| CommandError::new("invalid_params", "no --reference"))?;
    if session.files.is_empty() {
        return Err(CommandError::new("invalid_state", "No file loaded, no rendering performed"));
    }
    let raw = cli.output.as_ref().map(|o| o.to_string_lossy().to_string()).unwrap_or_default();
    let target =
        if raw.is_empty() || raw == "-" { None } else { Some(std::path::PathBuf::from(resolve_output(cli, &raw)?)) };
    let mut p = json!({});
    if let Some(b) = &cli.backend {
        p["backend"] = json!(b);
    }
    if cli.no_background.unwrap_or(false) {
        p["no_background"] = json!(true);
    }
    // A missing reference needs no comparison, but F3D still renders to write the new reference.
    session.execute("render", p)?;
    let img = session
        .last_frame
        .as_ref()
        .map(|f| &f.image)
        .ok_or_else(|| CommandError::new("render_error", "no frame was rendered"))?;
    let threshold = cli.reference_threshold.unwrap_or(0.04);
    let error = igv_command::reference::check_reference(img, reference, threshold, target.as_deref())?;
    if session.groups.len() > 1 {
        log::warn!("Image comparison was performed using a single 3D file, other provided 3D files were ignored.");
    }
    eprintln!("igv: image comparison success with an error difference of: {error}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use igv_scene::{
        Camera, FormatInfo, FrameMeta, Image, LoadError, Loader, RenderBackend, RenderError, RenderOptions,
        RenderOutput, Scene,
    };
    use std::sync::{Arc, Mutex};

    struct AnyFile;
    impl Loader for AnyFile {
        fn load(&self, _path: &std::path::Path) -> Result<Scene, LoadError> {
            Ok(Scene::new("stub"))
        }
        fn formats(&self) -> Vec<FormatInfo> {
            vec![]
        }
    }

    /// Renders a flat colour that the test can change between runs.
    struct Colour(Arc<Mutex<[u8; 3]>>);
    impl RenderBackend for Colour {
        fn name(&self) -> &str {
            "stub"
        }
        fn render(&mut self, _s: &Scene, _c: &Camera, o: &RenderOptions) -> Result<RenderOutput, RenderError> {
            let c = *self.0.lock().unwrap();
            let mut image = Image::new(o.width, o.height);
            for p in image.rgba8.as_chunks_mut::<4>().0 {
                p.copy_from_slice(&[c[0], c[1], c[2], 255]);
            }
            Ok(RenderOutput { image, meta: FrameMeta { backend: "stub".into(), samples: 1, ..Default::default() } })
        }
    }

    #[test]
    fn reference_comparison_pass_fail_and_missing() {
        let dir = std::env::temp_dir().join(format!("igv-cli-ref-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (reference, out) = (dir.join("ref.png"), dir.join("out.png"));
        let colour = Arc::new(Mutex::new([200u8, 40, 40]));
        let mut session = Session::new(Arc::new(AnyFile));
        session.add_backend("wgpu", Box::new(Colour(colour.clone())));
        session.options.width = 32;
        session.options.height = 24;
        let run = |session: &mut Session, extra: &[&str]| {
            let mut args = vec!["igv", "model.stl", "--reference", reference.to_str().unwrap()];
            args.extend_from_slice(extra);
            let cli = Cli::try_parse_from(args).unwrap();
            check_reference(session, &cli)
        };
        // No file loaded: nothing to render.
        assert_eq!(run(&mut session, &[]).unwrap_err().code, "invalid_state");
        session.add_path(std::path::Path::new("model.stl")).unwrap();
        session.execute("load_file_group", json!({"index": 0})).unwrap();

        // Missing reference, no --output: fails, writes nothing.
        let e = run(&mut session, &[]).unwrap_err();
        assert_eq!(e.code, "reference_missing");
        assert!(!reference.exists() && !out.exists());
        // Missing reference with --output: the rendering is written there and the run still fails.
        let e = run(&mut session, &["-o", out.to_str().unwrap()]).unwrap_err();
        assert_eq!(e.code, "reference_missing");
        assert!(e.message.contains("outputted"), "{e:?}");
        std::fs::rename(&out, &reference).unwrap();

        // Same rendering: pass, and a passing run does not write --output.
        run(&mut session, &["-o", out.to_str().unwrap()]).unwrap();
        assert!(!out.exists());

        // Different rendering: fail with the error and threshold, write --output.
        *colour.lock().unwrap() = [20, 200, 220];
        let e = run(&mut session, &["-o", out.to_str().unwrap()]).unwrap_err();
        assert_eq!(e.code, "reference_mismatch");
        assert!(e.message.contains("higher than the threshold of 0.04"), "{e:?}");
        assert!(out.exists());
        // A threshold of 1 accepts anything of the same size.
        run(&mut session, &["--reference-threshold", "1"]).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_group_and_reference_flags_parse() {
        let cli = Cli::try_parse_from([
            "igv",
            "a.stl",
            "--multi-file-mode=dir",
            "--multi-file-regex",
            "part(\\d+)",
            "--recursive-dir-add",
            "--remove-empty-file-groups",
            "--reference=r.png",
            "--reference-threshold=0.1",
        ])
        .unwrap();
        assert_eq!(cli.multi_file_mode.as_deref(), Some("dir"));
        assert_eq!(cli.multi_file_regex.as_deref(), Some("part(\\d+)"));
        assert_eq!(cli.recursive_dir_add, Some(true));
        assert_eq!(cli.remove_empty_file_groups, Some(true));
        assert_eq!(
            (cli.reference.as_deref(), cli.reference_threshold),
            (Some(std::path::Path::new("r.png")), Some(0.1))
        );
        let none = Cli::try_parse_from(["igv", "a.stl"]).unwrap();
        assert!(none.multi_file_mode.is_none() && none.recursive_dir_add.is_none() && none.reference.is_none());
    }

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

    #[test]
    fn frame_template_exports_animation_sequence() {
        let dir = std::env::temp_dir().join(format!("igv-cli-frames-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let colour = Arc::new(Mutex::new([40u8, 120, 220]));
        let mut session = Session::new(Arc::new(AnyFile));
        session.add_backend("wgpu", Box::new(Colour(colour)));
        session.options.width = 16;
        session.options.height = 16;
        for f in ["f0.stl", "f1.stl", "f2.stl"] {
            session.add_path(std::path::Path::new(f)).unwrap();
        }
        session.execute("load_file_group", json!({"index": 0})).unwrap();
        let pattern = dir.join("anim_{frame:3}.png");
        let cli = Cli::try_parse_from(["igv", "f0.stl", "f1.stl", "f2.stl", "-o", pattern.to_str().unwrap()]).unwrap();
        write_output(&mut session, &cli).unwrap();
        assert!(dir.join("anim_000.png").is_file());
        assert!(dir.join("anim_001.png").is_file());
        assert!(dir.join("anim_002.png").is_file());
        assert!(!dir.join("anim_003.png").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
