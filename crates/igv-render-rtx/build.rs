//! Compiles the GLSL shaders in `src/shaders` to SPIR-V with `glslc` (from `%VULKAN_SDK%\Bin` or `PATH`).
//!
//! When `glslc` is missing, the precompiled `.spv` files committed under `src/shaders/spv` are used instead, so users
//! without the Vulkan SDK can still build. When `glslc` is present the committed files are refreshed (set
//! `IGV_NO_SPV_UPDATE=1` to skip that).

use std::path::{Path, PathBuf};
use std::process::Command;

/// (source file, output name, glslc stage)
const SHADERS: &[(&str, &str, &str)] = &[
    ("raygen.rgen", "raygen.spv", "rgen"),
    ("miss.rmiss", "miss.spv", "rmiss"),
    ("shadow_miss.rmiss", "shadow_miss.spv", "rmiss"),
    ("closest.rchit", "closest.spv", "rchit"),
    ("any.rahit", "any.spv", "rahit"),
    ("shadow_any.rahit", "shadow_any.spv", "rahit"),
    ("points.rint", "points_int.spv", "rint"),
    ("points.rchit", "points_chit.spv", "rchit"),
    ("splats.rint", "splats_int.spv", "rint"),
    ("splats_any.rahit", "splats_any.spv", "rahit"),
    ("splats_shadow.rahit", "splats_shadow.spv", "rahit"),
    ("splats.rchit", "splats_chit.spv", "rchit"),
    ("denoise_pre.comp", "denoise_pre.spv", "comp"),
    ("denoise_atrous.comp", "denoise_atrous.spv", "comp"),
    ("tonemap.comp", "tonemap.spv", "comp"),
];

fn find_glslc() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "glslc.exe" } else { "glslc" };
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let p = Path::new(&sdk).join("Bin").join(exe);
        if p.exists() {
            return Some(p);
        }
        let p = Path::new(&sdk).join("bin").join(exe);
        if p.exists() {
            return Some(p);
        }
    }
    let ok = Command::new(exe).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    ok.then(|| PathBuf::from(exe))
}

fn main() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let src = manifest.join("src").join("shaders");
    let spv_dir = src.join("spv");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=IGV_NO_SPV_UPDATE");
    if let Ok(rd) = std::fs::read_dir(&src) {
        for e in rd.flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }
    let glslc = find_glslc();
    match &glslc {
        Some(p) => println!("cargo:warning=igv-render-rtx: compiling shaders with {}", p.display()),
        None => {
            println!("cargo:warning=igv-render-rtx: glslc not found; using precompiled SPIR-V from src/shaders/spv")
        }
    }
    let update = std::env::var_os("IGV_NO_SPV_UPDATE").is_none();
    let mut ok = true;
    for (file, name, stage) in SHADERS {
        let input = src.join(file);
        let output = out.join(name);
        let committed = spv_dir.join(name);
        let mut done = false;
        if let Some(g) = &glslc {
            let status = Command::new(g)
                .arg(format!("-fshader-stage={stage}"))
                .args(["--target-env=vulkan1.2", "--target-spv=spv1.4", "-O", "-I"])
                .arg(&src)
                .arg("-o")
                .arg(&output)
                .arg(&input)
                .output();
            match status {
                Ok(o) if o.status.success() => {
                    done = true;
                    if update {
                        let new = std::fs::read(&output).unwrap();
                        if std::fs::read(&committed).map(|old| old != new).unwrap_or(true) {
                            let _ = std::fs::create_dir_all(&spv_dir);
                            let _ = std::fs::write(&committed, new);
                        }
                    }
                }
                Ok(o) => {
                    println!(
                        "cargo:warning=glslc failed for {file}:\n{}",
                        String::from_utf8_lossy(&o.stderr).replace('\n', "\ncargo:warning=")
                    );
                    ok = false;
                }
                Err(e) => println!("cargo:warning=cannot run glslc: {e}"),
            }
        }
        if !done && glslc.is_none() {
            match std::fs::copy(&committed, &output) {
                Ok(_) => {}
                Err(e) => {
                    println!("cargo:warning=missing precompiled shader {}: {e}", committed.display());
                    ok = false;
                }
            }
        }
    }
    if !ok {
        panic!("shader compilation failed (see warnings above)");
    }
}
