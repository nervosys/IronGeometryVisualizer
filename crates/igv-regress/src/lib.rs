//! Image-regression harness for IronGeometryVisualizer.
//!
//! * [`metric`]: dependency-free perceptual metric (per-pixel CIE76 delta-E in Lab) with mean and 99th percentile.
//! * [`golden`]: golden-image comparison, `IGV_BLESS=1` blessing, `actual`/`diff` output on failure.
//! * [`models`]: procedural test models (STL, OBJ+MTL, PLY, HDR, legacy VTK CFD grids and a `.series`) written to a temp directory, plus in-memory scenes.
//!
//! Environment variables: `IGV_BLESS=1` (re)writes goldens, `IGV_REGRESS_OUT` (default `<tmp>/regress-out`), `IGV_TMP` (scratch root, default
//! `<temp dir>/igv-tmp`), `IGV_GOLDEN_SET` (force a golden sub-directory), `IGV_REGRESS_ONLY`
//! (comma-separated case-name prefixes to run), `IGV_REGRESS_SOFT_ADVISORY=1`
//! (mismatches on a software adapter without its own goldens are warnings), `F3D_EXE` (vs-F3D report).

pub mod golden;
pub mod metric;
pub mod models;

use std::path::PathBuf;

/// Scratch directory for test output: `$IGV_TMP`, else `<temp dir>/igv-tmp`.
pub fn tmp_dir() -> PathBuf {
    std::env::var_os("IGV_TMP").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("igv-tmp"))
}

/// Directory for `actual.png`, diff heat-maps and reports.
pub fn out_dir() -> PathBuf {
    let p = match std::env::var_os("IGV_REGRESS_OUT") {
        Some(v) => PathBuf::from(v),
        None => tmp_dir().join("regress-out"),
    };
    let _ = std::fs::create_dir_all(&p);
    p
}

/// Root of the repository's `reference/f3d/testing/data` (absent in CI: reference/ is gitignored).
pub fn f3d_data_dir() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data");
    p.is_dir().then_some(p)
}

/// Serialises GPU use between the wgpu and rtx suites (cargo runs tests on parallel threads).
pub static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
