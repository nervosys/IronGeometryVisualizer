//! Compare `igv` with F3D on the same machine and models (PLAN.md section 4).
//!
//! For each model and tool it runs `<tool> <model> --output <png> --resolution W,H` several times as a fresh
//! process, and records wall time (cold start + load + first frame) and peak working set. It also records install
//! size. Results go to `bench/out/results.json` and `bench/out/results.md`, with ratios against the budgets.
//!
//! The minimum of the runs is reported: contention only adds time, so the minimum is the best estimate of the work.

use clap::Parser;
use serde::Serialize;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Benchmark igv against F3D")]
struct Args {
    /// Path to the igv binary (release build).
    #[arg(long, default_value = "C:/cargo-target-igv/release/igv.exe")]
    igv: PathBuf,
    /// Path to F3D's console binary.
    #[arg(long, default_value = "C:/Program Files/F3D/bin/f3d-console.exe")]
    f3d: PathBuf,
    /// F3D installation root (for install size).
    #[arg(long, default_value = "C:/Program Files/F3D")]
    f3d_root: PathBuf,
    /// Where generated models and images go (default `$IGV_TMP/bench`, else `<temp dir>/igv-tmp/bench`).
    #[arg(long)]
    work: Option<PathBuf>,
    /// Output directory for results.
    #[arg(long, default_value = "bench/out")]
    out: PathBuf,
    /// Runs per (tool, model).
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// Largest sphere to generate, in triangles.
    #[arg(long, default_value_t = 2_000_000)]
    max_triangles: usize,
    #[arg(long, default_value = "1920,1080")]
    resolution: String,
}

#[derive(Serialize)]
struct Sample {
    tool: String,
    model: String,
    triangles: usize,
    ok: bool,
    min_ms: f64,
    median_ms: f64,
    peak_mb: f64,
    error: Option<String>,
}

/// Write a UV sphere with about `tris` triangles as binary STL.
fn write_sphere_stl(path: &Path, tris: usize) -> std::io::Result<usize> {
    let rings = (((tris / 2) as f64).sqrt() as usize).max(4);
    let segs = rings * 2;
    let count = 2 * segs * (rings - 1);
    let mut w = BufWriter::new(fs::File::create(path)?);
    w.write_all(&[0u8; 80])?;
    w.write_all(&(count as u32).to_le_bytes())?;
    let p = |i: usize, j: usize| -> [f32; 3] {
        let th = std::f64::consts::PI * i as f64 / rings as f64;
        let ph = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
        [(th.sin() * ph.cos()) as f32, th.cos() as f32, (th.sin() * ph.sin()) as f32]
    };
    let mut emit = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> std::io::Result<()> {
        let n = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        for v in [n, a, b, c] {
            for x in v {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        w.write_all(&[0, 0])
    };
    let mut written = 0;
    for i in 0..rings {
        for j in 0..segs {
            let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
            if i != 0 {
                emit(a, c, d)?;
                written += 1;
            }
            if i != rings - 1 {
                emit(a, b, c)?;
                written += 1;
            }
        }
    }
    debug_assert_eq!(written, count);
    w.flush()?;
    Ok(count)
}

#[cfg(windows)]
fn peak_working_set(child: &std::process::Child) -> f64 {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: the handle is owned by `child` and stays open until it is dropped; `c` is a valid out-pointer.
    let ok = unsafe { GetProcessMemoryInfo(child.as_raw_handle() as _, &mut c, c.cb) };
    if ok != 0 { c.PeakWorkingSetSize as f64 / (1024.0 * 1024.0) } else { f64::NAN }
}

#[cfg(not(windows))]
fn peak_working_set(_child: &std::process::Child) -> f64 {
    f64::NAN
}

fn run_once(tool: &Path, model: &Path, png: &Path, res: &str) -> Result<(f64, f64), String> {
    let _ = fs::remove_file(png);
    let t = Instant::now();
    let mut child = Command::new(tool)
        .arg(model)
        .arg(format!("--output={}", png.display()))
        .arg(format!("--resolution={res}"))
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", tool.display()))?;
    let status = child.wait().map_err(|e| e.to_string())?;
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let peak = peak_working_set(&child);
    if !status.success() || !png.exists() {
        let mut err = String::new();
        if let Some(mut s) = child.stderr.take() {
            use std::io::Read;
            let _ = s.read_to_string(&mut err);
        }
        return Err(format!("exit {status}: {}", err.trim().chars().take(400).collect::<String>()));
    }
    Ok((ms, peak))
}

fn dir_size(p: &Path) -> u64 {
    let Ok(md) = fs::metadata(p) else { return 0 };
    if md.is_file() {
        return md.len();
    }
    fs::read_dir(p).map(|rd| rd.flatten().map(|e| dir_size(&e.path())).sum()).unwrap_or(0)
}

fn main() {
    let mut a = Args::parse();
    let work = a.work.take().unwrap_or_else(|| {
        std::env::var_os("IGV_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("igv-tmp"))
            .join("bench")
    });
    fs::create_dir_all(&work).expect("create work dir");
    fs::create_dir_all(&a.out).expect("create out dir");

    let mut models = Vec::new();
    for tris in [1_000usize, 200_000, 2_000_000, 10_000_000] {
        if tris > a.max_triangles {
            continue;
        }
        let path = work.join(format!("sphere_{tris}.stl"));
        let n = if path.exists() {
            ((fs::metadata(&path).map(|m| m.len()).unwrap_or(84) - 84) / 50) as usize
        } else {
            eprintln!("generating {}", path.display());
            write_sphere_stl(&path, tris).expect("write model")
        };
        models.push((path, n));
    }

    let mut tools: Vec<(&str, &PathBuf)> = Vec::new();
    for (name, p) in [("igv", &a.igv), ("f3d", &a.f3d)] {
        if p.exists() {
            tools.push((name, p));
        } else {
            eprintln!("skipping {name}: {} not found", p.display());
        }
    }

    let mut samples = Vec::new();
    for (model, tris) in &models {
        for (name, tool) in &tools {
            let png = work.join(format!("{name}_{tris}.png"));
            let mut times = Vec::new();
            let mut peaks = Vec::new();
            let mut error = None;
            for _ in 0..a.runs.max(1) {
                match run_once(tool, model, &png, &a.resolution) {
                    Ok((ms, pk)) => {
                        times.push(ms);
                        peaks.push(pk);
                    }
                    Err(e) => {
                        error = Some(e);
                        break;
                    }
                }
            }
            times.sort_by(f64::total_cmp);
            let s = Sample {
                tool: name.to_string(),
                model: model.file_name().unwrap().to_string_lossy().into(),
                triangles: *tris,
                ok: error.is_none() && !times.is_empty(),
                min_ms: times.first().copied().unwrap_or(f64::NAN),
                median_ms: times.get(times.len() / 2).copied().unwrap_or(f64::NAN),
                peak_mb: peaks.iter().copied().fold(f64::NAN, f64::max),
                error,
            };
            eprintln!(
                "{:>4} {:>12} tris: min {:>8.1} ms  peak {:>7.1} MB {}",
                s.tool,
                s.triangles,
                s.min_ms,
                s.peak_mb,
                s.error.as_deref().unwrap_or("")
            );
            samples.push(s);
        }
    }

    let igv_size = dir_size(&a.igv) as f64 / 1048576.0;
    let f3d_size = dir_size(&a.f3d_root) as f64 / 1048576.0;
    let f3d_version = Command::new(&a.f3d)
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").to_string());

    let mut md = String::from("# igv vs F3D\n\n");
    md += &format!(
        "F3D: {}\n\nResolution {}; minimum of {} runs; fresh process each run (cold start + load + first frame + PNG).\n\n",
        f3d_version.clone().unwrap_or_default(),
        a.resolution,
        a.runs
    );
    md += &format!(
        "| Install size | igv {igv_size:.1} MB | F3D {f3d_size:.1} MB | ratio {:.2} (budget ≤ 0.25) |\n|---|---|---|---|\n\n",
        igv_size / f3d_size
    );
    md += "| Model | Triangles | igv ms | F3D ms | time ratio (budget ≤ 0.5) | igv MB | F3D MB | memory ratio (budget ≤ 0.6) |\n|---|---|---|---|---|---|---|---|\n";
    for (model, tris) in &models {
        let name = model.file_name().unwrap().to_string_lossy();
        let get = |t: &str| samples.iter().find(|s| s.tool == t && s.model == name);
        let (i, f) = (get("igv"), get("f3d"));
        let cell = |s: Option<&Sample>, v: fn(&Sample) -> f64| {
            s.filter(|s| s.ok).map_or("fail".to_string(), |s| format!("{:.1}", v(s)))
        };
        let ratio = |v: fn(&Sample) -> f64| match (i.filter(|s| s.ok), f.filter(|s| s.ok)) {
            (Some(i), Some(f)) => format!("{:.2}", v(i) / v(f)),
            _ => "—".into(),
        };
        md += &format!(
            "| {name} | {tris} | {} | {} | {} | {} | {} | {} |\n",
            cell(i, |s| s.min_ms),
            cell(f, |s| s.min_ms),
            ratio(|s| s.min_ms),
            cell(i, |s| s.peak_mb),
            cell(f, |s| s.peak_mb),
            ratio(|s| s.peak_mb)
        );
    }
    let json = serde_json::json!({
        "resolution": a.resolution, "runs": a.runs, "f3d_version": f3d_version,
        "install_mb": {"igv": igv_size, "f3d": f3d_size}, "samples": samples,
    });
    fs::write(a.out.join("results.json"), serde_json::to_string_pretty(&json).unwrap()).expect("write json");
    fs::write(a.out.join("results.md"), &md).expect("write md");
    println!("{md}");
}
