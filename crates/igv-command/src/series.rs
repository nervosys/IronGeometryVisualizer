//! ParaView JSON file series manifests.

use serde::Deserialize;
use std::io;
use std::path::{Component, Path, PathBuf};

#[derive(Deserialize)]
struct Manifest {
    #[serde(rename = "file-series-version")]
    version: String,
    files: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    name: PathBuf,
    time: f64,
}

pub(crate) fn is_manifest(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("series"))
}

pub(crate) fn read(path: &Path) -> io::Result<Vec<(PathBuf, f64)>> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    let bytes = std::fs::read(path)?;
    let json = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    let manifest: Manifest = serde_json::from_slice(json).map_err(|e| invalid(e.to_string()))?;
    if manifest.version != "1.0" {
        return Err(invalid(format!("unsupported file-series-version '{}'", manifest.version)));
    }
    if manifest.files.is_empty() {
        return Err(invalid("file series has no snapshots".into()));
    }
    let base = path.parent().unwrap_or(Path::new(""));
    manifest
        .files
        .into_iter()
        .enumerate()
        .map(|(i, entry)| {
            if entry.name.as_os_str().is_empty() || is_manifest(&entry.name) || !entry.time.is_finite() {
                return Err(invalid(format!("snapshot {i} needs a file name and a finite time")));
            }
            // Snapshots live beside the manifest: no absolute paths, drive prefixes or `..`, as for `.vtm`.
            if !entry.name.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
                return Err(invalid(format!(
                    "snapshot {i} path '{}' must stay inside the manifest's folder",
                    entry.name.display()
                )));
            }
            Ok((base.join(entry.name), entry.time))
        })
        .collect()
}
