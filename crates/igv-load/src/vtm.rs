//! VTK XML multiblock manifests refer to datasets in sibling files.

use igv_scene::{Geometry, LoadError, Scene};
use std::fs;
use std::path::{Component, Path, PathBuf};

pub(crate) fn is_manifest(path: &Path) -> bool {
    extension(path).is_some_and(|ext| ext.eq_ignore_ascii_case("vtm"))
}

/// The most datasets one multiblock file may load in total, nested manifests included. Without it, manifests that
/// each list the next one many times multiply (10 entries over 10 levels is 10^10 loads) and the load never ends.
const MAX_DATASETS: usize = 10_000;

pub(crate) fn load(loader: &super::ConverterLoader, path: &Path, bytes: &[u8]) -> Result<Scene, LoadError> {
    let mut budget = MAX_DATASETS;
    load_nested(loader, path, bytes, &[], &mut budget)
}

fn load_nested(
    loader: &super::ConverterLoader,
    path: &Path,
    bytes: &[u8],
    parents: &[PathBuf],
    budget: &mut usize,
) -> Result<Scene, LoadError> {
    let error = |message: &str| LoadError::Parse(format!("{}: {message}", path.display()));
    let canonical = fs::canonicalize(path).map_err(|e| super::map_io(&e, path))?;
    if parents.contains(&canonical) {
        return Err(error("cyclic multiblock reference"));
    }
    if parents.len() >= 64 {
        return Err(error("multiblock nesting exceeds 64 manifests"));
    }
    let mut parents = parents.to_vec();
    parents.push(canonical);
    let xml = std::str::from_utf8(bytes).map_err(|e| error(&e.to_string()))?;
    let doc = roxmltree::Document::parse(xml).map_err(|e| error(&e.to_string()))?;
    let root = doc.root_element();
    if !root.has_tag_name("VTKFile") || root.attribute("type") != Some("vtkMultiBlockDataSet") {
        return Err(error("expected vtkMultiBlockDataSet VTK file"));
    }
    let blocks = root
        .children()
        .find(|n| n.has_tag_name("vtkMultiBlockDataSet"))
        .ok_or_else(|| error("missing multiblock element"))?;
    let mut scene = Scene::new(path.file_stem().unwrap_or_default().to_string_lossy());
    let base = path.parent().unwrap_or(Path::new(""));
    let mut count = 0;
    for dataset in blocks.descendants().filter(|n| n.has_tag_name("DataSet")) {
        // VTK allows empty entries for blocks with no data on this rank.
        let Some(file) = dataset.attribute("file").filter(|file| !file.is_empty()) else { continue };
        let file = Path::new(file);
        if !file.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
            || !extension(file).is_some_and(|ext| {
                ["vtp", "vtu", "vti", "vtr", "vts", "vtk", "vtm"].iter().any(|e| ext.eq_ignore_ascii_case(e))
            })
        {
            return Err(error(&format!("unsupported multiblock dataset path '{}'", file.display())));
        }
        if *budget == 0 {
            return Err(error(&format!("multiblock file references more than {MAX_DATASETS} datasets")));
        }
        *budget -= 1;
        let file = base.join(file);
        let nested = is_manifest(&file);
        let mut block = if nested {
            let bytes = fs::read(&file).map_err(|e| super::map_io(&e, &file))?;
            load_nested(loader, &file, &bytes, &parents, budget)?
        } else {
            loader.load_inner(&file, None, &std::collections::BTreeMap::new())?
        };
        if let Some(name) = dataset.attribute("name").filter(|name| !nested && !name.is_empty()) {
            let has_faces = block.meshes.iter().any(|m| !m.indices.is_empty());
            for mesh in &mut block.meshes {
                let mesh = std::sync::Arc::make_mut(mesh);
                mesh.name = if has_faces && mesh.indices.is_empty() && !mesh.lines.is_empty() {
                    format!("{name} lines")
                } else {
                    name.into()
                };
            }
            for volume in &mut block.volumes {
                let volume = std::sync::Arc::make_mut(volume);
                volume.name = name.into();
            }
            for instance in &mut block.instances {
                instance.name = match instance.geometry {
                    Geometry::Mesh(i) => block.meshes[i].name.clone(),
                    _ => name.into(),
                };
            }
        }
        scene.merge(block);
        count += 1;
    }
    if count == 0 {
        return Err(error("no datasets referenced by the multiblock file"));
    }
    scene.metadata.insert("format".into(), "VTK MultiBlock".into());
    if let Some(time) = root
        .children()
        .filter(|n| n.has_tag_name("FieldData"))
        .flat_map(|n| n.children())
        .find(|n| n.has_tag_name("DataArray") && n.attribute("Name") == Some("TimeValue"))
        .and_then(|n| n.text())
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
    {
        scene.metadata.insert("solver_time".into(), time.to_string());
    }
    scene.provenance.insert(0, format!("loaded {} with {count} VTK datasets", path.display()));
    Ok(scene)
}

fn extension(path: &Path) -> Option<&str> {
    path.extension()?.to_str()
}
