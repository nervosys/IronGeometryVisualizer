//! Google Draco (`.drc`) compressed triangle meshes and point clouds, decoded by the pure-Rust `draco-core`.
//!
//! Attributes follow F3D's `vtkF3DDracoReader`: positions, normals (also kept as the point array `Normals`),
//! colours (`Colors`), texture coordinates and any other attribute as a point array named `Generic#<index>`.
//! A stream with no faces is a point cloud.

use std::path::Path;

use draco_core::{DataType, DecoderBuffer, GeometryAttributeType, Mesh, MeshDecoder, PointAttribute};
use igv_scene::{Geometry, Instance, MeshData, ScalarArray, ScalarLocation, Scene, srgb_to_linear};

use crate::LoadError;

/// Full-range value of an integer attribute type, for normalising colours to 0..1.
fn int_range(t: DataType) -> Option<f32> {
    match t {
        DataType::Uint8 => Some(255.0),
        DataType::Uint16 => Some(65_535.0),
        DataType::Int8 => Some(127.0),
        DataType::Int16 => Some(32_767.0),
        _ => None,
    }
}

fn read(att: &PointAttribute, n: usize) -> (Vec<f32>, usize) {
    let c = att.num_components() as usize;
    (att.read_f32s(n, c), c)
}

/// Decode one Draco stream: a triangle mesh, or a point cloud (a mesh with no faces). Shared with the glTF
/// `KHR_draco_mesh_compression` rewrite.
pub(crate) fn decode(bytes: &[u8]) -> Result<Mesh, String> {
    if !bytes.starts_with(b"DRACO") || bytes.len() < 8 {
        return Err("not a Draco stream (no DRACO magic)".into());
    }
    // Header: magic(5) major minor encoder_type(0 = point cloud, 1 = mesh) method flags(u16).
    let mut mesh = Mesh::new();
    let status = if bytes[7] == 1 {
        MeshDecoder::new().decode(&mut DecoderBuffer::new(bytes), &mut mesh)
    } else {
        draco_core::PointCloudDecoder::new().decode(&mut DecoderBuffer::new(bytes), &mut mesh)
    };
    status.map_err(|e| format!("Draco decode failed: {e}"))?;
    Ok(mesh)
}

/// Load a `.drc` file.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let mesh = decode(bytes).map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;

    let n = mesh.num_points();
    let pos_att = mesh
        .named_attribute(GeometryAttributeType::Position)
        .ok_or_else(|| LoadError::Parse(format!("{}: Draco stream has no positions", path.display())))?;
    let (p, pc) = read(pos_att, n);
    if pc == 0 || n == 0 {
        return Err(LoadError::Parse(format!("{}: Draco stream has no points", path.display())));
    }
    let world: Vec<[f64; 3]> = p
        .chunks_exact(pc)
        .map(|v| [v[0] as f64, v.get(1).copied().unwrap_or(0.0) as f64, v.get(2).copied().unwrap_or(0.0) as f64])
        .collect();

    let mut normals = None;
    let mut uvs = None;
    let mut colors_srgb: Option<Vec<[f32; 4]>> = None;
    let mut scalars = Vec::new();
    for i in 0..mesh.num_attributes() {
        let att = mesh.attribute(i);
        let (v, c) = read(att, n);
        if c == 0 {
            continue;
        }
        match att.attribute_type() {
            GeometryAttributeType::Position => {}
            GeometryAttributeType::Normal if c == 3 => {
                // Also a point array, as in F3D, so `--scalar-coloring` and `--coloring-array=Normals` work.
                normals = Some(v.as_chunks::<3>().0.to_vec());
                scalars.push(ScalarArray {
                    name: "Normals".into(),
                    location: ScalarLocation::Point,
                    components: 3,
                    values: v,
                    units: None,
                });
            }
            GeometryAttributeType::TexCoord if c >= 2 => {
                uvs = Some(v.chunks_exact(c).map(|v| [v[0], v[1]]).collect::<Vec<_>>());
            }
            GeometryAttributeType::Color if (3..=4).contains(&c) => {
                let s = int_range(att.data_type()).unwrap_or(1.0);
                colors_srgb = Some(
                    v.chunks_exact(c)
                        .map(|v| [v[0] / s, v[1] / s, v[2] / s, if c == 4 { v[3] / s } else { 1.0 }])
                        .collect(),
                );
                scalars.push(ScalarArray {
                    name: "Colors".into(),
                    location: ScalarLocation::Point,
                    components: c as u32,
                    values: v,
                    units: None,
                });
            }
            _ => scalars.push(ScalarArray {
                name: format!("Generic#{i}"),
                location: ScalarLocation::Point,
                components: c as u32,
                values: v,
                units: None,
            }),
        }
    }

    let indices: Vec<u32> = mesh.faces().iter().flat_map(|f| f.map(|p| p.0)).collect();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("draco");
    let provenance = match forced {
        Some(h) => format!("loaded {} as Draco (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as Draco ({n} points, {} faces)", path.display(), indices.len() / 3),
    };
    if indices.is_empty() {
        let rgb = colors_srgb.map(|c| c.into_iter().map(|c| [c[0], c[1], c[2]]).collect());
        return crate::pointcloud::build_point_cloud_scene(stem, "Draco", &world, rgb, scalars, None, provenance);
    }
    if let Some(&bad_index) = indices.iter().find(|&&i| i as usize >= n) {
        return Err(LoadError::Parse(format!("{}: Draco face index {bad_index} out of range", path.display())));
    }

    // Keep precision for georeferenced meshes: positions relative to the bounding-box minimum.
    let mut lo = [f64::INFINITY; 3];
    for p in &world {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
        }
    }
    let origin = if lo.iter().any(|v| v.abs() > 1.0e4) { lo } else { [0.0; 3] };
    let positions: Vec<[f32; 3]> = world
        .iter()
        .map(|p| [(p[0] - origin[0]) as f32, (p[1] - origin[1]) as f32, (p[2] - origin[2]) as f32])
        .collect();
    let lin = |v: f32| srgb_to_linear(v.clamp(0.0, 1.0) as f64) as f32;
    let normals = normals.unwrap_or_else(|| crate::vti::compute_smooth_normals(&positions, &indices));
    let colors = colors_srgb.map(|c| c.into_iter().map(|c| [lin(c[0]), lin(c[1]), lin(c[2]), c[3]]).collect());

    let mut scene = Scene::new(stem);
    scene.meshes.push(
        MeshData {
            name: stem.into(),
            origin,
            positions,
            normals: Some(normals),
            uvs,
            colors,
            indices,
            scalars,
            ..Default::default()
        }
        .into(),
    );
    scene.instances.push(Instance {
        name: stem.into(),
        geometry: Geometry::Mesh(0),
        material: None,
        transform: glam::DMat4::IDENTITY.to_cols_array(),
        visible: true,
        source_id: 1,
    });
    scene.provenance.push(provenance);
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Option<Vec<u8>> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data/suzanne.drc");
        std::fs::read(p).ok()
    }

    /// F3D's `suzanne.drc` (EdgeBreaker mesh with normals): 7958 points, 15744 triangles, normals both as
    /// shading normals and as the point array F3D's `TestDRACOColoring` colours by.
    #[test]
    fn suzanne_decodes() {
        let Some(bytes) = fixture() else { return };
        let s = load(Path::new("suzanne.drc"), &bytes, None).unwrap();
        let m = &s.meshes[0];
        assert_eq!(m.positions.len(), 7958);
        assert_eq!(m.triangle_count(), 15744);
        assert!(m.indices.iter().all(|&i| (i as usize) < m.positions.len()));
        let n = m.normals.as_ref().unwrap();
        assert!(n.iter().all(|v| ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() - 1.0).abs() < 0.02));
        let arr = m.scalars.iter().find(|a| a.name == "Normals").unwrap();
        assert_eq!((arr.components, arr.values.len()), (3, 3 * 7958));
        assert!(m.uvs.is_none() && m.colors.is_none());
    }

    /// Truncated and corrupted streams are errors, never panics.
    #[test]
    fn broken_streams_are_errors() {
        assert!(load(Path::new("x.drc"), b"DRACO", None).is_err());
        assert!(load(Path::new("x.drc"), b"nope", None).is_err());
        let Some(bytes) = fixture() else { return };
        for cut in [8, 12, 40, bytes.len() / 3, bytes.len() / 2] {
            let _ = load(Path::new("x.drc"), &bytes[..cut], None);
        }
        let mut flipped = bytes.clone();
        for i in (16..flipped.len()).step_by(97) {
            flipped[i] ^= 0x5A;
        }
        let _ = load(Path::new("x.drc"), &flipped, None);
    }
}
