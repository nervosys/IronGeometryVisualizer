//! Extraction of Physicality provenance metadata and caveat banners from exported VTU and glTF/GLB files
//! (`physicality-viz-core::export::{export_vtu, export_gltf}`).

use igv_scene::Scene;
use iron_formats::Format;
use serde_json::Value;
use std::sync::Arc;

#[derive(Debug, Default)]
pub(crate) struct PhysicalityProvenance {
    fields: Vec<FieldProv>,
    caveats: Vec<String>,
    generator: Option<String>,
}

#[derive(Debug)]
struct FieldProv {
    name: String,
    units: Option<String>,
    source: Option<String>,
    status: Option<String>,
    gradient: Option<String>,
    caveat: Option<String>,
    range: Option<[f64; 2]>,
}

impl PhysicalityProvenance {
    fn is_empty(&self) -> bool {
        self.fields.is_empty() && self.caveats.is_empty() && self.generator.is_none()
    }

    pub(crate) fn apply(self, scene: &mut Scene) {
        if self.is_empty() {
            return;
        }
        scene.metadata.insert("source".into(), "physicality-viz-core".into());
        if let Some(g) = self.generator {
            scene.metadata.insert("generator".into(), g);
        }
        for f in &self.fields {
            let k = |s: &str| format!("field.{}.{s}", f.name);
            if let Some(st) = &f.status {
                scene.metadata.insert(k("status"), normalize_status(st).into());
            }
            if let Some(u) = &f.units {
                scene.metadata.insert(k("units"), u.clone());
                for m in &mut scene.meshes {
                    if m.scalars.iter().any(|s| s.name == f.name && s.units.is_none()) {
                        let md = Arc::make_mut(m);
                        for s in &mut md.scalars {
                            if s.name == f.name && s.units.is_none() {
                                s.units = Some(u.clone());
                            }
                        }
                    }
                }
                for v in &mut scene.volumes {
                    if v.scalars.iter().any(|s| s.name == f.name && s.units.is_none()) {
                        let vd = Arc::make_mut(v);
                        for s in &mut vd.scalars {
                            if s.name == f.name && s.units.is_none() {
                                s.units = Some(u.clone());
                            }
                        }
                    }
                }
            }
            if let Some(src) = &f.source {
                scene.metadata.insert(k("source"), src.clone());
            }
            if let Some(g) = &f.gradient {
                scene.metadata.insert(k("gradient"), g.clone());
            }
            if let Some(r) = f.range {
                scene.metadata.insert(k("range"), format!("{},{}", r[0], r[1]));
            }
            if let Some(c) = &f.caveat {
                scene.metadata.insert(k("caveat"), c.clone());
            }
            let st = f.status.as_deref().map(normalize_status).unwrap_or("unknown");
            let un = f.units.as_deref().unwrap_or("unknown");
            let sr = f.source.as_deref().unwrap_or("unknown");
            scene
                .provenance
                .push(format!("physicality field '{}' (units={}, status={}, source={})", f.name, un, st, sr));
        }
        for c in self.caveats {
            // Attach caveats to matching fields when not already set (VTU carries caveats in FieldData).
            for f in &self.fields {
                let k = format!("field.{}.caveat", f.name);
                if !scene.metadata.contains_key(&k) && caveat_mentions_field(&c, &f.name) {
                    scene.metadata.insert(k, c.clone());
                }
            }
            if !scene.banners.contains(&c) {
                scene.banners.push(c.clone());
            }
            scene.provenance.push(format!("physicality caveat: {c}"));
        }
    }
}

fn normalize_status(s: &str) -> &str {
    match s {
        "NoProvenance" | "no_provenance" => "no_provenance",
        "Certified" | "certified" => "certified",
        "Sampled" | "sampled" => "sampled",
        "MeshDependent" | "mesh_dependent" => "mesh_dependent",
        "Singular" | "singular" => "singular",
        "Predicted" | "predicted" => "predicted",
        other => other,
    }
}

fn caveat_mentions_field(caveat: &str, field: &str) -> bool {
    caveat.contains(&format!("[{field} ")) || caveat.ends_with(&format!("[{field}]"))
}

/// Fast-path scan for Physicality provenance in VTU and glTF/GLB inputs.
pub(crate) fn extract(format: Format, bytes: &[u8]) -> PhysicalityProvenance {
    match format {
        Format::VtkUnstructured => extract_vtu(bytes),
        Format::Gltf => extract_gltf_json(bytes),
        Format::Glb => extract_glb(bytes),
        _ => PhysicalityProvenance::default(),
    }
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn extract_vtu(bytes: &[u8]) -> PhysicalityProvenance {
    let mut out = PhysicalityProvenance::default();
    if !contains_bytes(bytes, b"provenance_caveats") && !contains_bytes(bytes, b"status=") {
        return out;
    }
    // Truncate before any <AppendedData> binary block so roxmltree sees valid UTF-8 XML.
    let xml_end = bytes.windows(b"<AppendedData".len()).position(|w| w == b"<AppendedData").unwrap_or(bytes.len());
    let Ok(text) = std::str::from_utf8(&bytes[..xml_end]) else {
        return out;
    };
    let doc = match roxmltree::Document::parse(text) {
        Ok(d) => d,
        Err(_) => return out,
    };
    for node in doc.descendants().filter(|n| n.is_element() && n.tag_name().name() == "DataArray") {
        let Some(name) = node.attribute("Name") else {
            continue;
        };
        if name == "provenance_caveats" {
            if let Some(body) = node.text() {
                for line in body.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    out.caveats.push(line.to_string());
                }
            }
            continue;
        }
        let units = node.attribute("units").map(str::to_string);
        let source = node.attribute("source").map(str::to_string);
        let status = node.attribute("status").map(str::to_string);
        let gradient = node.attribute("gradient").map(str::to_string);
        if units.is_some() || source.is_some() || status.is_some() || gradient.is_some() {
            out.fields.push(FieldProv {
                name: name.to_string(),
                units,
                source,
                status,
                gradient,
                caveat: None,
                range: None,
            });
        }
    }
    out
}

fn extract_glb(bytes: &[u8]) -> PhysicalityProvenance {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return PhysicalityProvenance::default();
    }
    let chunk_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let chunk_type = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    if chunk_type != 0x4E4F_534A {
        return PhysicalityProvenance::default();
    }
    let Some(json_bytes) = bytes.get(20..).and_then(|rest| rest.get(..chunk_len)) else {
        return PhysicalityProvenance::default();
    };
    extract_gltf_json(json_bytes)
}

fn extract_gltf_json(bytes: &[u8]) -> PhysicalityProvenance {
    let mut out = PhysicalityProvenance::default();
    if !contains_bytes(bytes, b"physicality") {
        return out;
    }
    let Ok(doc) = serde_json::from_slice::<Value>(bytes) else {
        return out;
    };
    if let Some(g) = doc.pointer("/asset/generator").and_then(Value::as_str) {
        if g.to_ascii_lowercase().contains("physicality") {
            out.generator = Some(g.to_string());
        }
    }
    let Some(meshes) = doc.get("meshes").and_then(Value::as_array) else {
        return out;
    };
    for mesh in meshes {
        let Some(prims) = mesh.get("primitives").and_then(Value::as_array) else {
            continue;
        };
        for prim in prims {
            let Some(phys) = prim.pointer("/extras/physicality").and_then(Value::as_object) else {
                continue;
            };
            let name = phys.get("name").and_then(Value::as_str).unwrap_or("field").to_string();
            let units = phys.get("units").and_then(Value::as_str).map(str::to_string);
            let source = phys.get("source").and_then(Value::as_str).map(str::to_string);
            let status = phys.get("status").and_then(Value::as_str).map(str::to_string);
            let gradient = phys.get("gradient").and_then(Value::as_str).map(str::to_string);
            let caveat = phys.get("caveat").and_then(Value::as_str).map(str::to_string);
            let range = phys
                .get("range")
                .and_then(Value::as_array)
                .and_then(|a| Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?]));
            if let Some(c) = &caveat {
                out.caveats.push(c.clone());
            }
            out.fields.push(FieldProv { name, units, source, status, gradient, caveat, range });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_vtu_and_gltf_physicality_provenance() {
        let vtu = br#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="1.0">
  <UnstructuredGrid>
    <FieldData>
      <DataArray type="String" Name="provenance_caveats" NumberOfTuples="1" format="ascii">
        MESH-DEPENDENT: refine the mesh [stress from dgk:fea]
      </DataArray>
    </FieldData>
    <Piece NumberOfPoints="3" NumberOfCells="1">
      <PointData>
        <DataArray type="Float64" Name="stress" NumberOfComponents="1" format="ascii" units="Pa" source="dgk:fea" status="mesh_dependent" gradient="exact">
          1 2 3
        </DataArray>
      </PointData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>"#;
        let mut s = Scene::new("vtu");
        extract(Format::VtkUnstructured, vtu).apply(&mut s);
        assert_eq!(s.metadata["source"], "physicality-viz-core");
        assert_eq!(s.metadata["field.stress.status"], "mesh_dependent");
        assert_eq!(s.metadata["field.stress.units"], "Pa");
        assert_eq!(s.metadata["field.stress.source"], "dgk:fea");
        assert_eq!(s.metadata["field.stress.gradient"], "exact");
        assert!(s.metadata["field.stress.caveat"].starts_with("MESH-DEPENDENT"));
        assert_eq!(s.banners.len(), 1);

        let gltf = br#"{
          "asset": { "version": "2.0", "generator": "physicality-viz-core export" },
          "meshes": [{ "primitives": [{ "extras": { "physicality": {
            "name": "temp", "units": "K", "source": "surrogate",
            "status": "predicted", "gradient": "none",
            "caveat": "PREDICTED: model output [temp from surrogate]",
            "range": [300.0, 400.0]
          } } }] }]
        }"#;
        let mut sg = Scene::new("gltf");
        extract(Format::Gltf, gltf).apply(&mut sg);
        assert_eq!(sg.metadata["field.temp.status"], "predicted");
        assert_eq!(sg.metadata["field.temp.units"], "K");
        assert_eq!(sg.metadata["field.temp.range"], "300,400");
        assert_eq!(sg.banners, vec!["PREDICTED: model output [temp from surrogate]"]);
    }
}
