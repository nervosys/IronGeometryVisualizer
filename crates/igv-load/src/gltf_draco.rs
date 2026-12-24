//! glTF `KHR_draco_mesh_compression`: decode Draco-compressed primitives into plain accessors before the converter
//! reads the file, so the converter needs no Draco support.
//!
//! The result is always a GLB held in memory. Decoded data is appended to its BIN chunk (a `.gltf` gets a new
//! buffer 0 for it, and its own buffers move up one index); every other buffer and image keeps its URI, so
//! sidecar files still resolve beside the original file. No base64 round trip.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use draco_core::Mesh;
use igc_formats::Format;
use serde_json::{Map, Value, json};

const EXT: &str = "KHR_draco_mesh_compression";

/// Components per element for a glTF accessor `type`.
fn type_components(t: &str) -> Option<usize> {
    Some(match t {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => return None,
    })
}

/// Append `v` to `out` as glTF component type `ct`.
fn push_component(out: &mut Vec<u8>, ct: u64, v: f32) -> Result<(), String> {
    match ct {
        5120 => out.push(v.round() as i8 as u8),
        5121 => out.push(v.round() as u8),
        5122 => out.extend_from_slice(&(v.round() as i16).to_le_bytes()),
        5123 => out.extend_from_slice(&(v.round() as u16).to_le_bytes()),
        5125 => out.extend_from_slice(&(v.round() as u32).to_le_bytes()),
        5126 => out.extend_from_slice(&v.to_le_bytes()),
        _ => return Err(format!("unknown accessor componentType {ct}")),
    }
    Ok(())
}

fn pad4(v: &mut Vec<u8>, fill: u8) {
    while !v.len().is_multiple_of(4) {
        v.push(fill);
    }
}

/// Append `data` as a new bufferView on buffer 0 and point accessor `acc` at it.
fn add_view(json: &mut Value, bin: &mut Vec<u8>, data: &[u8], acc: usize, count: usize) {
    pad4(bin, 0);
    let views = json["bufferViews"].as_array_mut().expect("bufferViews checked");
    views.push(json!({ "buffer": 0, "byteOffset": bin.len(), "byteLength": data.len() }));
    let view = views.len() - 1;
    bin.extend_from_slice(data);
    let a = &mut json["accessors"][acc];
    a["bufferView"] = json!(view);
    a["count"] = json!(count);
    if let Some(o) = a.as_object_mut() {
        o.remove("byteOffset");
    }
}

/// If `bytes` (a glTF or GLB) uses `KHR_draco_mesh_compression`, return an equivalent GLB with every Draco
/// primitive decoded, and how many primitives were decoded. `Ok(None)` when the file does not use it.
pub(crate) fn rewrite(format: Format, bytes: &[u8], base: &Path) -> Result<Option<(Vec<u8>, usize)>, String> {
    let Some((json_bytes, glb_bin)) = crate::gltf_extra::split_container(format, bytes) else {
        return Ok(None);
    };
    if !json_bytes.windows(EXT.len()).any(|w| w == EXT.as_bytes()) {
        return Ok(None);
    }
    let mut json: Value = serde_json::from_slice(json_bytes).map_err(|e| format!("glTF JSON: {e}"))?;
    let listed = |j: &Value, k: &str| j[k].as_array().is_some_and(|a| a.iter().any(|e| e == EXT));
    if !listed(&json, "extensionsUsed") && !listed(&json, "extensionsRequired") {
        return Ok(None);
    }
    let buffers = crate::gltf_extra::load_buffers(&json, glb_bin, base);

    // 1. Decode each distinct Draco bufferView once.
    struct Job {
        mesh: usize,
        prim: usize,
        decoded: usize,
        attributes: Vec<(String, u32)>,
    }
    let mut decoded: Vec<Mesh> = Vec::new();
    let mut by_view: HashMap<usize, usize> = HashMap::new();
    let mut jobs = Vec::new();
    for (mi, m) in json["meshes"].as_array().into_iter().flatten().enumerate() {
        for (pi, p) in m["primitives"].as_array().into_iter().flatten().enumerate() {
            let ext = &p["extensions"][EXT];
            if ext.is_null() {
                continue;
            }
            let bv = ext["bufferView"].as_u64().ok_or("Draco primitive without a bufferView")? as usize;
            let attributes = ext["attributes"]
                .as_object()
                .ok_or("Draco primitive without attributes")?
                .iter()
                .map(|(k, v)| Ok((k.clone(), v.as_u64().ok_or("Draco attribute id is not a number")? as u32)))
                .collect::<Result<Vec<_>, String>>()?;
            let d = match by_view.get(&bv) {
                Some(&d) => d,
                None => {
                    let view = &json["bufferViews"][bv];
                    let buf = view["buffer"].as_u64().ok_or("Draco bufferView without a buffer")? as usize;
                    let off = view["byteOffset"].as_u64().unwrap_or(0) as usize;
                    let len = view["byteLength"].as_u64().ok_or("Draco bufferView without a byteLength")? as usize;
                    let data = buffers
                        .get(buf)
                        .and_then(|b| b.get(off..off.checked_add(len)?))
                        .ok_or_else(|| format!("Draco bufferView {bv} is outside buffer {buf}"))?;
                    decoded.push(crate::drc::decode(data)?);
                    by_view.insert(bv, decoded.len() - 1);
                    decoded.len() - 1
                }
            };
            jobs.push(Job { mesh: mi, prim: pi, decoded: d, attributes });
        }
    }
    if jobs.is_empty() {
        return Ok(None);
    }

    // 2. A .gltf gets a new buffer 0 (the BIN chunk); its own buffers move up one.
    let mut bin = glb_bin.map(<[u8]>::to_vec).unwrap_or_default();
    if format == Format::Gltf {
        for v in json["bufferViews"].as_array_mut().into_iter().flatten() {
            if let Some(b) = v["buffer"].as_u64() {
                v["buffer"] = json!(b + 1);
            }
        }
        match json["buffers"].as_array_mut() {
            Some(b) => b.insert(0, json!({ "byteLength": 0 })),
            None => json["buffers"] = json!([{ "byteLength": 0 }]),
        }
    }
    if !json["bufferViews"].is_array() {
        json["bufferViews"] = json!([]);
    }

    // 3. Write the decoded attributes and indices into the accessors the primitive already names.
    let mut done: HashSet<usize> = HashSet::new();
    for job in &jobs {
        let mesh = &decoded[job.decoded];
        let n = mesh.num_points();
        let prim = json["meshes"][job.mesh]["primitives"][job.prim].clone();
        for (semantic, uid) in &job.attributes {
            let Some(acc) = prim["attributes"][semantic].as_u64().map(|a| a as usize) else { continue };
            if !done.insert(acc) {
                continue;
            }
            let att = mesh
                .attribute_by_unique_id(*uid)
                .ok_or_else(|| format!("Draco stream has no attribute {uid} for {semantic}"))?;
            let a = &json["accessors"][acc];
            let comps = a["type"].as_str().and_then(type_components).ok_or("accessor without a valid type")?;
            let ct = a["componentType"].as_u64().ok_or("accessor without a componentType")?;
            let vals = att.read_f32s(n, comps);
            let mut data = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                push_component(&mut data, ct, v)?;
            }
            add_view(&mut json, &mut bin, &data, acc, n);
        }
        if let Some(acc) = prim["indices"].as_u64().map(|a| a as usize)
            && done.insert(acc)
        {
            let faces = mesh.faces();
            let mut data = Vec::with_capacity(faces.len() * 12);
            for f in faces {
                for p in f {
                    data.extend_from_slice(&p.0.to_le_bytes());
                }
            }
            json["accessors"][acc]["componentType"] = json!(5125);
            add_view(&mut json, &mut bin, &data, acc, faces.len() * 3);
        }
        let p = &mut json["meshes"][job.mesh]["primitives"][job.prim];
        if let Some(exts) = p["extensions"].as_object_mut() {
            exts.remove(EXT);
            if exts.is_empty() {
                p.as_object_mut().map(|o| o.remove("extensions"));
            }
        }
    }

    // 4. The file no longer uses the extension.
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(list) = json[key].as_array_mut() {
            list.retain(|e| e != EXT);
            if list.is_empty() {
                json.as_object_mut().map(|o| o.remove(key));
            }
        }
    }
    pad4(&mut bin, 0);
    json["buffers"][0]["byteLength"] = json!(bin.len());
    if let Some(b) = json["buffers"][0].as_object_mut() {
        b.remove("uri");
    }

    // 5. Write the GLB: header, JSON chunk (space-padded), BIN chunk (zero-padded).
    let mut js = serde_json::to_vec(&Value::Object(json.as_object().cloned().unwrap_or_else(Map::new)))
        .map_err(|e| e.to_string())?;
    pad4(&mut js, b' ');
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let total32 = u32::try_from(total).map_err(|_| "decoded glTF is larger than 4 GiB".to_string())?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total32.to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    Ok(Some((out, jobs.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data")
    }

    /// Check a rewritten box: 24 vertices, 12 triangles, no extension left, BIN length as declared.
    fn check_box(out: &[u8], name: &str) -> Value {
        let (js, bin) = crate::gltf_extra::split_container(Format::Glb, out).unwrap();
        let j: Value = serde_json::from_slice(js).unwrap();
        assert!(!String::from_utf8_lossy(js).contains(EXT), "{name}");
        let p = &j["meshes"][0]["primitives"][0];
        let pos = &j["accessors"][p["attributes"]["POSITION"].as_u64().unwrap() as usize];
        let idx = &j["accessors"][p["indices"].as_u64().unwrap() as usize];
        assert_eq!((pos["count"].as_u64(), idx["count"].as_u64()), (Some(24), Some(36)), "{name}");
        assert_eq!(bin.unwrap().len(), j["buffers"][0]["byteLength"].as_u64().unwrap() as usize);
        j
    }

    /// F3D's Draco box, as its GLB and as a `.gltf` with sidecar buffers, rewrites to a plain GLB.
    #[test]
    fn draco_box_rewrites_to_plain_gltf() {
        let Ok(glb) = std::fs::read(data().join("Box_draco.glb")) else { return };
        let (out, n) = rewrite(Format::Glb, &glb, &data()).unwrap().expect("uses Draco");
        assert_eq!(n, 1);
        check_box(&out, "glb");

        // The same file as .gltf: its BIN chunk in a sidecar, plus an unused second buffer, to check that the
        // existing buffers move up one index behind the new BIN chunk.
        let (js, bin) = crate::gltf_extra::split_container(Format::Glb, &glb).unwrap();
        let mut j: Value = serde_json::from_slice(js).unwrap();
        j["buffers"][0]["uri"] = json!("box.bin");
        j["buffers"].as_array_mut().unwrap().push(json!({ "byteLength": 4, "uri": "data:;base64,AAAAAA==" }));
        let dir = std::env::temp_dir().join(format!("igv-gltf-draco-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("box.bin"), bin.unwrap()).unwrap();
        let gltf = serde_json::to_vec(&j).unwrap();
        let (out, n) = rewrite(Format::Gltf, &gltf, &dir).unwrap().expect("uses Draco");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(n, 1);
        let j2 = check_box(&out, "gltf");
        assert_eq!(j2["buffers"][1]["uri"], json!("box.bin"));
        assert_eq!(j2["buffers"].as_array().unwrap().len(), 3);
        let old_views = j["bufferViews"].as_array().unwrap().len();
        assert!(j2["bufferViews"].as_array().unwrap()[..old_views].iter().all(|v| v["buffer"] == json!(1)));
    }

    /// Files without the extension are left alone, and a corrupt Draco payload is an error, not a panic.
    #[test]
    fn plain_and_broken_files() {
        let plain = br#"{"asset":{"version":"2.0"},"meshes":[]}"#;
        assert!(rewrite(Format::Gltf, plain, Path::new(".")).unwrap().is_none());
        let broken = format!(
            r#"{{"asset":{{"version":"2.0"}},"extensionsUsed":["{EXT}"],"extensionsRequired":["{EXT}"],
            "buffers":[{{"byteLength":8,"uri":"data:application/octet-stream;base64,RFJBQ08CAgE="}}],
            "bufferViews":[{{"buffer":0,"byteLength":8}}],
            "accessors":[{{"componentType":5126,"count":3,"type":"VEC3"}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},
            "extensions":{{"{EXT}":{{"bufferView":0,"attributes":{{"POSITION":0}}}}}}}}]}}]}}"#
        );
        assert!(rewrite(Format::Gltf, broken.as_bytes(), Path::new(".")).is_err());
        let outside = broken.replace(r#""byteLength":8}"#, r#""byteLength":800}"#);
        assert!(rewrite(Format::Gltf, outside.as_bytes(), Path::new(".")).is_err());
    }
}
