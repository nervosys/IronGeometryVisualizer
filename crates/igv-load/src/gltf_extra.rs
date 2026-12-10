//! Extract glTF 2.0 / GLB scene cameras, node transform hierarchy, and keyframe animation tracks.
//!
//! Runs alongside `iron-formats::GltfImporter` without modifying the converter: reads the glTF JSON +
//! binary buffers (GLB BIN chunk, `data:` base64 URIs, or sibling `.bin` files) with strict bounds
//! checks so hostile inputs never panic or over-allocate.

use glam::{DMat4, DQuat, DVec3};
use igv_scene::{AnimationChannel, AnimationClip, ChannelPath, Interpolation, Scene, SceneCamera, SceneNode};
use iron_formats::Format;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Component, Path};

const MAX_NODE_DEPTH: usize = 256;
const MAX_BUFFER_BYTES: usize = 256 * 1024 * 1024;
const MAX_ACCESSOR_COUNT: usize = 4_000_000;

/// Metadata captured from `iron_geom::Document::scene.nodes` while building `Scene::instances`,
/// used to align glTF node indices 1-to-1 with `Scene::instances`.
pub(crate) struct DocNodeLink {
    pub parent: Option<usize>,
    pub name: String,
    pub instances: Vec<usize>,
    pub has_children: bool,
}

/// Extract glTF/GLB cameras, node hierarchy, and animations and attach them to `scene`.
pub(crate) fn attach(format: Format, bytes: &[u8], base: &Path, doc_nodes: &[DocNodeLink], scene: &mut Scene) {
    if !matches!(format, Format::Gltf | Format::Glb) {
        return;
    }
    let Some((json_bytes, glb_bin)) = split_container(format, bytes) else {
        return;
    };
    let Ok(json) = serde_json::from_slice::<Value>(json_bytes) else {
        return;
    };
    let has_cameras = json["cameras"].as_array().is_some_and(|a| !a.is_empty());
    let has_animations = json["animations"].as_array().is_some_and(|a| !a.is_empty());
    if !has_cameras && !has_animations {
        return;
    }

    let Some(raw_nodes) = json["nodes"].as_array() else {
        return;
    };
    let roots = scene_roots(&json, raw_nodes);

    // Build SceneNode list indexed directly by glTF node index, matching converter DFS order to bind instances.
    let mut nodes: Vec<SceneNode> = raw_nodes.iter().enumerate().map(|(idx, entry)| parse_node(idx, entry)).collect();

    bind_instances_and_parents(raw_nodes, &roots, doc_nodes, &mut nodes);

    // Extract cameras and attach them to their referencing nodes.
    let mut cameras: Vec<SceneCamera> = Vec::new();
    if let Some(raw_cams) = json["cameras"].as_array() {
        for (node_idx, entry) in raw_nodes.iter().enumerate() {
            let Some(cam_def_idx) = json_usize(&entry["camera"]) else { continue };
            let Some(cam_def) = raw_cams.get(cam_def_idx) else { continue };
            if let Some(sc) = parse_camera(cam_def_idx, cam_def, Some(node_idx)) {
                let scene_cam_idx = cameras.len();
                cameras.push(sc);
                nodes[node_idx].camera = Some(scene_cam_idx);
            }
        }
        // Fallback: if a glTF defines cameras without placing them on a node, expose them at identity.
        if cameras.is_empty() {
            for (cam_def_idx, cam_def) in raw_cams.iter().enumerate() {
                if let Some(sc) = parse_camera(cam_def_idx, cam_def, None) {
                    cameras.push(sc);
                }
            }
        }
    }

    // Extract animation clips if present.
    let mut animations: Vec<AnimationClip> = Vec::new();
    if has_animations {
        let buffers = load_buffers(&json, glb_bin, base);
        if let Some(raw_anims) = json["animations"].as_array() {
            for (anim_idx, entry) in raw_anims.iter().enumerate() {
                if let Some(clip) = parse_animation(&json, &buffers, anim_idx, entry, nodes.len()) {
                    animations.push(clip);
                }
            }
        }
    }

    if cameras.is_empty() && animations.is_empty() {
        return;
    }

    scene.nodes = nodes;
    scene.cameras = cameras;
    scene.animations = animations;

    // Populate initial world transforms on cameras (and verify hierarchy) without clobbering non-animated poses.
    if !scene.cameras.is_empty() {
        update_camera_world_transforms(scene);
    }
}

fn split_container(format: Format, bytes: &[u8]) -> Option<(&[u8], Option<&[u8]>)> {
    if format == Format::Gltf {
        return Some((bytes, None));
    }
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return None;
    }
    let chunk0_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let chunk0_type = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    if chunk0_type != 0x4E4F_534A {
        return None;
    }
    let json_bytes = bytes.get(20..)?.get(..chunk0_len)?;
    let off1 = 20usize.checked_add(chunk0_len)?;
    let glb_bin = bytes.get(off1..).and_then(|rest| {
        if rest.len() < 8 {
            return None;
        }
        let len = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
        let kind = u32::from_le_bytes([rest[4], rest[5], rest[6], rest[7]]);
        if kind == 0x004E_4942 { rest.get(8..)?.get(..len) } else { None }
    });
    Some((json_bytes, glb_bin))
}

fn json_usize(v: &Value) -> Option<usize> {
    v.as_u64().and_then(|u| usize::try_from(u).ok())
}

fn scene_roots(json: &Value, nodes: &[Value]) -> Vec<usize> {
    let scenes = json["scenes"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    if scenes.is_empty() {
        let children: HashSet<usize> =
            nodes.iter().flat_map(|n| n["children"].as_array().into_iter().flatten()).filter_map(json_usize).collect();
        return (0..nodes.len()).filter(|i| !children.contains(i)).collect();
    }
    let chosen = json.get("scene").and_then(json_usize).unwrap_or(0);
    let Some(scene) = scenes.get(chosen) else {
        return Vec::new();
    };
    scene["nodes"].as_array().into_iter().flatten().filter_map(json_usize).collect()
}

fn parse_node(idx: usize, entry: &Value) -> SceneNode {
    let name = entry["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("node{idx}"));
    if let Some(arr) = entry["matrix"].as_array() {
        if arr.len() >= 16 {
            let mut cols = [0.0f64; 16];
            for (i, v) in arr.iter().take(16).enumerate() {
                cols[i] = v.as_f64().filter(|x| x.is_finite()).unwrap_or(if i % 5 == 0 { 1.0 } else { 0.0 });
            }
            let m = DMat4::from_cols_array(&cols);
            let (scale, rot, trans) = m.to_scale_rotation_translation();
            let (s, r, t) = if scale.is_finite() && rot.is_finite() && trans.is_finite() {
                (scale.to_array(), rot.to_array(), trans.to_array())
            } else {
                ([1.0; 3], [0.0, 0.0, 0.0, 1.0], [0.0; 3])
            };
            return SceneNode {
                name,
                parent: None,
                translation: t,
                rotation: r,
                scale: s,
                matrix: Some(cols),
                instances: Vec::new(),
                camera: None,
            };
        }
    }
    let read3 = |key: &str, fallback: [f64; 3]| -> [f64; 3] {
        entry[key]
            .as_array()
            .map(|a| {
                [
                    a.first().and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(fallback[0]),
                    a.get(1).and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(fallback[1]),
                    a.get(2).and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(fallback[2]),
                ]
            })
            .unwrap_or(fallback)
    };
    let rotation = entry["rotation"]
        .as_array()
        .map(|a| {
            [
                a.first().and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(0.0),
                a.get(1).and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(0.0),
                a.get(2).and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(0.0),
                a.get(3).and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(1.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    SceneNode {
        name,
        parent: None,
        translation: read3("translation", [0.0; 3]),
        rotation,
        scale: read3("scale", [1.0; 3]),
        matrix: None,
        instances: Vec::new(),
        camera: None,
    }
}

/// Mirror `iron-formats::gltf::build_nodes`'s exact pre-order DFS to connect glTF node indices
/// to their `Scene::instances` and parent indices.
fn bind_instances_and_parents(
    raw_nodes: &[Value],
    roots: &[usize],
    doc_nodes: &[DocNodeLink],
    nodes: &mut [SceneNode],
) {
    let mut visited = vec![false; raw_nodes.len()];
    // (gltf_idx, gltf_parent, doc_parent, depth)
    let mut stack: Vec<(usize, Option<usize>, Option<usize>, usize)> =
        roots.iter().rev().map(|&r| (r, None, None, 0)).collect();
    let mut cursor = 0usize;

    while let Some((g_idx, g_parent, doc_parent, depth)) = stack.pop() {
        let Some(entry) = raw_nodes.get(g_idx) else { continue };
        if visited[g_idx] || depth >= MAX_NODE_DEPTH {
            continue;
        }
        visited[g_idx] = true;
        nodes[g_idx].parent = g_parent;

        let expected_name = &nodes[g_idx].name;
        let mut matched_doc: Option<usize> = None;
        if let Some(doc_node) = doc_nodes.get(cursor) {
            if doc_node.parent == doc_parent && doc_node.name == *expected_name {
                let doc_idx = cursor;
                cursor += 1;
                nodes[g_idx].instances.extend_from_slice(&doc_node.instances);
                // Any multi-material split children emitted immediately after `doc_idx` belong to this glTF node.
                let mut split_k = 0usize;
                while let Some(child) = doc_nodes.get(cursor) {
                    if child.parent == Some(doc_idx)
                        && !child.has_children
                        && !child.instances.is_empty()
                        && child.name == format!("{expected_name}_{split_k}")
                    {
                        nodes[g_idx].instances.extend_from_slice(&child.instances);
                        cursor += 1;
                        split_k += 1;
                    } else {
                        break;
                    }
                }
                matched_doc = Some(doc_idx);
            }
        }

        let children: Vec<usize> = entry["children"].as_array().into_iter().flatten().filter_map(json_usize).collect();
        for child in children.into_iter().rev() {
            stack.push((child, Some(g_idx), matched_doc, depth + 1));
        }
    }
}

fn parse_camera(idx: usize, entry: &Value, node: Option<usize>) -> Option<SceneCamera> {
    let name = entry["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("camera{idx}"));
    match entry["type"].as_str()? {
        "perspective" => {
            let p = entry.get("perspective")?;
            let yfov = p.get("yfov")?.as_f64().filter(|v| v.is_finite() && *v > 0.0)?;
            let znear = p.get("znear").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.01);
            let zfar = p.get("zfar").and_then(Value::as_f64).filter(|v| v.is_finite() && *v > znear);
            Some(SceneCamera {
                name,
                node,
                orthographic: false,
                fov_y_deg: yfov.to_degrees().clamp(1.0, 179.0),
                ortho_height: 2.0,
                znear,
                zfar,
                world_transform: DMat4::IDENTITY.to_cols_array(),
            })
        }
        "orthographic" => {
            let o = entry.get("orthographic")?;
            let ymag = o.get("ymag")?.as_f64().filter(|v| v.is_finite() && *v > 0.0)?;
            let znear = o.get("znear").and_then(Value::as_f64).filter(|v| v.is_finite()).unwrap_or(0.01);
            let zfar = o.get("zfar").and_then(Value::as_f64).filter(|v| v.is_finite());
            Some(SceneCamera {
                name,
                node,
                orthographic: true,
                fov_y_deg: 45.0,
                ortho_height: 2.0 * ymag,
                znear,
                zfar,
                world_transform: DMat4::IDENTITY.to_cols_array(),
            })
        }
        _ => None,
    }
}

fn update_camera_world_transforms(scene: &mut Scene) {
    let n = scene.nodes.len();
    let locals: Vec<DMat4> = scene
        .nodes
        .iter()
        .map(|node| {
            if let Some(m) = node.matrix {
                DMat4::from_cols_array(&m)
            } else {
                let q = DQuat::from_xyzw(node.rotation[0], node.rotation[1], node.rotation[2], node.rotation[3]);
                let q = if q.length_squared() > 0.0 { q.normalize() } else { DQuat::IDENTITY };
                DMat4::from_scale_rotation_translation(DVec3::from(node.scale), q, DVec3::from(node.translation))
            }
        })
        .collect();
    let mut worlds: Vec<Option<DMat4>> = vec![None; n];
    for i in 0..n {
        if worlds[i].is_some() {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = Some(i);
        while let Some(idx) = cur {
            if worlds[idx].is_some() || chain.contains(&idx) || chain.len() > MAX_NODE_DEPTH {
                break;
            }
            chain.push(idx);
            cur = scene.nodes[idx].parent.filter(|&p| p < n);
        }
        let mut acc = cur.and_then(|p| worlds[p]).unwrap_or(DMat4::IDENTITY);
        for &idx in chain.iter().rev() {
            acc *= locals[idx];
            worlds[idx] = Some(acc);
        }
    }
    for (node, world) in scene.nodes.iter().zip(worlds.iter()) {
        if let Some(ci) = node.camera {
            if let Some(cam) = scene.cameras.get_mut(ci) {
                cam.world_transform = world.unwrap_or(DMat4::IDENTITY).to_cols_array();
            }
        }
    }
}

fn load_buffers(json: &Value, glb_bin: Option<&[u8]>, base: &Path) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for (idx, entry) in json["buffers"].as_array().into_iter().flatten().enumerate() {
        let data = match entry["uri"].as_str() {
            None => {
                if idx == 0 {
                    glb_bin.map(|b| b.to_vec()).unwrap_or_default()
                } else {
                    Vec::new()
                }
            }
            Some(uri) if uri.starts_with("data:") => decode_data_uri(uri).unwrap_or_default(),
            Some(uri) => {
                let p = Path::new(uri);
                let safe = p.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
                if safe {
                    let full = base.join(p);
                    match std::fs::metadata(&full) {
                        Ok(m) if (m.len() as usize) <= MAX_BUFFER_BYTES => std::fs::read(&full).unwrap_or_default(),
                        _ => Vec::new(),
                    }
                } else {
                    Vec::new()
                }
            }
        };
        out.push(data);
    }
    out
}

fn decode_data_uri(uri: &str) -> Option<Vec<u8>> {
    let (header, body) = uri.split_once(',')?;
    if !header.contains(";base64") {
        return None;
    }
    if body.len() > MAX_BUFFER_BYTES * 2 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for b in body.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

fn read_accessor_f64(
    json: &Value,
    buffers: &[Vec<u8>],
    accessor_idx: usize,
    expected_width: usize,
) -> Option<Vec<f64>> {
    let acc = json["accessors"].as_array()?.get(accessor_idx)?;
    let count = json_usize(&acc["count"])?;
    if count == 0 || count > MAX_ACCESSOR_COUNT {
        return None;
    }
    let width = match acc["type"].as_str()? {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        _ => return None,
    };
    if width != expected_width {
        return None;
    }
    let comp_type = acc["componentType"].as_u64()?;
    let comp_size: usize = match comp_type {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => return None,
    };
    let normalized = acc["normalized"].as_bool().unwrap_or(false);
    let elem_bytes = width.checked_mul(comp_size)?;
    let total_vals = count.checked_mul(width)?;

    // Support sparse/zero-initialized accessors gracefully when bufferView is omitted.
    let Some(bv_idx) = json_usize(&acc["bufferView"]) else {
        return Some(vec![0.0; total_vals]);
    };
    let bv = json["bufferViews"].as_array()?.get(bv_idx)?;
    let buf_idx = json_usize(&bv["buffer"])?;
    let buf = buffers.get(buf_idx)?;
    let bv_offset = json_usize(&bv["byteOffset"]).unwrap_or(0);
    let bv_len = json_usize(&bv["byteLength"])?;
    let view = buf.get(bv_offset..)?.get(..bv_len)?;

    let acc_offset = json_usize(&acc["byteOffset"]).unwrap_or(0);
    let stride = json_usize(&bv["byteStride"]).unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return None;
    }
    let last_end = acc_offset.checked_add((count - 1).checked_mul(stride)?)?.checked_add(elem_bytes)?;
    if last_end > view.len() {
        return None;
    }

    let mut out = Vec::new();
    out.try_reserve_exact(total_vals).ok()?;
    for i in 0..count {
        let base = acc_offset + i * stride;
        for c in 0..width {
            let s = &view[base + c * comp_size..base + (c + 1) * comp_size];
            let v = match comp_type {
                5120 => {
                    let raw = (s[0] as i8) as f64;
                    if normalized { (raw / 127.0).max(-1.0) } else { raw }
                }
                5121 => {
                    let raw = f64::from(s[0]);
                    if normalized { raw / 255.0 } else { raw }
                }
                5122 => {
                    let raw = f64::from(i16::from_le_bytes([s[0], s[1]]));
                    if normalized { (raw / 32767.0).max(-1.0) } else { raw }
                }
                5123 => {
                    let raw = f64::from(u16::from_le_bytes([s[0], s[1]]));
                    if normalized { raw / 65535.0 } else { raw }
                }
                5125 => f64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                5126 => f64::from(f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
                _ => return None,
            };
            if !v.is_finite() {
                return None;
            }
            out.push(v);
        }
    }
    Some(out)
}

fn parse_animation(
    json: &Value,
    buffers: &[Vec<u8>],
    anim_idx: usize,
    entry: &Value,
    node_count: usize,
) -> Option<AnimationClip> {
    let samplers = entry["samplers"].as_array()?;
    let raw_channels = entry["channels"].as_array()?;
    let mut channels = Vec::new();
    let mut duration = 0.0f64;

    for ch in raw_channels {
        let Some(sampler_idx) = json_usize(&ch["sampler"]) else { continue };
        let Some(sampler) = samplers.get(sampler_idx) else { continue };
        let target = &ch["target"];
        let Some(node_idx) = json_usize(&target["node"]).filter(|&n| n < node_count) else { continue };
        let path = match target["path"].as_str() {
            Some("translation") => ChannelPath::Translation,
            Some("rotation") => ChannelPath::Rotation,
            Some("scale") => ChannelPath::Scale,
            _ => continue, // `weights` morph targets not yet in Scene
        };
        let interpolation = match sampler["interpolation"].as_str().unwrap_or("LINEAR") {
            "STEP" => Interpolation::Step,
            "LINEAR" => Interpolation::Linear,
            "CUBICSPLINE" => Interpolation::CubicSpline,
            _ => continue,
        };
        let Some(input_idx) = json_usize(&sampler["input"]) else { continue };
        let Some(output_idx) = json_usize(&sampler["output"]) else { continue };
        let Some(times) = read_accessor_f64(json, buffers, input_idx, 1) else { continue };
        let Some(values) = read_accessor_f64(json, buffers, output_idx, path.width()) else { continue };

        let expected_vals = times
            .len()
            .checked_mul(path.width())?
            .checked_mul(if interpolation == Interpolation::CubicSpline { 3 } else { 1 })?;
        if values.len() < expected_vals || !times.windows(2).all(|w| w[1] >= w[0]) {
            continue;
        }
        if let Some(&last) = times.last() {
            duration = duration.max(last);
        }
        channels.push(AnimationChannel { node: node_idx, path, interpolation, times, values });
    }

    if channels.is_empty() {
        return None;
    }
    let name = entry["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("animation_{anim_idx}"));
    Some(AnimationClip { name, channels, duration })
}
