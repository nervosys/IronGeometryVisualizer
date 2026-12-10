//! Extract glTF 2.0 / GLB scene cameras, node transform hierarchy, keyframe animations, morph targets, and skins.
//!
//! Runs alongside `iron-formats::GltfImporter` without modifying the converter: reads the glTF JSON +
//! binary buffers (GLB BIN chunk, `data:` base64 URIs, or sibling `.bin` files) with strict bounds
//! checks so hostile inputs never panic or over-allocate.

use glam::{DMat4, DQuat, DVec3};
use igv_scene::{
    AnimationChannel, AnimationClip, ChannelPath, Geometry, Interpolation, MorphBinding, MorphTarget, Scene,
    SceneCamera, SceneNode, SkinBinding,
};
use iron_formats::Format;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Component, Path};
use std::sync::Arc;

const MAX_NODE_DEPTH: usize = 1024;
const MAX_BUFFER_BYTES: usize = 256 * 1024 * 1024;
const MAX_ACCESSOR_COUNT: usize = 4_000_000;
const MAX_SKIN_JOINTS: usize = 4096;
const MAX_MORPH_TARGETS: usize = 256;

/// Metadata captured from `iron_geom::Document::scene.nodes` while building `Scene::instances`,
/// used to align glTF node indices 1-to-1 with `Scene::instances`.
pub(crate) struct DocNodeLink {
    pub parent: Option<usize>,
    pub name: String,
    pub instances: Vec<usize>,
    pub has_children: bool,
}

/// Fast pre-check so `mesh::convert_mesh` preserves vertex identity on unindexed skinned/morphed glTF primitives.
pub(crate) fn has_deformers(format: Format, bytes: &[u8]) -> bool {
    if !matches!(format, Format::Gltf | Format::Glb) {
        return false;
    }
    let Some((json_bytes, _)) = split_container(format, bytes) else {
        return false;
    };
    let Ok(json) = serde_json::from_slice::<Value>(json_bytes) else {
        return false;
    };
    json_has_skins(&json) || json_has_morphs(&json)
}

fn json_has_skins(json: &Value) -> bool {
    json["skins"].as_array().is_some_and(|a| !a.is_empty())
}

fn json_has_morphs(json: &Value) -> bool {
    json["meshes"].as_array().is_some_and(|ms| {
        ms.iter().any(|m| {
            m["primitives"]
                .as_array()
                .is_some_and(|ps| ps.iter().any(|p| p["targets"].as_array().is_some_and(|t| !t.is_empty())))
        })
    })
}

/// Extract glTF/GLB cameras, node hierarchy, animations, morph targets, and skins and attach them to `scene`.
pub(crate) fn attach(
    format: Format,
    bytes: &[u8],
    base: &Path,
    doc_nodes: &[DocNodeLink],
    mesh_remaps: &[Option<Vec<u32>>],
    scene: &mut Scene,
) {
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
    let has_skins = json_has_skins(&json);
    let has_morphs = json_has_morphs(&json);
    if !has_cameras && !has_animations && !has_skins && !has_morphs {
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

    let buffers =
        if has_animations || has_skins || has_morphs { load_buffers(&json, glb_bin, base) } else { Vec::new() };

    // Extract animation clips (TRS + morph weights) if present.
    let mut animations: Vec<AnimationClip> = Vec::new();
    if has_animations {
        if let Some(raw_anims) = json["animations"].as_array() {
            for (anim_idx, entry) in raw_anims.iter().enumerate() {
                if let Some(clip) = parse_animation(&json, &buffers, anim_idx, entry, nodes.len()) {
                    animations.push(clip);
                }
            }
        }
    }

    // Extract morph targets and skins if present.
    let mut morphs = Vec::new();
    let mut skins = Vec::new();
    if has_skins || has_morphs {
        let mut remaps = mesh_remaps.to_vec();
        extract_morphs_and_skins(&json, &buffers, raw_nodes, &nodes, &mut remaps, scene, &mut morphs, &mut skins);
    }

    if cameras.is_empty() && animations.is_empty() && skins.is_empty() && morphs.is_empty() {
        return;
    }

    scene.nodes = nodes;
    scene.cameras = cameras;
    scene.animations = animations;
    scene.skins = skins;
    scene.morphs = morphs;

    if !scene.skins.is_empty() || !scene.morphs.is_empty() {
        // Apply rest pose (default morph weights, rest-pose skeletal skinning, and node/camera world transforms).
        scene.evaluate_animation(&[], 0.0);
    } else if !scene.cameras.is_empty() {
        // Populate initial world transforms on cameras without clobbering non-animated poses.
        update_camera_world_transforms(scene);
    }
}

/// Mirror `iron-formats::gltf::shares_vertices` so we know when multiple primitives merged into one vertex set.
fn shares_vertices(list: &[Value]) -> bool {
    list.len() > 1
        && json_usize(&list[0]["attributes"]["POSITION"]).is_some()
        && list.iter().all(|p| {
            matches!(p["mode"].as_u64().unwrap_or(4), 4..=6)
                && p["attributes"] == list[0]["attributes"]
                && p["targets"].as_array().is_none_or(Vec::is_empty)
        })
}

#[allow(clippy::too_many_arguments)]
fn extract_morphs_and_skins(
    json: &Value,
    buffers: &[Vec<u8>],
    raw_nodes: &[Value],
    nodes: &[SceneNode],
    mesh_remaps: &mut Vec<Option<Vec<u32>>>,
    scene: &mut Scene,
    morphs_out: &mut Vec<MorphBinding>,
    skins_out: &mut Vec<SkinBinding>,
) {
    let Some(raw_meshes) = json["meshes"].as_array() else { return };
    let raw_skins = json["skins"].as_array().map(Vec::as_slice).unwrap_or(&[]);

    // Count how many instances share each `Scene::meshes[m]` so deforming one instance never aliases another.
    let mut mesh_refs = vec![0usize; scene.meshes.len()];
    for inst in &scene.instances {
        if let Geometry::Mesh(m) = inst.geometry {
            if let Some(slot) = mesh_refs.get_mut(m) {
                *slot += 1;
            }
        }
    }

    for (node_idx, entry) in raw_nodes.iter().enumerate() {
        let Some(mesh_def_idx) = json_usize(&entry["mesh"]) else { continue };
        let Some(mesh_def) = raw_meshes.get(mesh_def_idx) else { continue };
        let prims = mesh_def["primitives"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        if prims.is_empty() {
            continue;
        }
        let skin_def = json_usize(&entry["skin"]).and_then(|s| raw_skins.get(s));
        let has_any_targets = prims.iter().any(|p| p["targets"].as_array().is_some_and(|t| !t.is_empty()));
        if skin_def.is_none() && !has_any_targets {
            continue;
        }

        let mesh_insts: Vec<usize> = nodes[node_idx]
            .instances
            .iter()
            .copied()
            .filter(|&ii| matches!(scene.instances.get(ii).map(|i| i.geometry), Some(Geometry::Mesh(_))))
            .collect();
        if mesh_insts.is_empty() {
            continue;
        }

        // Pair each mesh instance on this node with its originating glTF primitive.
        let pairs: Vec<(usize, &Value)> = if shares_vertices(prims) {
            mesh_insts.into_iter().map(|ii| (ii, &prims[0])).collect()
        } else {
            let tri_prims: Vec<&Value> = prims
                .iter()
                .filter(|p| {
                    matches!(p["mode"].as_u64().unwrap_or(4), 4..=6)
                        && json_usize(&p["attributes"]["POSITION"]).is_some()
                })
                .collect();
            mesh_insts.into_iter().zip(tri_prims).collect()
        };

        // Pre-parse skin joint list and inverse bind matrices once per skinned node.
        let parsed_skin: Option<(Vec<usize>, Vec<[f64; 16]>)> = skin_def.and_then(|sd| {
            let joints: Vec<usize> = sd["joints"]
                .as_array()?
                .iter()
                .take(MAX_SKIN_JOINTS)
                .filter_map(json_usize)
                .filter(|&j| j < nodes.len())
                .collect();
            if joints.is_empty() || joints.len() != sd["joints"].as_array()?.len() {
                return None;
            }
            let ibms: Vec<[f64; 16]> = if let Some(ibm_acc) = json_usize(&sd["inverseBindMatrices"]) {
                let raw = read_accessor_f64(json, buffers, ibm_acc, 16)?;
                if raw.len() < joints.len() * 16 {
                    return None;
                }
                (0..joints.len())
                    .map(|j| {
                        let mut m = [0.0f64; 16];
                        m.copy_from_slice(&raw[j * 16..j * 16 + 16]);
                        m
                    })
                    .collect()
            } else {
                vec![DMat4::IDENTITY.to_cols_array(); joints.len()]
            };
            Some((joints, ibms))
        });

        let node_weights = entry["weights"].as_array().or_else(|| mesh_def["weights"].as_array());

        for (inst_idx, prim) in pairs {
            let prim_targets = prim["targets"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            let wants_morph = !prim_targets.is_empty();
            let wants_skin = parsed_skin.is_some()
                && json_usize(&prim["attributes"]["JOINTS_0"]).is_some()
                && json_usize(&prim["attributes"]["WEIGHTS_0"]).is_some();
            if !wants_morph && !wants_skin {
                continue;
            }

            let Geometry::Mesh(orig_mesh_idx) = scene.instances[inst_idx].geometry else { continue };
            if orig_mesh_idx >= scene.meshes.len() {
                continue;
            }

            // De-alias shared meshes before binding morphs or skins so each rigged instance deforms independently.
            let mesh_idx = if mesh_refs[orig_mesh_idx] > 1 {
                let cloned = Arc::new((*scene.meshes[orig_mesh_idx]).clone());
                let new_idx = scene.meshes.len();
                scene.meshes.push(cloned);
                let remap_clone = mesh_remaps.get(orig_mesh_idx).cloned().unwrap_or(None);
                mesh_remaps.resize(new_idx, None);
                mesh_remaps.push(remap_clone);
                mesh_refs[orig_mesh_idx] -= 1;
                mesh_refs.push(1);
                scene.instances[inst_idx].geometry = Geometry::Mesh(new_idx);
                new_idx
            } else {
                orig_mesh_idx
            };

            let nv = scene.meshes[mesh_idx].positions.len();
            if nv == 0 {
                continue;
            }
            let remap = mesh_remaps.get(mesh_idx).and_then(|r| r.as_deref());
            let expected_src_verts = remap.map_or(nv, |r| r.iter().copied().max().map_or(0, |m| m as usize + 1));

            // ---- Morph targets ----
            if wants_morph {
                let mut targets = Vec::new();
                let mut valid = true;
                for t in prim_targets.iter().take(MAX_MORPH_TARGETS) {
                    let Some(pos_acc) = json_usize(&t["POSITION"]) else {
                        valid = false;
                        break;
                    };
                    let Some(raw_dp) = read_accessor_f64(json, buffers, pos_acc, 3) else {
                        valid = false;
                        break;
                    };
                    let src_count = raw_dp.len() / 3;
                    if src_count < expected_src_verts || (remap.is_none() && src_count != nv) {
                        valid = false;
                        break;
                    }
                    let positions = remap_vec3_f32(&raw_dp, remap, nv);
                    let normals = json_usize(&t["NORMAL"]).and_then(|n_acc| {
                        let raw_dn = read_accessor_f64(json, buffers, n_acc, 3)?;
                        let n_src = raw_dn.len() / 3;
                        if n_src < expected_src_verts || (remap.is_none() && n_src != nv) {
                            return None;
                        }
                        Some(remap_vec3_f32(&raw_dn, remap, nv))
                    });
                    targets.push(MorphTarget { positions, normals });
                }
                if valid && !targets.is_empty() {
                    let mut default_weights = vec![0.0f32; targets.len()];
                    if let Some(ws) = node_weights {
                        for (dst, src) in default_weights.iter_mut().zip(ws.iter()) {
                            if let Some(v) = src.as_f64().filter(|x| x.is_finite()) {
                                *dst = v as f32;
                            }
                        }
                    }
                    let m = &scene.meshes[mesh_idx];
                    morphs_out.push(MorphBinding {
                        mesh: mesh_idx,
                        node: node_idx,
                        base_positions: m.positions.clone(),
                        base_normals: m.normals.clone(),
                        targets,
                        default_weights,
                    });
                }
            }

            // ---- Skeletal skinning ----
            if wants_skin {
                if let Some((joints, ibms)) = &parsed_skin {
                    let j_acc = json_usize(&prim["attributes"]["JOINTS_0"]);
                    let w_acc = json_usize(&prim["attributes"]["WEIGHTS_0"]);
                    if let (Some(j_acc), Some(w_acc)) = (j_acc, w_acc) {
                        if let (Some(raw_j), Some(raw_w)) =
                            (read_accessor_f64(json, buffers, j_acc, 4), read_accessor_f64(json, buffers, w_acc, 4))
                        {
                            let j_src = raw_j.len() / 4;
                            let w_src = raw_w.len() / 4;
                            let counts_ok = j_src >= expected_src_verts
                                && w_src >= expected_src_verts
                                && (remap.is_some() || (j_src == nv && w_src == nv));
                            if counts_ok {
                                let joint_indices = remap_u16x4(&raw_j, remap, nv);
                                let joint_weights = remap_f32x4(&raw_w, remap, nv);
                                let m = &scene.meshes[mesh_idx];
                                skins_out.push(SkinBinding {
                                    mesh: mesh_idx,
                                    node: node_idx,
                                    instances: vec![inst_idx],
                                    joints: joints.clone(),
                                    inverse_bind_matrices: ibms.clone(),
                                    joint_indices,
                                    joint_weights,
                                    base_positions: m.positions.clone(),
                                    base_normals: m.normals.clone(),
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

fn remap_vec3_f32(raw: &[f64], remap: Option<&[u32]>, nv: usize) -> Vec<[f32; 3]> {
    match remap {
        Some(used) => used
            .iter()
            .map(|&i| {
                let k = i as usize * 3;
                [raw[k] as f32, raw[k + 1] as f32, raw[k + 2] as f32]
            })
            .collect(),
        None => (0..nv).map(|i| [raw[i * 3] as f32, raw[i * 3 + 1] as f32, raw[i * 3 + 2] as f32]).collect(),
    }
}

fn remap_u16x4(raw: &[f64], remap: Option<&[u32]>, nv: usize) -> Vec<[u16; 4]> {
    let to_u16 = |x: f64| x.round().clamp(0.0, f64::from(u16::MAX)) as u16;
    match remap {
        Some(used) => used
            .iter()
            .map(|&i| {
                let k = i as usize * 4;
                [to_u16(raw[k]), to_u16(raw[k + 1]), to_u16(raw[k + 2]), to_u16(raw[k + 3])]
            })
            .collect(),
        None => (0..nv)
            .map(|i| {
                let k = i * 4;
                [to_u16(raw[k]), to_u16(raw[k + 1]), to_u16(raw[k + 2]), to_u16(raw[k + 3])]
            })
            .collect(),
    }
}

fn remap_f32x4(raw: &[f64], remap: Option<&[u32]>, nv: usize) -> Vec<[f32; 4]> {
    match remap {
        Some(used) => used
            .iter()
            .map(|&i| {
                let k = i as usize * 4;
                [raw[k] as f32, raw[k + 1] as f32, raw[k + 2] as f32, raw[k + 3] as f32]
            })
            .collect(),
        None => (0..nv)
            .map(|i| {
                let k = i * 4;
                [raw[k] as f32, raw[k + 1] as f32, raw[k + 2] as f32, raw[k + 3] as f32]
            })
            .collect(),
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
                world_transform: None,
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
        world_transform: None,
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
            if worlds[idx].is_some() || chain.contains(&idx) || chain.len() >= MAX_NODE_DEPTH {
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
    for (node, world) in scene.nodes.iter_mut().zip(worlds.iter()) {
        let cols = world.unwrap_or(DMat4::IDENTITY).to_cols_array();
        node.world_transform = Some(cols);
        if let Some(ci) = node.camera {
            if let Some(cam) = scene.cameras.get_mut(ci) {
                cam.world_transform = cols;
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

fn read_component(comp_type: u64, s: &[u8], normalized: bool) -> Option<f64> {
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
    v.is_finite().then_some(v)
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
        "MAT4" => 16,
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
    if total_vals > MAX_ACCESSOR_COUNT * 4 {
        return None;
    }

    let mut out = if let Some(bv_idx) = json_usize(&acc["bufferView"]) {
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
                out.push(read_component(comp_type, s, normalized)?);
            }
        }
        out
    } else {
        // Zero-initialized base accessor (common for sparse morph targets).
        let mut out = Vec::new();
        out.try_reserve_exact(total_vals).ok()?;
        out.resize(total_vals, 0.0);
        out
    };

    // Apply glTF 2.0 sparse accessor substitution if present.
    if let Some(sparse) = acc.get("sparse").filter(|v| v.is_object()) {
        let s_count = json_usize(&sparse["count"])?;
        if s_count > count {
            return None;
        }
        if s_count > 0 {
            let bvs = json["bufferViews"].as_array()?;
            let s_idx = &sparse["indices"];
            let idx_bv = bvs.get(json_usize(&s_idx["bufferView"])?)?;
            let idx_buf = buffers.get(json_usize(&idx_bv["buffer"])?)?;
            let idx_view = idx_buf
                .get(json_usize(&idx_bv["byteOffset"]).unwrap_or(0)..)?
                .get(..json_usize(&idx_bv["byteLength"])?)?;
            let idx_off = json_usize(&s_idx["byteOffset"]).unwrap_or(0);
            let idx_ct = s_idx["componentType"].as_u64()?;
            let idx_sz: usize = match idx_ct {
                5121 => 1,
                5123 => 2,
                5125 => 4,
                _ => return None,
            };
            if idx_off.checked_add(s_count.checked_mul(idx_sz)?)? > idx_view.len() {
                return None;
            }

            let s_val = &sparse["values"];
            let val_bv = bvs.get(json_usize(&s_val["bufferView"])?)?;
            let val_buf = buffers.get(json_usize(&val_bv["buffer"])?)?;
            let val_view = val_buf
                .get(json_usize(&val_bv["byteOffset"]).unwrap_or(0)..)?
                .get(..json_usize(&val_bv["byteLength"])?)?;
            let val_off = json_usize(&s_val["byteOffset"]).unwrap_or(0);
            if val_off.checked_add(s_count.checked_mul(elem_bytes)?)? > val_view.len() {
                return None;
            }

            for k in 0..s_count {
                let ib = idx_off + k * idx_sz;
                let dst_elem = match idx_ct {
                    5121 => usize::from(idx_view[ib]),
                    5123 => usize::from(u16::from_le_bytes([idx_view[ib], idx_view[ib + 1]])),
                    5125 => u32::from_le_bytes([idx_view[ib], idx_view[ib + 1], idx_view[ib + 2], idx_view[ib + 3]])
                        as usize,
                    _ => return None,
                };
                if dst_elem >= count {
                    return None;
                }
                let vb = val_off + k * elem_bytes;
                for c in 0..width {
                    let s = &val_view[vb + c * comp_size..vb + (c + 1) * comp_size];
                    out[dst_elem * width + c] = read_component(comp_type, s, normalized)?;
                }
            }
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
            Some("weights") => ChannelPath::Weights,
            _ => continue,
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
        if !times.windows(2).all(|w| w[1] >= w[0]) {
            continue;
        }
        let mul = if interpolation == Interpolation::CubicSpline { 3 } else { 1 };
        let values = if path == ChannelPath::Weights {
            let Some(v) = read_accessor_f64(json, buffers, output_idx, 1) else { continue };
            let Some(denom) = times.len().checked_mul(mul) else { continue };
            if denom == 0 || v.is_empty() || v.len() % denom != 0 {
                continue;
            }
            v
        } else {
            let Some(v) = read_accessor_f64(json, buffers, output_idx, path.width()) else { continue };
            let Some(expected_vals) = times.len().checked_mul(path.width()).and_then(|x| x.checked_mul(mul)) else {
                continue;
            };
            if v.len() < expected_vals {
                continue;
            }
            v
        };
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
