//! Document cameras, transform hierarchy nodes, keyframe animation tracks, morph targets, and skeletal skinning (glTF 2.0 / F3D M6).

use crate::{Aabb, Camera, Projection, Scene};
use glam::{DMat3, DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;

/// Maximum node-hierarchy chain length traversed before assuming a cycle (matches glTF importer depth limit).
const MAX_NODE_DEPTH: usize = 1024;

/// Animation support level of a file format (F3D `02-SUPPORTED_FORMATS.md` & `05-ANIMATIONS.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnimationSupport {
    /// Format carries no animation support.
    #[default]
    None,
    /// Format carries at most one implicit animation track (e.g. Alembic, VTKHDF, Exodus II, NetCDF, `.series`).
    Unique,
    /// Format can hold multiple animations, but only one can be selected at a time (e.g. FBX, COLLADA, USD, DirectX, QuakeMDL).
    Single,
    /// Format supports selecting and blending multiple animations simultaneously (e.g. glTF 2.0 / GLB).
    Multi,
}

impl AnimationSupport {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Unique => "UNIQUE",
            Self::Single => "SINGLE",
            Self::Multi => "MULTI",
        }
    }
}

/// F3D animation support level for a lowercase or mixed-case file extension (with or without leading `.`).
pub fn animation_support_for_extension(ext: &str) -> AnimationSupport {
    match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
        "gltf" | "glb" => AnimationSupport::Multi,
        "fbx" | "dae" | "usd" | "usda" | "usdc" | "usdz" | "x" | "mdl" | "urdf" | "tum" | "kitti" | "g2o" | "mcap"
        | "db3" | "bag" => AnimationSupport::Single,
        "abc" | "vtkhdf" | "e" | "ex2" | "exo" | "g" | "nc" | "cdf" | "ncdf" | "series" => AnimationSupport::Unique,
        _ => AnimationSupport::None,
    }
}

/// F3D animation support level inferred from a file path's extension.
pub fn animation_support_for_path(path: &std::path::Path) -> AnimationSupport {
    path.extension().and_then(|e| e.to_str()).map_or(AnimationSupport::None, animation_support_for_extension)
}

/// F3D `05-ANIMATIONS.md`: warn when combining files with `SINGLE` animation support alongside files with other
/// animation support levels (e.g. `MULTI`, `UNIQUE`, or `NONE`) in the same multi-file scene.
pub fn mixed_animation_support_warning<P: AsRef<std::path::Path>>(paths: &[P]) -> Option<String> {
    if paths.len() < 2 {
        return None;
    }
    let mut has_single = false;
    let mut has_other = false;
    for p in paths {
        match animation_support_for_path(p.as_ref()) {
            AnimationSupport::Single => has_single = true,
            _ => has_other = true,
        }
    }
    if has_single && has_other {
        Some(
            "combining files with SINGLE animation support alongside non-SINGLE files; animation selection may not apply uniformly to every file"
                .into(),
        )
    } else {
        None
    }
}

/// A camera embedded in a loaded 3D document (e.g. glTF 2.0 `cameras[]`), selectable via `--camera-index`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneCamera {
    pub name: String,
    /// Optional index into [`Scene::nodes`] so animated camera nodes update this camera automatically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<usize>,
    pub orthographic: bool,
    /// Vertical field of view in degrees (perspective cameras).
    pub fov_y_deg: f64,
    /// Full vertical view volume height in world units (`2 * ymag` in glTF orthographic cameras).
    pub ortho_height: f64,
    pub znear: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zfar: Option<f64>,
    /// World transform of the camera node (column-major `DMat4`, glTF `-Z` forward / `+Y` up).
    pub world_transform: [f64; 16],
}

impl SceneCamera {
    /// Convert this document camera into a viewer [`Camera`], placing `target` along its `-Z` view ray at a
    /// sensible orbit distance from `bounds`.
    pub fn to_camera(&self, bounds: &Aabb) -> Camera {
        let m = DMat4::from_cols_array(&self.world_transform);
        let eye = m.transform_point3(DVec3::ZERO);
        let forward = m.transform_vector3(DVec3::NEG_Z).try_normalize().unwrap_or(DVec3::NEG_Z);
        let up = m.transform_vector3(DVec3::Y).try_normalize().unwrap_or(DVec3::Y);
        let dist = if !bounds.is_empty() {
            let proj = (bounds.center() - eye).dot(forward);
            if proj.is_finite() && proj > 1e-4 { proj } else { bounds.diagonal().max(1.0) }
        } else {
            1.0
        };
        let target = eye + forward * dist;
        let projection = if self.orthographic {
            Projection::Orthographic { height: self.ortho_height.max(1e-6) }
        } else {
            Projection::Perspective { fov_y_deg: self.fov_y_deg.clamp(1.0, 179.0) }
        };
        Camera { eye: eye.to_array(), target: target.to_array(), up: up.to_array(), projection }
    }
}

/// One node in an animated scene transform hierarchy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<usize>,
    pub translation: [f64; 3],
    /// Quaternion `(x, y, z, w)`.
    pub rotation: [f64; 4],
    pub scale: [f64; 3],
    /// Optional raw local matrix (when authored via glTF `node.matrix`); replaced by TRS when animated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matrix: Option<[f64; 16]>,
    /// Indices into [`Scene::instances`] driven by this node's world transform.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instances: Vec<usize>,
    /// Optional index into [`Scene::cameras`] driven by this node's world transform.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<usize>,
    /// Most recently evaluated world transform of this node (column-major `DMat4`), used for armature display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_transform: Option<[f64; 16]>,
}

impl Default for SceneNode {
    fn default() -> Self {
        Self {
            name: String::new(),
            parent: None,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
            matrix: None,
            instances: Vec::new(),
            camera: None,
            world_transform: None,
        }
    }
}

/// Keyframe interpolation mode (glTF 2.0 `sampler.interpolation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    Step,
    #[default]
    Linear,
    CubicSpline,
}

/// Animated property on a [`SceneNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelPath {
    Translation,
    Rotation,
    Scale,
    /// Morph target weights (`SCALAR` output with `K` weights per keyframe, `3*K` for `CubicSpline`).
    Weights,
}

impl ChannelPath {
    /// Fixed component count for TRS paths (`3` or `4`); `0` for variable-width [`ChannelPath::Weights`].
    pub fn width(self) -> usize {
        match self {
            Self::Translation | Self::Scale => 3,
            Self::Rotation => 4,
            Self::Weights => 0,
        }
    }
}

/// One morph target's per-vertex attribute deltas (glTF 2.0 `primitives[].targets[k]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphTarget {
    /// Per-vertex local position displacements (same length as the bound mesh's `positions`).
    pub positions: Vec<[f32; 3]>,
    /// Optional per-vertex normal displacements (same length as the bound mesh's `normals`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normals: Option<Vec<[f32; 3]>>,
}

/// Binds a mesh in [`Scene::meshes`] to its undeformed rest geometry and morph targets driven by a [`SceneNode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphBinding {
    /// Index into [`Scene::meshes`].
    pub mesh: usize,
    /// Index into [`Scene::nodes`] whose `weights` animation channel drives this binding.
    pub node: usize,
    /// Undeformed local positions (relative to `mesh.origin`).
    pub base_positions: Vec<[f32; 3]>,
    /// Undeformed vertex normals, when authored on the base mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_normals: Option<Vec<[f32; 3]>>,
    pub targets: Vec<MorphTarget>,
    /// Rest weights from glTF `node.weights` or `mesh.weights` (zero-padded to `targets.len()`).
    pub default_weights: Vec<f32>,
}

/// Binds a mesh in [`Scene::meshes`] to a glTF 2.0 skeleton (`skins[]`) for linear blend skinning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinBinding {
    /// Index into [`Scene::meshes`].
    pub mesh: usize,
    /// Index into [`Scene::nodes`] of the skinned mesh node.
    pub node: usize,
    /// Indices into [`Scene::instances`] backed by this skinned mesh (forced to identity transform per glTF §3.7.3.2).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instances: Vec<usize>,
    /// Joint node indices into [`Scene::nodes`].
    pub joints: Vec<usize>,
    /// Column-major `DMat4` inverse bind matrices, one per entry in `joints`.
    pub inverse_bind_matrices: Vec<[f64; 16]>,
    /// Per-vertex 4 joint indices into `joints` (`JOINTS_0`).
    pub joint_indices: Vec<[u16; 4]>,
    /// Per-vertex 4 blend weights (`WEIGHTS_0`).
    pub joint_weights: Vec<[f32; 4]>,
    /// Undeformed local positions (relative to `mesh.origin`).
    pub base_positions: Vec<[f32; 3]>,
    /// Undeformed vertex normals, when authored on the base mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_normals: Option<Vec<[f32; 3]>>,
}

/// One keyframe track targeting a single `(node, path)` property.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationChannel {
    pub node: usize,
    pub path: ChannelPath,
    pub interpolation: Interpolation,
    /// Strictly non-decreasing keyframe timestamps in seconds.
    pub times: Vec<f64>,
    /// Flat output values (`width` per keyframe for `Step`/`Linear`, `3 * width` `[in, val, out]` for `CubicSpline`).
    pub values: Vec<f64>,
}

impl AnimationChannel {
    /// Sample a TRS channel at `time` (seconds), returning up to 4 components (3 for translation/scale, 4 for rotation).
    /// Returns `None` for [`ChannelPath::Weights`] (use [`Self::sample_weights`]).
    pub fn sample(&self, time: f64) -> Option<[f64; 4]> {
        let n = self.times.len();
        let w = self.path.width();
        if n == 0 || w == 0 {
            return None;
        }
        let stride = if self.interpolation == Interpolation::CubicSpline { 3 * w } else { w };
        if self.values.len() < n * stride {
            return None;
        }
        let read = |base: usize| -> [f64; 4] {
            let mut out = [0.0; 4];
            out[..w].copy_from_slice(&self.values[base..base + w]);
            out
        };
        let norm_if_rot = |mut v: [f64; 4]| -> [f64; 4] {
            if self.path == ChannelPath::Rotation {
                let q = DQuat::from_xyzw(v[0], v[1], v[2], v[3]);
                let q = if q.length_squared() > 0.0 { q.normalize() } else { DQuat::IDENTITY };
                v = q.to_array();
            }
            v
        };

        let val_offset =
            |k: usize| if self.interpolation == Interpolation::CubicSpline { k * stride + w } else { k * w };

        if n == 1 || time <= self.times[0] {
            return Some(norm_if_rot(read(val_offset(0))));
        }
        if time >= self.times[n - 1] {
            return Some(norm_if_rot(read(val_offset(n - 1))));
        }
        // Binary search for the segment `times[k] <= time < times[k + 1]`.
        let k = self.times.partition_point(|&t| t <= time).saturating_sub(1).min(n - 2);
        let t0 = self.times[k];
        let t1 = self.times[k + 1];
        let dt = t1 - t0;
        if dt <= 0.0 || self.interpolation == Interpolation::Step {
            return Some(norm_if_rot(read(val_offset(k))));
        }
        let s = ((time - t0) / dt).clamp(0.0, 1.0);
        match self.interpolation {
            Interpolation::Step => Some(norm_if_rot(read(val_offset(k)))),
            Interpolation::Linear => {
                let a = read(k * w);
                let b = read((k + 1) * w);
                if self.path == ChannelPath::Rotation {
                    let qa = DQuat::from_xyzw(a[0], a[1], a[2], a[3]);
                    let qb = DQuat::from_xyzw(b[0], b[1], b[2], b[3]);
                    let qa = if qa.length_squared() > 0.0 { qa.normalize() } else { DQuat::IDENTITY };
                    let qb = if qb.length_squared() > 0.0 { qb.normalize() } else { DQuat::IDENTITY };
                    Some(qa.slerp(qb, s).to_array())
                } else {
                    let mut out = [0.0; 4];
                    for c in 0..w {
                        out[c] = a[c] + (b[c] - a[c]) * s;
                    }
                    Some(out)
                }
            }
            Interpolation::CubicSpline => {
                let v0 = read(k * stride + w);
                let b0 = read(k * stride + 2 * w);
                let a1 = read((k + 1) * stride);
                let v1 = read((k + 1) * stride + w);
                let s2 = s * s;
                let s3 = s2 * s;
                let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                let h10 = s3 - 2.0 * s2 + s;
                let h01 = -2.0 * s3 + 3.0 * s2;
                let h11 = s3 - s2;
                let mut out = [0.0; 4];
                for c in 0..w {
                    out[c] = h00 * v0[c] + dt * h10 * b0[c] + h01 * v1[c] + dt * h11 * a1[c];
                }
                Some(norm_if_rot(out))
            }
        }
    }

    /// Sample a [`ChannelPath::Weights`] channel at `time` (seconds), returning one weight per morph target.
    pub fn sample_weights(&self, time: f64) -> Option<Vec<f64>> {
        if self.path != ChannelPath::Weights {
            return None;
        }
        let n = self.times.len();
        if n == 0 {
            return None;
        }
        let mul = if self.interpolation == Interpolation::CubicSpline { 3 } else { 1 };
        let denom = n.checked_mul(mul)?;
        if denom == 0 || !self.values.len().is_multiple_of(denom) {
            return None;
        }
        let w = self.values.len() / denom;
        if w == 0 {
            return None;
        }
        let stride = w * mul;
        let val_offset =
            |k: usize| if self.interpolation == Interpolation::CubicSpline { k * stride + w } else { k * w };

        if n == 1 || time <= self.times[0] {
            let off = val_offset(0);
            return Some(self.values[off..off + w].to_vec());
        }
        if time >= self.times[n - 1] {
            let off = val_offset(n - 1);
            return Some(self.values[off..off + w].to_vec());
        }
        let k = self.times.partition_point(|&t| t <= time).saturating_sub(1).min(n - 2);
        let t0 = self.times[k];
        let t1 = self.times[k + 1];
        let dt = t1 - t0;
        if dt <= 0.0 || self.interpolation == Interpolation::Step {
            let off = val_offset(k);
            return Some(self.values[off..off + w].to_vec());
        }
        let s = ((time - t0) / dt).clamp(0.0, 1.0);
        let mut out = vec![0.0; w];
        match self.interpolation {
            Interpolation::Step => {
                let off = val_offset(k);
                out.copy_from_slice(&self.values[off..off + w]);
            }
            Interpolation::Linear => {
                let a = &self.values[k * w..k * w + w];
                let b = &self.values[(k + 1) * w..(k + 1) * w + w];
                for c in 0..w {
                    out[c] = a[c] + (b[c] - a[c]) * s;
                }
            }
            Interpolation::CubicSpline => {
                let v0 = &self.values[k * stride + w..k * stride + 2 * w];
                let b0 = &self.values[k * stride + 2 * w..k * stride + 3 * w];
                let a1 = &self.values[(k + 1) * stride..(k + 1) * stride + w];
                let v1 = &self.values[(k + 1) * stride + w..(k + 1) * stride + 2 * w];
                let s2 = s * s;
                let s3 = s2 * s;
                let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                let h10 = s3 - 2.0 * s2 + s;
                let h01 = -2.0 * s3 + 3.0 * s2;
                let h11 = s3 - s2;
                for c in 0..w {
                    out[c] = h00 * v0[c] + dt * h10 * b0[c] + h01 * v1[c] + dt * h11 * a1[c];
                }
            }
        }
        Some(out)
    }
}

/// A named animation clip in a loaded document (glTF 2.0 `animations[i]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    pub channels: Vec<AnimationChannel>,
    /// Maximum keyframe timestamp in seconds across all channels.
    pub duration: f64,
}

impl Scene {
    /// True when the scene carries at least one document animation clip.
    pub fn has_animations(&self) -> bool {
        !self.animations.is_empty()
    }

    /// True when the scene carries at least one skeletal skin binding.
    pub fn has_skinning(&self) -> bool {
        !self.skins.is_empty()
    }

    /// True when the scene carries at least one morph target binding.
    pub fn has_morphs(&self) -> bool {
        !self.morphs.is_empty()
    }

    /// World-space bone segments `(parent_joint_pos, child_joint_pos)` across all skins, for `--armature`.
    pub fn armature_segments(&self) -> Vec<([f64; 3], [f64; 3])> {
        if self.skins.is_empty() || self.nodes.is_empty() {
            return Vec::new();
        }
        let n = self.nodes.len();
        let fallback_worlds = if self.nodes.iter().all(|nd| nd.world_transform.is_some()) {
            None
        } else {
            Some(compute_rest_worlds(&self.nodes))
        };
        let node_pos = |idx: usize| -> [f64; 3] {
            if let Some(m) = self.nodes[idx].world_transform {
                [m[12], m[13], m[14]]
            } else if let Some(ref w) = fallback_worlds {
                let c = w[idx].w_axis;
                [c.x, c.y, c.z]
            } else {
                [0.0; 3]
            }
        };

        let mut seen: HashSet<(usize, usize)> = HashSet::new();
        let mut out = Vec::new();
        for skin in &self.skins {
            let joint_set: HashSet<usize> = skin.joints.iter().copied().filter(|&j| j < n).collect();
            for &j in &skin.joints {
                if j >= n {
                    continue;
                }
                // Walk ancestors to the nearest parent that is also a joint in this skin.
                let mut cur = self.nodes[j].parent.filter(|&p| p < n);
                let mut steps = 0usize;
                let mut parent_joint = None;
                while let Some(p) = cur {
                    if steps >= MAX_NODE_DEPTH || p == j {
                        break;
                    }
                    if joint_set.contains(&p) {
                        parent_joint = Some(p);
                        break;
                    }
                    cur = self.nodes[p].parent.filter(|&gp| gp < n);
                    steps += 1;
                }
                if let Some(p) = parent_joint
                    && seen.insert((p, j))
                {
                    let a = node_pos(p);
                    let b = node_pos(j);
                    if a.iter().all(|x| x.is_finite()) && b.iter().all(|x| x.is_finite()) {
                        out.push((a, b));
                    }
                }
            }
        }
        out
    }

    /// Resolve F3D `--animation-indices` (e.g. `[0]`, `[-1]` = all, `[]` = none) into valid clip indices.
    pub fn resolve_animation_indices(&self, indices: &[i32]) -> Vec<usize> {
        if self.animations.is_empty() || indices.is_empty() {
            return Vec::new();
        }
        if indices.contains(&-1) {
            return (0..self.animations.len()).collect();
        }
        let mut out = Vec::new();
        for &idx in indices {
            if idx >= 0 {
                let u = idx as usize;
                if u < self.animations.len() && !out.contains(&u) {
                    out.push(u);
                }
            }
        }
        out
    }

    /// Combined `(start, end)` time range across the active animation clips.
    pub fn animation_range(&self, active: &[usize]) -> Option<(f64, f64)> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &ci in active {
            let Some(clip) = self.animations.get(ci) else { continue };
            for ch in &clip.channels {
                if let (Some(&first), Some(&last)) = (ch.times.first(), ch.times.last()) {
                    lo = lo.min(first);
                    hi = hi.max(last);
                }
            }
            if clip.duration.is_finite() {
                hi = hi.max(clip.duration);
            }
        }
        if lo.is_finite() && hi.is_finite() && hi >= lo { Some((lo, hi)) } else { None }
    }

    /// Sorted, deduplicated keyframe timestamps (within `1e-9` s) across the active animation clips.
    pub fn animation_keyframes(&self, active: &[usize]) -> Vec<f64> {
        let mut times: Vec<f64> = Vec::new();
        for &ci in active {
            let Some(clip) = self.animations.get(ci) else { continue };
            for ch in &clip.channels {
                for &t in &ch.times {
                    if t.is_finite() {
                        times.push(t);
                    }
                }
            }
        }
        times.sort_by(f64::total_cmp);
        let mut unique: Vec<f64> = Vec::with_capacity(times.len());
        for t in times {
            if unique.last().is_none_or(|&prev| (t - prev).abs() > 1e-9) {
                unique.push(t);
            }
        }
        unique
    }

    /// Evaluate the active animation clips at `time` (seconds), updating `nodes[i].world_transform`,
    /// `instances[i].transform`, `cameras[c].world_transform`, morph target deformations, and linear blend
    /// skinning, then calling [`Scene::touch`]. Passing an empty `active` slice restores the default rest pose
    /// (with default morph weights and rest-pose skinning applied). Returns `true` when any node hierarchy,
    /// skin, or morph binding is present and evaluated.
    pub fn evaluate_animation(&mut self, active: &[usize], time: f64) -> bool {
        if self.nodes.is_empty() && self.skins.is_empty() && self.morphs.is_empty() {
            return false;
        }
        struct NodeTrs {
            t: [f64; 3],
            r: [f64; 4],
            s: [f64; 3],
            animated: bool,
        }
        let n = self.nodes.len();
        let mut trs: Vec<NodeTrs> = self
            .nodes
            .iter()
            .map(|node| NodeTrs { t: node.translation, r: node.rotation, s: node.scale, animated: false })
            .collect();
        let mut anim_weights: Vec<Option<Vec<f64>>> = vec![None; n];

        for &ci in active {
            let Some(clip) = self.animations.get(ci) else { continue };
            for ch in &clip.channels {
                if ch.node >= n {
                    continue;
                }
                if ch.path == ChannelPath::Weights {
                    if let Some(w) = ch.sample_weights(time) {
                        anim_weights[ch.node] = Some(w);
                    }
                    continue;
                }
                let Some(val) = ch.sample(time) else { continue };
                let slot = &mut trs[ch.node];
                slot.animated = true;
                match ch.path {
                    ChannelPath::Translation => slot.t = [val[0], val[1], val[2]],
                    ChannelPath::Rotation => slot.r = val,
                    ChannelPath::Scale => slot.s = [val[0], val[1], val[2]],
                    ChannelPath::Weights => unreachable!(),
                }
            }
        }

        let locals: Vec<DMat4> = self
            .nodes
            .iter()
            .zip(trs.iter())
            .map(|(node, slot)| {
                if !slot.animated
                    && let Some(m) = node.matrix
                {
                    return DMat4::from_cols_array(&m);
                }
                let q = DQuat::from_xyzw(slot.r[0], slot.r[1], slot.r[2], slot.r[3]);
                let q = if q.length_squared() > 0.0 { q.normalize() } else { DQuat::IDENTITY };
                DMat4::from_scale_rotation_translation(DVec3::from(slot.s), q, DVec3::from(slot.t))
            })
            .collect();

        // Compute world matrices iteratively with cycle guard so parent order in `nodes` does not matter.
        let mut worlds_opt: Vec<Option<DMat4>> = vec![None; n];
        for i in 0..n {
            if worlds_opt[i].is_some() {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = Some(i);
            while let Some(idx) = cur {
                if worlds_opt[idx].is_some() || chain.contains(&idx) || chain.len() >= MAX_NODE_DEPTH {
                    break;
                }
                chain.push(idx);
                cur = self.nodes[idx].parent.filter(|&p| p < n);
            }
            let mut acc = cur.and_then(|p| worlds_opt[p]).unwrap_or(DMat4::IDENTITY);
            for &idx in chain.iter().rev() {
                acc *= locals[idx];
                worlds_opt[idx] = Some(acc);
            }
        }
        let worlds: Vec<DMat4> = worlds_opt.into_iter().map(|w| w.unwrap_or(DMat4::IDENTITY)).collect();

        let skinned_instances: HashSet<usize> = self.skins.iter().flat_map(|s| s.instances.iter().copied()).collect();
        let identity_cols = DMat4::IDENTITY.to_cols_array();

        // Moving only cameras is no change to the scene, and moving instances is none to their geometry: neither must
        // make the renderers upload it again.
        let deformed = !self.skins.is_empty() || !self.morphs.is_empty();
        let mut drawn = self.time != time && self.points.iter().any(|p| !p.sweeps.is_empty());
        self.time = time;
        for (node, world) in self.nodes.iter_mut().zip(worlds.iter()) {
            let cols = world.to_cols_array();
            node.world_transform = Some(cols);
            for &inst_idx in &node.instances {
                if let Some(inst) = self.instances.get_mut(inst_idx) {
                    // glTF 2.0 §3.7.3.2: skinned mesh vertices are already placed in world space by the
                    // joint matrices, so the skinned mesh node's transform MUST be ignored.
                    let to = if skinned_instances.contains(&inst_idx) { identity_cols } else { cols };
                    drawn |= inst.transform != to;
                    inst.transform = to;
                }
            }
            if let Some(cam_idx) = node.camera
                && let Some(cam) = self.cameras.get_mut(cam_idx)
            {
                cam.world_transform = cols;
            }
        }
        // Also ensure any skinned instance not listed on `node.instances` gets identity transform.
        for &inst_idx in &skinned_instances {
            if let Some(inst) = self.instances.get_mut(inst_idx) {
                inst.transform = identity_cols;
            }
        }

        // ---- 1. Morph targets (applied in mesh-local space before skinning per glTF 2.0 §3.7.3.2) ----
        let mut morphed_meshes = vec![false; self.meshes.len()];
        for mb in &self.morphs {
            let Some(mesh_arc) = self.meshes.get_mut(mb.mesh) else { continue };
            let nv = mb.base_positions.len();
            if mesh_arc.positions.len() != nv {
                continue;
            }
            let mesh = Arc::make_mut(mesh_arc);
            mesh.positions.copy_from_slice(&mb.base_positions);
            let weights_f64 = anim_weights.get(mb.node).and_then(|w| w.as_deref());
            let weight_of = |k: usize| -> f32 {
                if let Some(aw) = weights_f64 {
                    aw.get(k).copied().unwrap_or(0.0) as f32
                } else {
                    mb.default_weights.get(k).copied().unwrap_or(0.0)
                }
            };
            for (k, target) in mb.targets.iter().enumerate() {
                let w = weight_of(k);
                if w == 0.0 || !w.is_finite() || target.positions.len() != nv {
                    continue;
                }
                for (p, dp) in mesh.positions.iter_mut().zip(target.positions.iter()) {
                    p[0] += w * dp[0];
                    p[1] += w * dp[1];
                    p[2] += w * dp[2];
                }
            }
            if let Some(ref base_n) = mb.base_normals
                && base_n.len() == nv
            {
                let mut normals = base_n.clone();
                let mut any_dn = false;
                for (k, target) in mb.targets.iter().enumerate() {
                    let w = weight_of(k);
                    if w == 0.0 || !w.is_finite() {
                        continue;
                    }
                    if let Some(ref dn_list) = target.normals
                        && dn_list.len() == nv
                    {
                        any_dn = true;
                        for (nrm, dn) in normals.iter_mut().zip(dn_list.iter()) {
                            nrm[0] += w * dn[0];
                            nrm[1] += w * dn[1];
                            nrm[2] += w * dn[2];
                        }
                    }
                }
                if any_dn {
                    for nrm in &mut normals {
                        let len = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]).sqrt();
                        if len > 1e-12 && len.is_finite() {
                            nrm[0] /= len;
                            nrm[1] /= len;
                            nrm[2] /= len;
                        }
                    }
                }
                mesh.normals = Some(normals);
            }
            morphed_meshes[mb.mesh] = true;
        }

        // ---- 2. Linear blend skinning (glTF 2.0 §3.7.3.2) ----
        for sb in &self.skins {
            let Some(mesh_arc) = self.meshes.get_mut(sb.mesh) else { continue };
            let nv = sb.base_positions.len();
            if mesh_arc.positions.len() != nv
                || sb.joint_indices.len() != nv
                || sb.joint_weights.len() != nv
                || sb.joints.is_empty()
            {
                continue;
            }
            let joint_mats: Vec<DMat4> = sb
                .joints
                .iter()
                .enumerate()
                .map(|(j, &node_idx)| {
                    let world = worlds.get(node_idx).copied().unwrap_or(DMat4::IDENTITY);
                    let ibm = sb.inverse_bind_matrices.get(j).map(DMat4::from_cols_array).unwrap_or(DMat4::IDENTITY);
                    world * ibm
                })
                .collect();
            let mesh = Arc::make_mut(mesh_arc);
            let origin = DVec3::from(mesh.origin);
            let src_pos: Vec<[f32; 3]> =
                if morphed_meshes[sb.mesh] { mesh.positions.clone() } else { sb.base_positions.clone() };
            let src_nrm: Option<Vec<[f32; 3]>> = if morphed_meshes[sb.mesh] {
                mesh.normals.clone().filter(|v| v.len() == nv)
            } else {
                sb.base_normals.clone().filter(|v| v.len() == nv)
            };
            let mut dst_nrm = src_nrm.as_ref().map(|_| vec![[0.0f32; 3]; nv]);

            let nj = joint_mats.len();
            for v in 0..nv {
                let ji = sb.joint_indices[v];
                let jw = sb.joint_weights[v];
                let mut sum_w = 0.0f64;
                let mut acc = [0.0f64; 16];
                for k in 0..4 {
                    let w = f64::from(jw[k]);
                    let j = ji[k] as usize;
                    if w != 0.0 && w.is_finite() && j < nj {
                        sum_w += w;
                        let cols = joint_mats[j].to_cols_array();
                        for c in 0..16 {
                            acc[c] += w * cols[c];
                        }
                    }
                }
                let skin_m = if sum_w > 1e-6 {
                    if (sum_w - 1.0).abs() > 1e-4 {
                        let inv = 1.0 / sum_w;
                        for c in &mut acc {
                            *c *= inv;
                        }
                    }
                    DMat4::from_cols_array(&acc)
                } else {
                    DMat4::IDENTITY
                };

                let p_local =
                    origin + DVec3::new(f64::from(src_pos[v][0]), f64::from(src_pos[v][1]), f64::from(src_pos[v][2]));
                let p_world = skin_m.transform_point3(p_local) - origin;
                mesh.positions[v] = if p_world.is_finite() {
                    [p_world.x as f32, p_world.y as f32, p_world.z as f32]
                } else {
                    src_pos[v]
                };

                if let (Some(sn), Some(dn)) = (&src_nrm, &mut dst_nrm) {
                    let m3 = DMat3::from_mat4(skin_m);
                    let nm = if m3.determinant().abs() > 1e-12 { m3.inverse().transpose() } else { m3 };
                    let n_in = DVec3::new(f64::from(sn[v][0]), f64::from(sn[v][1]), f64::from(sn[v][2]));
                    let n_out = (nm * n_in).try_normalize().unwrap_or(n_in);
                    dn[v] = if n_out.is_finite() { [n_out.x as f32, n_out.y as f32, n_out.z as f32] } else { sn[v] };
                }
            }
            if let Some(dn) = dst_nrm {
                mesh.normals = Some(dn);
            }
        }

        if deformed {
            self.touch();
        } else if drawn {
            self.touch_pose();
        }
        true
    }
}

fn compute_rest_worlds(nodes: &[SceneNode]) -> Vec<DMat4> {
    let n = nodes.len();
    let locals: Vec<DMat4> = nodes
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
            cur = nodes[idx].parent.filter(|&p| p < n);
        }
        let mut acc = cur.and_then(|p| worlds[p]).unwrap_or(DMat4::IDENTITY);
        for &idx in chain.iter().rev() {
            acc *= locals[idx];
            worlds[idx] = Some(acc);
        }
    }
    worlds.into_iter().map(|w| w.unwrap_or(DMat4::IDENTITY)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MeshData, Scene};

    #[test]
    fn interpolation_modes_and_hierarchy_evaluation() {
        let mut s = Scene::new("anim");
        let i0 = s.add_mesh(MeshData { name: "parent".into(), ..Default::default() }, None);
        let i1 = s.add_mesh(MeshData { name: "child".into(), ..Default::default() }, None);
        s.nodes = vec![
            SceneNode { name: "root".into(), instances: vec![i0], ..Default::default() },
            SceneNode {
                name: "child".into(),
                parent: Some(0),
                translation: [1.0, 0.0, 0.0],
                instances: vec![i1],
                ..Default::default()
            },
        ];
        let q90 = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2).to_array();
        s.animations.push(AnimationClip {
            name: "move_and_spin".into(),
            duration: 2.0,
            channels: vec![
                AnimationChannel {
                    node: 0,
                    path: ChannelPath::Translation,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 2.0],
                    values: vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
                },
                AnimationChannel {
                    node: 0,
                    path: ChannelPath::Rotation,
                    interpolation: Interpolation::Linear,
                    times: vec![0.0, 2.0],
                    values: vec![0.0, 0.0, 0.0, 1.0, q90[0], q90[1], q90[2], q90[3]],
                },
                AnimationChannel {
                    node: 1,
                    path: ChannelPath::Scale,
                    interpolation: Interpolation::Step,
                    times: vec![0.0, 1.0],
                    values: vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                },
            ],
        });

        assert_eq!(s.animation_keyframes(&[0]), vec![0.0, 1.0, 2.0]);
        assert!(s.evaluate_animation(&[0], 2.0));
        // At t = 2: root is at (4, 0, 0) rotated 90 deg about Z, so child local (1, 0, 0) lands at (4, 1, 0).
        let p_child = s.instances[i1].matrix().transform_point3(DVec3::ZERO);
        assert!((p_child - DVec3::new(4.0, 1.0, 0.0)).length() < 1e-6, "got {p_child:?}");

        // Rest pose when active is empty.
        assert!(s.evaluate_animation(&[], 2.0));
        let p_rest = s.instances[i1].matrix().transform_point3(DVec3::ZERO);
        assert!((p_rest - DVec3::new(1.0, 0.0, 0.0)).length() < 1e-6, "rest got {p_rest:?}");
    }

    #[test]
    fn cubic_spline_and_scene_camera_conversion() {
        let ch = AnimationChannel {
            node: 0,
            path: ChannelPath::Translation,
            interpolation: Interpolation::CubicSpline,
            times: vec![0.0, 1.0],
            // Key 0: in=(0,0,0), val=(0,0,0), out=(0,0,0)
            // Key 1: in=(0,0,0), val=(2,0,0), out=(0,0,0) -> smoothstep, midpoint at s=0.5 is 1.0
            values: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let mid = ch.sample(0.5).unwrap();
        assert!((mid[0] - 1.0).abs() < 1e-9, "got {mid:?}");

        let sc = SceneCamera {
            name: "cam0".into(),
            node: None,
            orthographic: false,
            fov_y_deg: 45.0,
            ortho_height: 2.0,
            znear: 0.01,
            zfar: Some(100.0),
            world_transform: DMat4::from_translation(DVec3::new(0.5, 0.5, 3.0)).to_cols_array(),
        };
        let bounds = Aabb { min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] };
        let cam = sc.to_camera(&bounds);
        assert_eq!(cam.eye, [0.5, 0.5, 3.0]);
        assert!((cam.target[2] - 0.0).abs() < 1e-6);
        assert_eq!(cam.projection, Projection::Perspective { fov_y_deg: 45.0 });
    }

    #[test]
    fn morph_target_weights_and_cubic_spline() {
        let mut s = Scene::new("morph");
        let base_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let i0 = s.add_mesh(
            MeshData { name: "tri".into(), positions: base_pos.clone(), indices: vec![0, 1, 2], ..Default::default() },
            None,
        );
        s.nodes = vec![SceneNode { name: "n0".into(), instances: vec![i0], ..Default::default() }];
        s.morphs.push(MorphBinding {
            mesh: 0,
            node: 0,
            base_positions: base_pos,
            base_normals: None,
            targets: vec![
                MorphTarget { positions: vec![[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]], normals: None },
                MorphTarget { positions: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]], normals: None },
            ],
            default_weights: vec![0.5, 0.25],
        });
        s.animations.push(AnimationClip {
            name: "w".into(),
            duration: 2.0,
            channels: vec![AnimationChannel {
                node: 0,
                path: ChannelPath::Weights,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 2.0],
                values: vec![0.0, 1.0, 1.0, 0.0],
            }],
        });

        // Rest pose applies default_weights = [0.5, 0.25] -> vertex 1 moves by (0, 1.0, 1.0).
        assert!(s.evaluate_animation(&[], 0.0));
        let p = s.meshes[0].positions[1];
        assert!((p[0] - 1.0).abs() < 1e-6 && (p[1] - 1.0).abs() < 1e-6 && (p[2] - 1.0).abs() < 1e-6, "rest {p:?}");

        // Animated midpoint t = 1.0 -> weights [0.5, 0.5] -> vertex 1 at (1, 1, 2).
        assert!(s.evaluate_animation(&[0], 1.0));
        let p = s.meshes[0].positions[1];
        assert!((p[0] - 1.0).abs() < 1e-6 && (p[1] - 1.0).abs() < 1e-6 && (p[2] - 2.0).abs() < 1e-6, "mid {p:?}");

        // CubicSpline weights sampling (2 targets, 2 keyframes -> 3 * 2 * 2 = 12 values).
        let cs = AnimationChannel {
            node: 0,
            path: ChannelPath::Weights,
            interpolation: Interpolation::CubicSpline,
            times: vec![0.0, 1.0],
            values: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0],
        };
        let w = cs.sample_weights(0.5).unwrap();
        assert_eq!(w.len(), 2);
        assert!((w[0] - 1.0).abs() < 1e-9 && (w[1] - 2.0).abs() < 1e-9, "cubic {w:?}");
    }

    #[test]
    fn skinning_respects_origin_ignores_mesh_node_transform_and_builds_armature() {
        let mut s = Scene::new("skin");
        // Mesh with non-zero origin [0, 1, 0]: local vertex 0 is at (0, 0, 0) (rel (0, -1, 0)),
        // vertex 1 is at (0, 2, 0) (rel (0, +1, 0)).
        let base_pos = vec![[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let base_nrm = vec![[0.0, 1.0, 0.0]; 3];
        let i0 = s.add_mesh(
            MeshData {
                name: "skinned".into(),
                origin: [0.0, 1.0, 0.0],
                positions: base_pos.clone(),
                normals: Some(base_nrm.clone()),
                indices: vec![0, 1, 2],
                ..Default::default()
            },
            None,
        );
        // Node 0 carries the skinned mesh with a bogus translation (100, 0, 0) that glTF §3.7.3.2 must ignore.
        // Node 1 is root joint at (0, 1, 0); Node 2 is child joint at local (0, 1, 0) (world (0, 2, 0)).
        s.nodes = vec![
            SceneNode {
                name: "mesh".into(),
                translation: [100.0, 0.0, 0.0],
                instances: vec![i0],
                ..Default::default()
            },
            SceneNode { name: "j0".into(), translation: [0.0, 1.0, 0.0], ..Default::default() },
            SceneNode { name: "j1".into(), parent: Some(1), translation: [0.0, 1.0, 0.0], ..Default::default() },
        ];
        let ibm0 = DMat4::from_translation(DVec3::new(0.0, -1.0, 0.0)).to_cols_array();
        let ibm1 = DMat4::from_translation(DVec3::new(0.0, -2.0, 0.0)).to_cols_array();
        s.skins.push(SkinBinding {
            mesh: 0,
            node: 0,
            instances: vec![i0],
            joints: vec![1, 2],
            inverse_bind_matrices: vec![ibm0, ibm1],
            joint_indices: vec![[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
            joint_weights: vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            base_positions: base_pos,
            base_normals: Some(base_nrm),
        });
        // Rotate child joint (node 2) by +90 deg around Z at t = 1.
        let q90 = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2).to_array();
        s.animations.push(AnimationClip {
            name: "bend".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                node: 2,
                path: ChannelPath::Rotation,
                interpolation: Interpolation::Linear,
                times: vec![0.0, 1.0],
                values: vec![0.0, 0.0, 0.0, 1.0, q90[0], q90[1], q90[2], q90[3]],
            }],
        });

        // Rest pose: vertex 2 world stays (1, 2, 0), instance transform forced to identity.
        assert!(s.evaluate_animation(&[], 0.0));
        assert_eq!(s.instances[i0].transform, DMat4::IDENTITY.to_cols_array());
        let world2 = DVec3::from(s.meshes[0].origin) + DVec3::from(s.meshes[0].positions[2].map(f64::from));
        assert!((world2 - DVec3::new(1.0, 2.0, 0.0)).length() < 1e-5, "rest v2 {world2:?}");

        // Armature has 1 bone from j0 (0, 1, 0) to j1 (0, 2, 0).
        let segs = s.armature_segments();
        assert_eq!(segs.len(), 1);
        assert!((DVec3::from(segs[0].0) - DVec3::new(0.0, 1.0, 0.0)).length() < 1e-6);
        assert!((DVec3::from(segs[0].1) - DVec3::new(0.0, 2.0, 0.0)).length() < 1e-6);

        // At t = 1.0: j1 rotates +90 deg around Z at pivot (0, 2, 0), so v2 (1, 2, 0) -> (0, 3, 0) and normal (0,1,0) -> (-1,0,0).
        assert!(s.evaluate_animation(&[0], 1.0));
        let world2_anim = DVec3::from(s.meshes[0].origin) + DVec3::from(s.meshes[0].positions[2].map(f64::from));
        assert!((world2_anim - DVec3::new(0.0, 3.0, 0.0)).length() < 1e-5, "anim v2 {world2_anim:?}");
        let n2 = s.meshes[0].normals.as_ref().unwrap()[2];
        assert!((n2[0] + 1.0).abs() < 1e-5 && n2[1].abs() < 1e-5 && n2[2].abs() < 1e-5, "anim n2 {n2:?}");
    }

    #[test]
    fn merge_rebases_skins_and_morphs() {
        let mut a = Scene::new("a");
        a.add_mesh(
            MeshData { name: "m0".into(), positions: vec![[0.0; 3]; 3], indices: vec![0, 1, 2], ..Default::default() },
            None,
        );
        a.nodes.push(SceneNode { name: "a0".into(), instances: vec![0], ..Default::default() });

        let mut b = Scene::new("b");
        let bi = b.add_mesh(
            MeshData { name: "m1".into(), positions: vec![[0.0; 3]; 3], indices: vec![0, 1, 2], ..Default::default() },
            None,
        );
        b.nodes.push(SceneNode { name: "b0".into(), instances: vec![bi], ..Default::default() });
        b.nodes.push(SceneNode { name: "b1".into(), parent: Some(0), ..Default::default() });
        b.morphs.push(MorphBinding {
            mesh: 0,
            node: 0,
            base_positions: vec![[0.0; 3]; 3],
            base_normals: None,
            targets: vec![MorphTarget { positions: vec![[1.0, 0.0, 0.0]; 3], normals: None }],
            default_weights: vec![1.0],
        });
        b.skins.push(SkinBinding {
            mesh: 0,
            node: 0,
            instances: vec![bi],
            joints: vec![0, 1],
            inverse_bind_matrices: vec![DMat4::IDENTITY.to_cols_array(); 2],
            joint_indices: vec![[0, 0, 0, 0]; 3],
            joint_weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
            base_positions: vec![[0.0; 3]; 3],
            base_normals: None,
        });

        a.merge(b);
        assert_eq!(a.morphs.len(), 1);
        assert_eq!(a.morphs[0].mesh, 1);
        assert_eq!(a.morphs[0].node, 1);
        assert_eq!(a.skins.len(), 1);
        assert_eq!(a.skins[0].mesh, 1);
        assert_eq!(a.skins[0].node, 1);
        assert_eq!(a.skins[0].instances, vec![1]);
        assert_eq!(a.skins[0].joints, vec![1, 2]);
        assert!(a.evaluate_animation(&[], 0.0));
        assert!((a.meshes[1].positions[0][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn animation_support_levels_and_mixing_warning() {
        assert_eq!(animation_support_for_extension("glb"), AnimationSupport::Multi);
        assert_eq!(animation_support_for_extension(".fbx"), AnimationSupport::Single);
        assert_eq!(animation_support_for_extension("usdz"), AnimationSupport::Single);
        assert_eq!(animation_support_for_extension("series"), AnimationSupport::Unique);
        assert_eq!(animation_support_for_extension("stl"), AnimationSupport::None);
        assert_eq!(animation_support_for_extension("vti"), AnimationSupport::None);

        assert!(mixed_animation_support_warning(&["a.glb", "b.gltf"]).is_none());
        assert!(mixed_animation_support_warning(&["a.fbx", "b.dae"]).is_none());
        assert!(mixed_animation_support_warning(&["a.stl"]).is_none());
        assert!(mixed_animation_support_warning(&["a.fbx", "b.glb"]).is_some());
        assert!(mixed_animation_support_warning(&["a.usdz", "b.stl"]).is_some());
    }
}
