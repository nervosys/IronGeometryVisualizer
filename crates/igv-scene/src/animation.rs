//! Document cameras, transform hierarchy nodes, and keyframe animation tracks (glTF 2.0 / F3D M6).

use crate::{Aabb, Camera, Projection, Scene};
use glam::{DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};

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

/// Animated transform property on a [`SceneNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelPath {
    Translation,
    Rotation,
    Scale,
}

impl ChannelPath {
    pub fn width(self) -> usize {
        match self {
            Self::Translation | Self::Scale => 3,
            Self::Rotation => 4,
        }
    }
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
    /// Sample this channel at `time` (seconds), returning up to 4 components (3 for translation/scale, 4 for rotation).
    pub fn sample(&self, time: f64) -> Option<[f64; 4]> {
        let n = self.times.len();
        if n == 0 {
            return None;
        }
        let w = self.path.width();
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

    /// Evaluate the active animation clips at `time` (seconds), updating `instances[i].transform` and
    /// `cameras[c].world_transform` and calling [`Scene::touch`]. Passing an empty `active` slice restores the
    /// default rest pose. Returns `true` when any node hierarchy is present and evaluated.
    pub fn evaluate_animation(&mut self, active: &[usize], time: f64) -> bool {
        if self.nodes.is_empty() {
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

        for &ci in active {
            let Some(clip) = self.animations.get(ci) else { continue };
            for ch in &clip.channels {
                if ch.node >= n {
                    continue;
                }
                let Some(val) = ch.sample(time) else { continue };
                let slot = &mut trs[ch.node];
                slot.animated = true;
                match ch.path {
                    ChannelPath::Translation => slot.t = [val[0], val[1], val[2]],
                    ChannelPath::Rotation => slot.r = val,
                    ChannelPath::Scale => slot.s = [val[0], val[1], val[2]],
                }
            }
        }

        let locals: Vec<DMat4> = self
            .nodes
            .iter()
            .zip(trs.iter())
            .map(|(node, slot)| {
                if !slot.animated {
                    if let Some(m) = node.matrix {
                        return DMat4::from_cols_array(&m);
                    }
                }
                let q = DQuat::from_xyzw(slot.r[0], slot.r[1], slot.r[2], slot.r[3]);
                let q = if q.length_squared() > 0.0 { q.normalize() } else { DQuat::IDENTITY };
                DMat4::from_scale_rotation_translation(DVec3::from(slot.s), q, DVec3::from(slot.t))
            })
            .collect();

        // Compute world matrices iteratively with cycle guard so parent order in `nodes` does not matter.
        let mut worlds: Vec<Option<DMat4>> = vec![None; n];
        for i in 0..n {
            if worlds[i].is_some() {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = Some(i);
            while let Some(idx) = cur {
                if worlds[idx].is_some() || chain.contains(&idx) || chain.len() > 256 {
                    break;
                }
                chain.push(idx);
                cur = self.nodes[idx].parent.filter(|&p| p < n);
            }
            let mut acc = cur.and_then(|p| worlds[p]).unwrap_or(DMat4::IDENTITY);
            for &idx in chain.iter().rev() {
                acc *= locals[idx];
                worlds[idx] = Some(acc);
            }
        }

        for (node, world) in self.nodes.iter().zip(worlds.iter()) {
            let cols = world.unwrap_or(DMat4::IDENTITY).to_cols_array();
            for &inst_idx in &node.instances {
                if let Some(inst) = self.instances.get_mut(inst_idx) {
                    inst.transform = cols;
                }
            }
            if let Some(cam_idx) = node.camera {
                if let Some(cam) = self.cameras.get_mut(cam_idx) {
                    cam.world_transform = cols;
                }
            }
        }
        self.touch();
        true
    }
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
}
