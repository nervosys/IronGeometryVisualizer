//! URDF robots: links and joints as a node tree, visual geometry through igv's own readers, and joint motion on the
//! timeline.
//!
//! * Joint logs beside the robot (`<robot>.csv`, `<robot>_joints.csv` or `joint_states.csv`: a time column and one
//!   column per joint) play back as recorded.
//! * Without a log, a "joint sweep" clip moves every joint through its limits in turn, so the kinematics can be seen.
//! * `<mimic>` joints follow their master. Meshes are found through `package://`, `model://`, `file://` and relative
//!   paths; a missing mesh is reported in the provenance and leaves the rest of the robot intact.
//!
//! ROS recordings bring robots to life as well: see [`Robot::drive`], used by `ros.rs`.
//!
//! xacro must be expanded first (`xacro robot.urdf.xacro > robot.urdf`); igv says so instead of drawing half a robot.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glam::{DMat4, DQuat, DVec3, EulerRot};
use igv_scene::{
    AnimationChannel, AnimationClip, ChannelPath, Geometry, Instance, Interpolation, MeshData, PbrMaterial, Scene,
    SceneNode, srgb_to_linear,
};
use roxmltree::Node;

use crate::LoadError;
#[cfg(feature = "ros")]
use crate::capture::Pose;

const MAX_LINKS: usize = 20_000;
/// Largest rotation between two keyframes; slerp takes the short way round, so a full turn needs steps.
const MAX_STEP: f64 = 1.0;

pub(crate) fn is_urdf_hint(hint: &str) -> bool {
    hint.trim().trim_start_matches('.').eq_ignore_ascii_case("urdf")
}

pub(crate) fn is_urdf_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(is_urdf_hint)
}

fn floats<const N: usize>(s: Option<&str>, default: [f64; N]) -> [f64; N] {
    let v: Vec<f64> = s.unwrap_or("").split_ascii_whitespace().filter_map(|t| t.parse().ok()).collect();
    match <[f64; N]>::try_from(v) {
        Ok(a) if a.iter().all(|x| x.is_finite()) => a,
        _ => default,
    }
}

fn child<'a, 'i>(n: Node<'a, 'i>, tag: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.has_tag_name(tag))
}

/// `<origin xyz rpy>` as a transform (fixed-axis roll, pitch, yaw).
fn origin(n: Node) -> (DVec3, DQuat) {
    let Some(o) = child(n, "origin") else { return (DVec3::ZERO, DQuat::IDENTITY) };
    let [r, p, y] = floats(o.attribute("rpy"), [0.0; 3]);
    (DVec3::from(floats(o.attribute("xyz"), [0.0; 3])), DQuat::from_euler(EulerRot::ZYX, y, p, r))
}

#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Fixed,
    Turn,
    Slide,
}

struct Joint {
    name: String,
    motion: Motion,
    axis: DVec3,
    /// Limits of travel, in radians or metres.
    range: (f64, f64),
    /// Node moved by this joint.
    node: usize,
    mimic: Option<(String, f64, f64)>,
}

impl Joint {
    fn rest(&self) -> f64 {
        0.0f64.clamp(self.range.0, self.range.1)
    }

    fn path(&self) -> ChannelPath {
        if self.motion == Motion::Slide { ChannelPath::Translation } else { ChannelPath::Rotation }
    }

    fn value(&self, q: f64) -> Vec<f64> {
        match self.motion {
            Motion::Slide => (self.axis * q).to_array().to_vec(),
            _ => DQuat::from_axis_angle(self.axis, q).to_array().to_vec(),
        }
    }
}

/// Find a mesh named in a URDF. `package://name/rest` is looked up from the URDF's own ancestors: as a folder
/// `name` in one of them, or in the ancestor that is itself the package.
fn resolve(file: &str, base: &Path) -> Option<PathBuf> {
    // Robots also arrive inside recordings, so a name must not make this machine contact another one (`//host/share`).
    let plain = file.split_once("://").map_or(file, |(_, rest)| rest);
    if [plain, plain.split_once('/').map_or("", |(_, rest)| rest)]
        .iter()
        .any(|p| p.starts_with(['/', '\\']) && p[1..].starts_with(['/', '\\']))
    {
        return None;
    }
    let direct = |p: PathBuf| p.is_file().then_some(p);
    if let Some(rest) = file.strip_prefix("package://").or_else(|| file.strip_prefix("model://")) {
        let (pkg, rel) = rest.split_once('/')?;
        return base.ancestors().find_map(|a| direct(a.join(pkg).join(rel)).or_else(|| direct(a.join(rel))));
    }
    if let Some(p) = file.strip_prefix("file://") {
        // `file:///C:/x` on Windows keeps a slash in front of the drive.
        return direct(PathBuf::from(p)).or_else(|| direct(PathBuf::from(p.trim_start_matches('/'))));
    }
    direct(base.join(file))
}

fn push_tri_quad(m: &mut Vec<u32>, a: u32, b: u32, c: u32, d: u32) {
    m.extend_from_slice(&[a, b, c, a, c, d]);
}

fn box_mesh(size: [f64; 3]) -> MeshData {
    let (mut p, mut n, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for axis in 0..3 {
        for sign in [-1.0f64, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let b = p.len() as u32;
            for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let mut c = [0.0f64; 3];
                c[axis] = sign * 0.5 * size[axis];
                c[u] = su * sign * 0.5 * size[u];
                c[v] = sv * 0.5 * size[v];
                p.push(c.map(|x| x as f32));
                let mut nn = [0.0f32; 3];
                nn[axis] = sign as f32;
                n.push(nn);
            }
            push_tri_quad(&mut idx, b, b + 1, b + 2, b + 3);
        }
    }
    MeshData { name: "box".into(), positions: p, normals: Some(n), indices: idx, ..Default::default() }
}

/// Surface of revolution about Z from `(radius, z, normal radius, normal z)` rows, bottom to top.
fn revolve(name: &str, rows: &[[f64; 4]]) -> MeshData {
    const SEG: u32 = 48;
    let (mut p, mut n, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for r in rows {
        for i in 0..=SEG {
            let (s, c) = (std::f64::consts::TAU * f64::from(i) / f64::from(SEG)).sin_cos();
            p.push([(r[0] * c) as f32, (r[0] * s) as f32, r[1] as f32]);
            n.push([(r[2] * c) as f32, (r[2] * s) as f32, r[3] as f32]);
        }
    }
    for k in 0..rows.len() as u32 - 1 {
        // Two rows at the same place only change the normal (a hard edge).
        if rows[k as usize][..2] == rows[k as usize + 1][..2] {
            continue;
        }
        for i in 0..SEG {
            let a = k * (SEG + 1) + i;
            push_tri_quad(&mut idx, a, a + 1, a + SEG + 2, a + SEG + 1);
        }
    }
    MeshData { name: name.into(), positions: p, normals: Some(n), indices: idx, ..Default::default() }
}

fn cylinder(r: f64, l: f64) -> MeshData {
    let h = 0.5 * l;
    revolve(
        "cylinder",
        &[
            [0.0, -h, 0.0, -1.0],
            [r, -h, 0.0, -1.0],
            [r, -h, 1.0, 0.0],
            [r, h, 1.0, 0.0],
            [r, h, 0.0, 1.0],
            [0.0, h, 0.0, 1.0],
        ],
    )
}

fn sphere(r: f64) -> MeshData {
    let rows: Vec<[f64; 4]> = (0..=24)
        .map(|i| {
            let (s, c) = (std::f64::consts::PI * f64::from(i) / 24.0).sin_cos();
            [r * s, -r * c, s, -c]
        })
        .collect();
    revolve("sphere", &rows)
}

fn metres_per(unit: Option<&str>) -> f64 {
    match unit {
        Some("mm") => 1e-3,
        Some("cm") => 1e-2,
        Some("dm") => 0.1,
        Some("km") => 1e3,
        Some("in") => 0.0254,
        Some("ft") => 0.3048,
        _ => 1.0,
    }
}

struct Builder<'a> {
    scene: Scene,
    base: &'a Path,
    nested: &'a dyn Fn(&Path) -> Result<Scene, LoadError>,
    materials: HashMap<String, usize>,
    /// Meshes already loaded: a robot repeats its wheels and finger links.
    cache: HashMap<PathBuf, Option<Arc<Scene>>>,
}

impl Builder<'_> {
    fn material(&mut self, n: Node) -> Option<usize> {
        let name = n.attribute("name").unwrap_or("");
        let Some(c) = child(n, "color") else { return self.materials.get(name).copied() };
        let [r, g, b, a] = floats(c.attribute("rgba"), [0.8, 0.8, 0.8, 1.0]).map(|v: f64| v.clamp(0.0, 1.0));
        let lin = |v| srgb_to_linear(v) as f32;
        let i = self.scene.materials.len();
        self.scene.materials.push(PbrMaterial {
            name: name.into(),
            base_color: [lin(r), lin(g), lin(b), a as f32],
            roughness: 0.5,
            alpha_mode: if a < 1.0 { igv_scene::AlphaMode::Blend } else { igv_scene::AlphaMode::Opaque },
            ..Default::default()
        });
        if !name.is_empty() {
            self.materials.insert(name.into(), i);
        }
        Some(i)
    }

    /// Add geometry under link node `parent`. A node drives each instance, so its local placement is the node's matrix.
    fn place(&mut self, name: &str, parent: usize, local: DMat4, geometry: Geometry, material: Option<usize>) {
        let inst = self.scene.instances.len();
        self.scene.instances.push(Instance {
            name: name.into(),
            geometry,
            material,
            transform: DMat4::IDENTITY.to_cols_array(),
            visible: true,
            source_id: inst as u64 + 1,
        });
        self.scene.nodes.push(SceneNode {
            name: format!("{name} visual"),
            parent: Some(parent),
            matrix: Some(local.to_cols_array()),
            instances: vec![inst],
            ..Default::default()
        });
    }

    fn visual(&mut self, link: &str, node: usize, v: Node) {
        let Some(shape) = child(v, "geometry").and_then(|g| g.children().find(Node::is_element)) else { return };
        let (t, r) = origin(v);
        let at = DMat4::from_rotation_translation(r, t);
        let material = child(v, "material").and_then(|m| self.material(m));
        let num = |k: &str| shape.attribute(k).and_then(|s| s.trim().parse::<f64>().ok()).filter(|v| v.is_finite());
        let mesh = match shape.tag_name().name() {
            "box" => box_mesh(floats(shape.attribute("size"), [1.0; 3])),
            "cylinder" => cylinder(num("radius").unwrap_or(0.5), num("length").unwrap_or(1.0)),
            "sphere" => sphere(num("radius").unwrap_or(0.5)),
            "mesh" => {
                let file = shape.attribute("filename").unwrap_or("");
                let at = at * DMat4::from_scale(DVec3::from(floats(shape.attribute("scale"), [1.0; 3])));
                return self.mesh(link, node, at, file, material);
            }
            other => {
                self.scene.provenance.push(format!("link '{link}': <{other}> geometry is not supported"));
                return;
            }
        };
        self.scene.meshes.push(Arc::new(mesh));
        let g = Geometry::Mesh(self.scene.meshes.len() - 1);
        self.place(link, node, at, g, material);
    }

    fn mesh(&mut self, link: &str, node: usize, at: DMat4, file: &str, material: Option<usize>) {
        let Some(path) = resolve(file, self.base) else {
            self.scene.provenance.push(format!("link '{link}': mesh {file} not found"));
            return;
        };
        if !self.cache.contains_key(&path) {
            // A robot mesh that is itself a robot could recurse for ever.
            let loaded = if is_urdf_path(&path) {
                None
            } else {
                (self.nested)(&path)
                    .map_err(|e| {
                        self.scene.provenance.push(format!("link '{link}': {e}"));
                    })
                    .ok()
            };
            // Geometry goes into the scene once; each use adds only instances.
            let entry = loaded.map(|mut s| {
                let (m0, p0) = (self.scene.meshes.len(), self.scene.points.len());
                let mat0 = self.scene.materials.len();
                let instances = std::mem::take(&mut s.instances);
                let units = s.units.clone();
                let (nodes, cams) = (std::mem::take(&mut s.nodes), std::mem::take(&mut s.cameras));
                drop((nodes, cams));
                s.animations.clear();
                s.lights.clear();
                s.skins.clear();
                s.morphs.clear();
                s.provenance.clear();
                let mut keep = Scene::new("mesh");
                keep.units = units;
                keep.instances = instances
                    .into_iter()
                    .filter_map(|mut i| {
                        i.geometry = match i.geometry {
                            Geometry::Mesh(k) => Geometry::Mesh(k + m0),
                            Geometry::Points(k) => Geometry::Points(k + p0),
                            Geometry::Splats(_) | Geometry::Field(_) => return None,
                        };
                        i.material = i.material.map(|m| m + mat0);
                        Some(i)
                    })
                    .collect();
                self.scene.merge(s);
                Arc::new(keep)
            });
            self.cache.insert(path.clone(), entry);
        }
        let Some(part) = self.cache[&path].clone() else { return };
        // COLLADA declares its unit and ROS applies it; STL and OBJ are taken as metres.
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let k = if ext == "dae" { metres_per(part.units.as_deref()) } else { 1.0 };
        // As in RViz, a mesh that brings its own materials (COLLADA, OBJ, glTF) keeps them.
        let own = matches!(ext.as_str(), "dae" | "obj" | "gltf" | "glb");
        for i in part.instances.iter().filter(|i| i.visible) {
            let mat = if own { i.material.or(material) } else { material.or(i.material) };
            self.place(link, node, at * DMat4::from_scale(DVec3::splat(k)) * i.matrix(), i.geometry, mat);
        }
    }
}

/// A robot at rest.
pub(crate) struct Robot {
    pub scene: Scene,
    joints: Vec<Joint>,
    /// Links are the first nodes of the scene.
    links: usize,
}

/// Parse a robot whose mesh paths are relative to `base`. `what` names it in errors.
pub(crate) fn build(
    what: &str,
    base: &Path,
    bytes: &[u8],
    nested: &dyn Fn(&Path) -> Result<Scene, LoadError>,
) -> Result<Robot, LoadError> {
    let err = |m: String| LoadError::Parse(format!("{what}: {m}"));
    let text = std::str::from_utf8(bytes).map_err(|_| err("not UTF-8 text".into()))?;
    let doc = roxmltree::Document::parse(text).map_err(|e| err(e.to_string()))?;
    let robot = doc.root_element();
    if !robot.has_tag_name("robot") {
        return Err(err("the root element is not <robot>".into()));
    }
    if robot.descendants().any(|n| n.tag_name().namespace().is_some_and(|ns| ns.contains("xacro"))) {
        return Err(err("this is a xacro template; expand it first: xacro robot.urdf.xacro > robot.urdf".into()));
    }
    let mut b = Builder {
        scene: Scene::new(robot.attribute("name").unwrap_or("robot")),
        base,
        nested,
        materials: HashMap::new(),
        cache: HashMap::new(),
    };
    b.scene.metadata.insert("format".into(), "URDF robot".into());
    b.scene.metadata.insert("up".into(), "+z".into());
    b.scene.units = Some("m".into());

    for m in robot.children().filter(|n| n.has_tag_name("material")) {
        b.material(m);
    }
    let mut links: HashMap<&str, usize> = HashMap::new();
    let elements: Vec<Node> = robot.children().filter(|n| n.has_tag_name("link")).collect();
    if elements.is_empty() || elements.len() > MAX_LINKS {
        return Err(err(format!("{} links (expected 1 to {MAX_LINKS})", elements.len())));
    }
    for l in &elements {
        let name = l.attribute("name").unwrap_or("");
        links.insert(name, b.scene.nodes.len());
        b.scene.nodes.push(SceneNode { name: name.into(), ..Default::default() });
    }

    let mut joints: Vec<Joint> = Vec::new();
    for j in robot.children().filter(|n| n.has_tag_name("joint")) {
        let name = j.attribute("name").unwrap_or("").to_string();
        let end = |tag| child(j, tag).and_then(|n| n.attribute("link")).and_then(|l| links.get(l)).copied();
        let (Some(parent), Some(node)) = (end("parent"), end("child")) else {
            b.scene.provenance.push(format!("joint '{name}' names a link that does not exist"));
            continue;
        };
        if b.scene.nodes[node].parent.is_some() || parent == node {
            b.scene.provenance.push(format!("joint '{name}': its child link already has a parent; ignored"));
            continue;
        }
        let kind = j.attribute("type").unwrap_or("fixed");
        let motion = match kind {
            "revolute" | "continuous" => Motion::Turn,
            "prismatic" => Motion::Slide,
            _ => Motion::Fixed,
        };
        if matches!(kind, "floating" | "planar") {
            b.scene.provenance.push(format!("joint '{name}': {kind} joints are held at their origin"));
        }
        // The joint's fixed placement and its motion are two nodes, so that animating one leaves the other alone.
        let (t, r) = origin(j);
        let frame = b.scene.nodes.len();
        b.scene.nodes.push(SceneNode {
            name: name.clone(),
            parent: Some(parent),
            translation: t.to_array(),
            rotation: r.to_array(),
            ..Default::default()
        });
        b.scene.nodes[node].parent = Some(frame);
        let axis = child(j, "axis").map_or([1.0, 0.0, 0.0], |a| floats(a.attribute("xyz"), [1.0, 0.0, 0.0]));
        let limit = |k: &str| child(j, "limit").and_then(|l| l.attribute(k)).and_then(|s| s.trim().parse::<f64>().ok());
        let turn = std::f64::consts::PI;
        let (lo, hi) = match (kind, limit("lower"), limit("upper")) {
            ("continuous", ..) => (-turn, turn),
            (_, lo, hi) => (lo.unwrap_or(0.0), hi.unwrap_or(0.0)),
        };
        let range = if lo.is_finite() && hi.is_finite() && lo <= hi { (lo, hi) } else { (0.0, 0.0) };
        let mimic = child(j, "mimic").and_then(|m| {
            let f = |k: &str, d| m.attribute(k).and_then(|s| s.trim().parse().ok()).unwrap_or(d);
            Some((m.attribute("joint")?.to_string(), f("multiplier", 1.0), f("offset", 0.0)))
        });
        let axis = DVec3::from(axis).try_normalize().unwrap_or(DVec3::X);
        joints.push(Joint { name, motion, axis, range, node, mimic });
    }
    for l in &elements {
        let name = l.attribute("name").unwrap_or("");
        for v in l.children().filter(|n| n.has_tag_name("visual")) {
            b.visual(name, links[name], v);
        }
    }

    // Rest pose: every joint at zero, or at the nearest value its limits allow.
    let mut s = b.scene;
    for (i, j) in joints.iter().enumerate().filter(|(_, j)| j.motion != Motion::Fixed) {
        let v = j.value(follow(&joints, i, &|k| joints[k].rest()));
        match j.motion {
            Motion::Slide => s.nodes[j.node].translation = [v[0], v[1], v[2]],
            _ => s.nodes[j.node].rotation = [v[0], v[1], v[2], v[3]],
        }
    }
    Ok(Robot { scene: s, joints, links: elements.len() })
}

/// Joint positions over time, `(seconds, radians or metres)` in time order, by joint name.
#[cfg(feature = "ros")]
pub(crate) type Tracks = HashMap<String, Vec<(f64, f64)>>;

#[cfg(feature = "ros")]
impl Robot {
    pub fn is_link(&self, name: &str) -> bool {
        self.scene.nodes[..self.links].iter().any(|n| n.name == name)
    }

    pub fn links(&self) -> impl Iterator<Item = &str> {
        self.scene.nodes[..self.links].iter().map(|n| n.name.as_str())
    }

    /// Move the joints as recorded: by their `tracks` where there are any, else by the poses `tf` has of the joint's
    /// child link in its parent link, `tf(child, parent)`. Returns the motion and how many joints each way moved.
    pub fn drive(
        &self,
        tracks: &Tracks,
        tf: &dyn Fn(&str, &str) -> Option<Vec<Pose>>,
    ) -> (Vec<AnimationChannel>, [usize; 2]) {
        let (mut channels, mut count) = (Vec::new(), [0; 2]);
        let nodes = &self.scene.nodes;
        for (i, j) in self.joints.iter().enumerate().filter(|(_, j)| j.motion != Motion::Fixed) {
            // A joint that is not recorded itself follows the one it mimics.
            let own = tracks.get(&j.name).map(|t| (t, false));
            if let Some((track, mimics)) =
                own.or_else(|| Some((tracks.get(&self.joints[master(&self.joints, i)].name)?, true)))
            {
                let times: Vec<f64> = track.iter().map(|s| s.0).collect();
                let q: Vec<f64> =
                    track.iter().map(|s| if mimics { follow(&self.joints, i, &|_| s.1) } else { s.1 }).collect();
                channels.push(channel(j, &times, &q));
                count[0] += 1;
                continue;
            }
            let Some(frame) = nodes[j.node].parent.map(|f| &nodes[f]) else { continue };
            let Some(parent) = frame.parent.map(|p| &nodes[p]) else { continue };
            let Some(poses) = tf(&nodes[j.node].name, &parent.name) else { continue };
            let still =
                DMat4::from_rotation_translation(DQuat::from_array(frame.rotation), DVec3::from(frame.translation));
            channels.extend(pose_channels(j.node, &poses, still.inverse(), DMat4::IDENTITY));
            count[1] += 1;
        }
        (channels, count)
    }

    /// Put the robot where `link` was recorded. Moves the link's root, with the joints between them at rest.
    pub fn place(&mut self, link: &str, poses: &[Pose]) -> Vec<AnimationChannel> {
        self.scene.evaluate_animation(&[], 0.0);
        let nodes = &mut self.scene.nodes;
        let Some(at) = nodes[..self.links].iter().position(|n| n.name == link) else { return Vec::new() };
        let mut root = at;
        for _ in 0..nodes.len() {
            let Some(p) = nodes[root].parent else { break };
            root = p;
        }
        let world = |i: usize| nodes[i].world_transform.map_or(DMat4::IDENTITY, |m| DMat4::from_cols_array(&m));
        let back = world(at).inverse() * world(root);
        let channels = pose_channels(root, poses, DMat4::IDENTITY, back);
        for c in &channels {
            // Also where it rests while no animation plays.
            match c.path {
                ChannelPath::Translation => nodes[root].translation.copy_from_slice(&c.values[..3]),
                _ => nodes[root].rotation.copy_from_slice(&c.values[..4]),
            }
        }
        channels
    }
}

/// Keyframes that give `node` the transforms `before * pose * after`.
#[cfg(feature = "ros")]
fn pose_channels(node: usize, poses: &[Pose], before: DMat4, after: DMat4) -> Vec<AnimationChannel> {
    if poses.is_empty() {
        return Vec::new();
    }
    let (mut t, mut r) = (Vec::with_capacity(poses.len() * 3), Vec::with_capacity(poses.len() * 4));
    for p in poses {
        let (_, rot, pos) = (before * p.matrix() * after).to_scale_rotation_translation();
        t.extend(pos.to_array());
        r.extend(rot.to_array());
    }
    let times: Vec<f64> = poses.iter().map(|p| p.time).collect();
    let channel =
        |path, values, times| AnimationChannel { node, path, interpolation: Interpolation::Linear, times, values };
    vec![channel(ChannelPath::Translation, t, times.clone()), channel(ChannelPath::Rotation, r, times)]
}

pub(crate) fn load(
    path: &Path,
    bytes: &[u8],
    nested: &dyn Fn(&Path) -> Result<Scene, LoadError>,
) -> Result<Scene, LoadError> {
    let base = path.parent().unwrap_or(Path::new("."));
    let Robot { scene: mut s, joints, links } = build(&path.display().to_string(), base, bytes, nested)?;
    let moving = joints.iter().filter(|j| j.motion != Motion::Fixed).count();
    let stem = path.file_stem().and_then(|v| v.to_str()).unwrap_or("robot");
    let log = [format!("{stem}.csv"), format!("{stem}_joints.csv"), "joint_states.csv".into()]
        .into_iter()
        .map(|f| base.join(f))
        .find(|p| p.is_file());
    let mut played = false;
    if let Some(p) = log {
        let clip = std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| joint_log(&t, &joints));
        match clip {
            Ok(c) => {
                s.provenance.push(format!("joint motion from {} ({:.2} s)", p.display(), c.duration));
                s.animations.push(c);
                played = true;
            }
            Err(e) => s.provenance.push(format!("joint log {} not used: {e}", p.display())),
        }
    }
    if !played && let Some(c) = sweep(&joints) {
        s.animations.push(c);
    }
    s.provenance.insert(
        0,
        format!("loaded {} as URDF ({} links, {} joints, {moving} movable)", path.display(), links, joints.len()),
    );
    s.metadata.insert("links".into(), links.to_string());
    s.metadata.insert("joints".into(), joints.len().to_string());
    s.evaluate_animation(&[], 0.0);
    s.touch();
    Ok(s)
}

/// Value of joint `j` when `master` has the values in `q`, following a chain of mimics.
fn follow(joints: &[Joint], j: usize, q: &dyn Fn(usize) -> f64) -> f64 {
    let (mut k, mut scale, mut offset) = (j, 1.0, 0.0);
    // A cycle of mimics ends after as many steps as there are joints.
    for _ in 0..joints.len() {
        let Some((of, m, o)) = &joints[k].mimic else { break };
        let Some(next) = joints.iter().position(|x| x.name == *of) else { break };
        offset += scale * o;
        scale *= m;
        k = next;
    }
    scale * q(k) + offset
}

/// The joint that `j` mimics in the end; itself when it mimics none.
fn master(joints: &[Joint], j: usize) -> usize {
    let mut root = j;
    for _ in 0..joints.len() {
        let Some((of, ..)) = &joints[root].mimic else { break };
        let Some(n) = joints.iter().position(|x| x.name == *of) else { break };
        root = n;
    }
    root
}

/// Turn one track of joint values into keyframes, adding steps where a rotation would otherwise take the short way.
fn channel(j: &Joint, times: &[f64], q: &[f64]) -> AnimationChannel {
    let (mut t, mut v) = (Vec::with_capacity(times.len()), Vec::new());
    for i in 0..times.len() {
        if i > 0 && j.motion == Motion::Turn {
            let steps = ((q[i] - q[i - 1]).abs() / MAX_STEP).ceil().clamp(1.0, 1000.0) as usize;
            for s in 1..steps {
                let f = s as f64 / steps as f64;
                t.push(times[i - 1] + f * (times[i] - times[i - 1]));
                v.extend(j.value(q[i - 1] + f * (q[i] - q[i - 1])));
            }
        }
        t.push(times[i]);
        v.extend(j.value(q[i]));
    }
    AnimationChannel { node: j.node, path: j.path(), interpolation: Interpolation::Linear, times: t, values: v }
}

/// Every joint in turn: rest, lower limit, upper limit, rest, two seconds each.
fn sweep(joints: &[Joint]) -> Option<AnimationClip> {
    let free: Vec<usize> = (0..joints.len())
        .filter(|&i| {
            joints[i].motion != Motion::Fixed && joints[i].mimic.is_none() && joints[i].range.0 < joints[i].range.1
        })
        .collect();
    if free.is_empty() {
        return None;
    }
    let slot = |i: usize| free.iter().position(|&f| f == i);
    let mut channels = Vec::new();
    for (i, j) in joints.iter().enumerate().filter(|(_, j)| j.motion != Motion::Fixed) {
        let root = master(joints, i);
        let Some(k) = slot(root) else { continue };
        let m = &joints[root];
        let t0 = 2.0 * k as f64;
        let times = [t0, t0 + 0.5, t0 + 1.5, t0 + 2.0];
        let q = [m.rest(), m.range.0, m.range.1, m.rest()].map(|v| follow(joints, i, &|_| v));
        channels.push(channel(j, &times, &q));
    }
    Some(AnimationClip { name: "joint sweep".into(), channels, duration: 2.0 * free.len() as f64 })
}

/// A joint log: a header naming a time column and joints, then one row per sample. Times in nanoseconds (ROS stamps)
/// are recognised by their size.
fn joint_log(text: &str, joints: &[Joint]) -> Result<AnimationClip, String> {
    let split = |l: &str| -> Vec<String> {
        l.split([',', ';', '\t']).map(|t| t.trim().trim_matches('"').to_string()).collect()
    };
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let header = split(lines.next().ok_or("empty file")?.trim_start_matches('#'));
    let time = header
        .iter()
        .position(|h| matches!(h.to_ascii_lowercase().as_str(), "t" | "time" | "timestamp" | "stamp" | "sec"))
        .ok_or("no time column")?;
    // ROS exports prefix the joint name (`position.elbow`, `/joint_states/elbow/position`).
    let column: Vec<Option<usize>> = joints
        .iter()
        .map(|j| {
            header.iter().position(|h| *h == j.name).or_else(|| {
                header.iter().position(|h| {
                    h.split(['.', '/']).any(|p| p == j.name) && !h.contains("velocity") && !h.contains("effort")
                })
            })
        })
        .collect();
    if column.iter().all(Option::is_none) {
        return Err("no column is named after a joint".into());
    }
    let mut rows: Vec<Vec<f64>> = lines
        .map(|l| split(l).iter().map(|v| v.parse().unwrap_or(f64::NAN)).collect::<Vec<f64>>())
        .filter(|r| r.get(time).is_some_and(|t| t.is_finite()))
        .collect();
    if rows.is_empty() {
        return Err("no samples".into());
    }
    rows.sort_by(|a, b| a[time].total_cmp(&b[time]));
    let unit = if rows[0][time].abs() > 1e15 { 1e-9 } else { 1.0 };
    let t0 = rows[0][time];
    let times: Vec<f64> = rows.iter().map(|r| (r[time] - t0) * unit).collect();
    let mut channels = Vec::new();
    for (i, j) in joints.iter().enumerate().filter(|(_, j)| j.motion != Motion::Fixed) {
        // A gap in a column holds the last value seen.
        let mut last = joints.iter().map(Joint::rest).collect::<Vec<_>>();
        let mut seen = false;
        let q: Vec<f64> = rows
            .iter()
            .map(|r| {
                let own = column[i].is_some();
                let v = |k: usize| column[k].and_then(|c| r.get(c)).copied().filter(|v| v.is_finite());
                for (k, held) in last.iter_mut().enumerate() {
                    if let Some(x) = v(k) {
                        *held = x;
                        seen = true;
                    }
                }
                if own { last[i] } else { follow(joints, i, &|k| last[k]) }
            })
            .collect();
        if seen && (column[i].is_some() || j.mimic.is_some()) {
            channels.push(channel(j, &times, &q));
        }
    }
    Ok(AnimationClip { name: "joint log".into(), channels, duration: *times.last().unwrap_or(&0.0) })
}

#[cfg(test)]
mod tests {
    use igv_scene::Loader as _;

    use super::*;

    const ARM: &str = r#"<robot name="arm">
      <material name="red"><color rgba="1 0 0 1"/></material>
      <link name="base"><visual><geometry><box size="2 4 6"/></geometry><material name="red"/></visual></link>
      <link name="upper"><visual><origin xyz="0 0 1"/><geometry><mesh filename="package://arm/tri.obj" scale="2 2 2"/></geometry></visual>
        <visual><geometry><mesh filename="package://arm/none.stl"/></geometry></visual></link>
      <link name="hand"><visual><geometry><sphere radius="0.5"/></geometry></visual></link>
      <link name="finger"><visual><geometry><cylinder radius="0.5" length="2"/></geometry></visual></link>
      <joint name="shoulder" type="revolute"><parent link="base"/><child link="upper"/>
        <origin xyz="0 0 3" rpy="0 0 1.5707963267948966"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
      <joint name="reach" type="prismatic"><parent link="upper"/><child link="hand"/>
        <origin xyz="5 0 0"/><axis xyz="1 0 0"/><limit lower="0.5" upper="2"/></joint>
      <joint name="grip" type="prismatic"><parent link="hand"/><child link="finger"/>
        <axis xyz="0 0 1"/><limit lower="0" upper="9"/><mimic joint="reach" multiplier="2" offset="1"/></joint>
    </robot>"#;

    fn setup(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("igv-urdf-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("arm/urdf")).unwrap();
        std::fs::write(d.join("arm/tri.obj"), "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        std::fs::write(d.join("arm/urdf/arm.urdf"), ARM).unwrap();
        d
    }

    fn open(p: &Path) -> Scene {
        crate::ConverterLoader::new().load_with_options(p, None, &Default::default()).unwrap()
    }

    fn at(s: &Scene, node: &str) -> DVec3 {
        let n = s.nodes.iter().find(|n| n.name == node).unwrap();
        DMat4::from_cols_array(&n.world_transform.unwrap()).w_axis.truncate()
    }

    #[test]
    fn robot_loads_at_rest_and_sweeps_its_limits() {
        let d = setup("rest");
        let mut s = open(&d.join("arm/urdf/arm.urdf"));
        // Box, mesh, sphere, cylinder; the missing mesh is only a note.
        assert_eq!(s.instances.len(), 4, "{:?}", s.provenance);
        assert!(s.provenance.iter().any(|p| p.contains("none.stl not found")));
        assert_eq!(s.materials[s.instances[0].material.unwrap()].base_color, [1.0, 0.0, 0.0, 1.0]);
        // The shoulder frame is turned 90 degrees, so reaching along X goes along world Y: 5 + rest value 0.5.
        assert!(at(&s, "hand").distance(DVec3::new(0.0, 5.5, 3.0)) < 1e-9, "{}", at(&s, "hand"));
        // mimic: 2 * 0.5 + 1.
        assert!(at(&s, "finger").distance(DVec3::new(0.0, 5.5, 5.0)) < 1e-9);
        assert_eq!((s.animations[0].name.as_str(), s.animations[0].duration), ("joint sweep", 4.0));
        // Shoulder at its upper limit, 3 rad, at 1.5 s; halfway there at 1 s it passes zero, not the far side.
        s.evaluate_animation(&[0], 1.0);
        assert!(at(&s, "hand").distance(DVec3::new(0.0, 5.5, 3.0)) < 1e-6, "{}", at(&s, "hand"));
        s.evaluate_animation(&[0], 3.5);
        assert!(at(&s, "hand").distance(DVec3::new(0.0, 7.0, 3.0)) < 1e-6);
        assert!(at(&s, "finger").distance(DVec3::new(0.0, 7.0, 8.0)) < 1e-6);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn joint_log_drives_the_robot() {
        let d = setup("log");
        std::fs::write(
            d.join("arm/urdf/joint_states.csv"),
            "time,position.shoulder,reach\n5,0,1\n6,1.5707963267948966,1\n7,,2\n",
        )
        .unwrap();
        let mut s = open(&d.join("arm/urdf/arm.urdf"));
        assert_eq!((s.animations[0].name.as_str(), s.animations[0].duration), ("joint log", 2.0));
        s.evaluate_animation(&[0], 2.0);
        // Shoulder holds a quarter turn (plus the frame's own): reach 5 + 2 now points along -X.
        assert!(at(&s, "hand").distance(DVec3::new(-7.0, 0.0, 3.0)) < 1e-6, "{}", at(&s, "hand"));
        assert!(at(&s, "finger").distance(DVec3::new(-7.0, 0.0, 8.0)) < 1e-6);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn hostile_robots_do_not_hang_or_panic() {
        let nested = |_: &Path| -> Result<Scene, LoadError> { Err(LoadError::Parse("no".into())) };
        let go = |t: &str| load(Path::new("x.urdf"), t.as_bytes(), &nested);
        // Links in a cycle, a mimic cycle, a joint to nowhere.
        let s = go(r#"<robot><link name="a"/><link name="b"/>
            <joint name="p" type="continuous"><parent link="a"/><child link="b"/><mimic joint="q"/></joint>
            <joint name="q" type="continuous"><parent link="b"/><child link="a"/><mimic joint="p"/></joint>
            <joint name="r"><parent link="a"/><child link="zz"/></joint></robot>"#);
        assert!(s.unwrap().provenance.iter().any(|p| p.contains("does not exist")));
        assert!(go("<robot/>").is_err());
        assert!(go("<sdf/>").is_err());
        let x = go(r#"<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><link name="a"/><xacro:arm/></robot>"#);
        assert!(x.unwrap_err().to_string().contains("xacro"));
    }

    /// Primitive solids are closed and wound outwards: their signed volume is the exact one within faceting error.
    #[test]
    fn primitives_have_outward_faces() {
        let volume = |m: &MeshData| -> f64 {
            m.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| {
                    let p = t.map(|i| glam::Vec3::from(m.positions[i as usize]).as_dvec3());
                    p[0].dot(p[1].cross(p[2])) / 6.0
                })
                .sum()
        };
        let pi = std::f64::consts::PI;
        for (m, v) in [(box_mesh([2.0, 4.0, 6.0]), 48.0), (cylinder(0.5, 2.0), 0.5 * pi), (sphere(1.0), 4.0 * pi / 3.0)]
        {
            assert!((volume(&m) / v - 1.0).abs() < 0.02, "{}: {} vs {v}", m.name, volume(&m));
        }
    }
}
