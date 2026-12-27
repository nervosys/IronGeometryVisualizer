//! Spatial-capture geometry F3D does not read: SLAM/VIO trajectories, pose graphs and camera rigs.
//!
//! * TUM trajectories (`t x y z qx qy qz qw`), KITTI odometry poses (3x4 row-major per line, `times.txt` beside them
//!   when present) and EuRoC/ASL ground-truth CSV (`ns, p, q(wxyz)`, velocities kept as a scalar);
//! * g2o pose graphs (SE2 and SE3 vertices; odometry and loop-closure edges drawn apart);
//! * COLMAP sparse models, text and binary (`cameras`, `images`, `points3D`);
//! * NeRF camera rigs (`transforms.json` of instant-ngp and nerfstudio), with the point cloud it names;
//! * KITTI and nuScenes Velodyne sweeps (`x y z intensity` as raw `f32`).
//!
//! Every pose sequence becomes a line strip coloured along time, a camera or axes marker that follows the path on
//! the timeline, and one selectable camera per frame where the format describes cameras.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{DMat3, DMat4, DQuat, DVec3};
use igv_scene::{
    AnimationChannel, AnimationClip, ChannelPath, Interpolation, MeshData, PbrMaterial, PointData, ScalarArray,
    ScalarLocation, Scene, SceneCamera, SceneNode, Texture,
};
use rayon::prelude::*;
use serde_json::Value;

use crate::{LoadError, map_io};

/// Longest pose list accepted from one file.
const MAX_POSES: usize = 5_000_000;
/// Line strips a trajectory is split into, so that each can take its own colour.
const TIME_BANDS: usize = 48;
/// Most frusta drawn, and most image thumbnails decoded, for one rig.
const MAX_FRUSTA: usize = 2000;
const MAX_THUMBNAILS: usize = 64;
const THUMBNAIL_PX: u32 = 160;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Tum,
    Kitti,
    Euroc,
    G2o,
    ColmapText,
    ColmapBinary,
    Transforms,
    Velodyne,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Tum => "TUM trajectory",
            Self::Kitti => "KITTI poses",
            Self::Euroc => "EuRoC ground truth",
            Self::G2o => "g2o pose graph",
            Self::ColmapText | Self::ColmapBinary => "COLMAP sparse model",
            Self::Transforms => "NeRF camera rig",
            Self::Velodyne => "Velodyne sweep",
        }
    }
}

/// Kind named by `--force-reader`.
pub(crate) fn kind_for_hint(hint: &str) -> Option<Kind> {
    Some(match hint.trim().trim_start_matches('.').to_ascii_lowercase().as_str() {
        "tum" => Kind::Tum,
        "kitti" => Kind::Kitti,
        "euroc" | "asl" => Kind::Euroc,
        "g2o" => Kind::G2o,
        "colmap" => Kind::ColmapBinary,
        "nerf" | "transforms" => Kind::Transforms,
        "velodyne" => Kind::Velodyne,
        _ => return None,
    })
}

fn ext_of(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

fn numbers(line: &str) -> Option<Vec<f64>> {
    line.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().ok())
        .collect()
}

fn data_lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('%'))
}

fn unit_quat(q: &[f64]) -> bool {
    let n: f64 = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    (n - 1.0).abs() < 0.02
}

fn is_rotation(m: DMat3) -> bool {
    (m * m.transpose()).abs_diff_eq(DMat3::IDENTITY, 0.02) && m.determinant() > 0.0
}

/// Kind of a file by its name and, where the extension is shared with other formats, its first lines.
pub(crate) fn detect(path: &Path) -> Option<Kind> {
    let ext = ext_of(path);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let colmap = matches!(stem.as_str(), "cameras" | "images" | "points3d");
    match ext.as_str() {
        "tum" => return Some(Kind::Tum),
        "kitti" => return Some(Kind::Kitti),
        "g2o" => return Some(Kind::G2o),
        "bin" if colmap => return Some(Kind::ColmapBinary),
        "txt" if colmap => return Some(Kind::ColmapText),
        "txt" | "csv" | "json" | "bin" => {}
        _ => return None,
    }
    let head = read_head(path, 64 * 1024)?;
    match ext.as_str() {
        "bin" => (!crate::lidar_bin::looks_like_terrascan_bin(&head) && looks_like_velodyne(path, &head))
            .then_some(Kind::Velodyne),
        "json" => {
            let t = String::from_utf8_lossy(&head);
            (stem.starts_with("transforms") || (t.contains("\"frames\"") && t.contains("\"transform_matrix\"")))
                .then_some(Kind::Transforms)
        }
        _ => sniff_text(&String::from_utf8_lossy(&head)),
    }
}

fn read_head(path: &Path, n: u64) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut v = Vec::new();
    std::fs::File::open(path).ok()?.take(n).read_to_end(&mut v).ok()?;
    Some(v)
}

/// Trajectory format of a text file, judged on its first rows: column count plus a valid rotation in each.
pub(crate) fn sniff_text(head: &str) -> Option<Kind> {
    // The last line of a partial read may be cut short, so it does not count unless it is the only one.
    let mut rows: Vec<&str> = data_lines(head).take(5).collect();
    if rows.len() > 1 {
        rows.pop();
    }
    let mut rows: Vec<Vec<f64>> = rows.iter().filter_map(|l| numbers(l)).collect();
    rows.retain(|r| !r.is_empty());
    let first = rows.first()?;
    let n = first.len();
    if rows.iter().any(|r| r.len() != n) {
        return None;
    }
    if n == 12 && rows.iter().all(|r| is_rotation(kitti_pose(r).0)) {
        return Some(Kind::Kitti);
    }
    if n >= 8 && first[0] > 1.0e15 && rows.iter().all(|r| unit_quat(&r[4..8])) {
        return Some(Kind::Euroc);
    }
    (n == 8 && rows.iter().all(|r| unit_quat(&r[4..8]))).then_some(Kind::Tum)
}

fn velodyne_floats(path: &Path) -> usize {
    // nuScenes sweeps (`*.pcd.bin`) add a ring index.
    if path.to_string_lossy().to_ascii_lowercase().ends_with(".pcd.bin") { 5 } else { 4 }
}

fn looks_like_velodyne(path: &Path, head: &[u8]) -> bool {
    let rec = velodyne_floats(path) * 4;
    let len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if len == 0 || !len.is_multiple_of(rec as u64) || head.len() < rec {
        return false;
    }
    let mut spread = false;
    for r in head.chunks_exact(rec).take(512) {
        let v: Vec<f32> = r.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        // Real sweeps stay within lidar range; other binary data read as floats almost never does.
        if !v.iter().all(|x| x.is_finite()) || v[..3].iter().any(|x| x.abs() > 500.0) || !(0.0..=255.0).contains(&v[3])
        {
            return false;
        }
        spread |= v[..3].iter().any(|x| x.abs() > 0.1);
    }
    spread
}

/// Which way a pose's own axes point.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Marker {
    /// A camera with +Z forward and +Y down (computer-vision convention).
    CvCamera,
    /// A camera with -Z forward and +Y up (OpenGL and glTF convention).
    GlCamera,
    /// A body frame: drawn as axes.
    Body,
}

/// Camera intrinsics reduced to what the frustum needs: half extents at unit depth.
#[derive(Clone, Copy)]
pub(crate) struct Lens {
    hx: f64,
    hy: f64,
}

impl Lens {
    pub(crate) const DEFAULT: Self = Self { hx: 0.6, hy: 0.4 };

    fn new(w: f64, h: f64, fx: f64, fy: f64) -> Self {
        let l = Self { hx: 0.5 * w / fx, hy: 0.5 * h / fy };
        if l.hx.is_finite() && l.hy.is_finite() && l.hx > 1e-6 && l.hy > 1e-6 && l.hx < 1e3 && l.hy < 1e3 {
            l
        } else {
            Self::DEFAULT
        }
    }
}

pub(crate) struct Pose {
    pub(crate) time: f64,
    pub(crate) pos: DVec3,
    pub(crate) rot: DQuat,
}

impl Pose {
    pub(crate) fn matrix(&self) -> DMat4 {
        DMat4::from_rotation_translation(self.rot, self.pos)
    }
}

/// Time ramp (blue, cyan, green, yellow, red), linear RGB.
pub(crate) fn ramp(t: f64) -> [f32; 3] {
    const C: [[f32; 3]; 5] =
        [[0.05, 0.12, 0.85], [0.0, 0.6, 0.85], [0.1, 0.75, 0.15], [0.95, 0.75, 0.05], [0.9, 0.08, 0.05]];
    let x = (t.clamp(0.0, 1.0) * 4.0) as f32;
    let i = (x as usize).min(3);
    let f = x - i as f32;
    std::array::from_fn(|k| C[i][k] * (1.0 - f) + C[i + 1][k] * f)
}

fn relative(p: DVec3, o: DVec3) -> [f32; 3] {
    (p - o).as_vec3().to_array()
}

fn lines(name: &str, origin: DVec3, positions: Vec<[f32; 3]>, lines: Vec<u32>, color: [f32; 3]) -> MeshData {
    MeshData {
        name: name.into(),
        origin: origin.to_array(),
        positions,
        lines,
        line_color: Some(color),
        ..Default::default()
    }
}

/// Frustum outline of a camera at unit size, in the camera's own axes: apex, image rectangle and an "up" tick.
fn frustum(marker: Marker, lens: Lens, size: f64) -> ([DVec3; 7], [u32; 20]) {
    let (sz, sy) = if marker == Marker::GlCamera { (-1.0, 1.0) } else { (1.0, -1.0) };
    let c = |x: f64, y: f64| DVec3::new(x * lens.hx, y * lens.hy * sy, sz) * size;
    (
        [DVec3::ZERO, c(-1.0, 1.0), c(1.0, 1.0), c(1.0, -1.0), c(-1.0, -1.0), c(0.0, 1.35), c(0.0, 1.0)],
        [0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1, 1, 5, 5, 2],
    )
}

fn diagonal(points: impl Iterator<Item = DVec3>) -> f64 {
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for p in points.filter(|p| p.is_finite()) {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let d = (hi - lo).length();
    if d.is_finite() { d } else { 0.0 }
}

/// Draw the path itself: line strips coloured along time, each with a `Time` scalar.
pub(crate) fn add_path(scene: &mut Scene, poses: &[Pose]) {
    if poses.len() < 2 {
        return;
    }
    let o = poses[0].pos;
    let bands = TIME_BANDS.min(poses.len() - 1);
    let t0 = poses[0].time;
    for b in 0..bands {
        let (s, e) = (b * (poses.len() - 1) / bands, (b + 1) * (poses.len() - 1) / bands);
        let run = &poses[s..=e];
        let positions = run.iter().map(|p| relative(p.pos, o)).collect();
        let idx = (1..run.len() as u32).flat_map(|i| [i - 1, i]).collect();
        let mut m = lines("trajectory", o, positions, idx, ramp((b as f64 + 0.5) / bands as f64));
        m.scalars.push(ScalarArray {
            name: "Time".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: run.iter().map(|p| (p.time - t0) as f32).collect(),
            units: Some("s".into()),
        });
        scene.add_mesh(m, None);
    }
}

/// A marker that travels along the poses on the timeline, with a camera riding on it.
pub(crate) fn add_mover(scene: &mut Scene, poses: &[Pose], marker: Marker, lens: Lens, size: f64) {
    let mut instances = Vec::new();
    if marker == Marker::Body {
        for (axis, color) in
            [(DVec3::X, [0.9, 0.05, 0.05]), (DVec3::Y, [0.05, 0.7, 0.05]), (DVec3::Z, [0.1, 0.2, 0.95])]
        {
            let m = lines("pose", DVec3::ZERO, vec![[0.0; 3], (axis * size).as_vec3().to_array()], vec![0, 1], color);
            instances.push(scene.add_mesh(m, None));
        }
    } else {
        let (v, l) = frustum(marker, lens, size);
        let m = lines(
            "pose",
            DVec3::ZERO,
            v.iter().map(|p| p.as_vec3().to_array()).collect(),
            l.to_vec(),
            [1.0, 0.35, 0.0],
        );
        instances.push(scene.add_mesh(m, None));
    }
    let node = scene.nodes.len();
    let first = &poses[0];
    scene.nodes.push(SceneNode {
        name: "pose".into(),
        translation: first.pos.to_array(),
        rotation: first.rot.to_array(),
        instances,
        ..Default::default()
    });
    if marker != Marker::Body {
        // Riding camera: a child node that turns the marker's axes into the viewer's (-Z forward, +Y up).
        let rotation = if marker == Marker::CvCamera { [1.0, 0.0, 0.0, 0.0] } else { [0.0, 0.0, 0.0, 1.0] };
        scene.nodes.push(SceneNode {
            name: "ride-along camera".into(),
            parent: Some(node),
            rotation,
            camera: Some(scene.cameras.len()),
            ..Default::default()
        });
        let world = first.matrix() * DMat4::from_quat(DQuat::from_array(rotation));
        scene.cameras.push(camera("ride-along", Some(node + 1), lens, world));
    }
    if poses.len() < 2 {
        return;
    }
    let t0 = poses[0].time;
    let times: Vec<f64> = poses.iter().map(|p| p.time - t0).collect();
    let duration = times.last().copied().unwrap_or(0.0);
    let clip = |path, values| AnimationChannel {
        node,
        path,
        interpolation: Interpolation::Linear,
        times: times.clone(),
        values,
    };
    let channels = vec![
        clip(ChannelPath::Translation, poses.iter().flat_map(|p| p.pos.to_array()).collect()),
        clip(ChannelPath::Rotation, poses.iter().flat_map(|p| p.rot.to_array()).collect()),
    ];
    scene.animations.push(AnimationClip { name: "trajectory".into(), channels, duration });
    scene.evaluate_animation(&[], 0.0);
}

fn camera(name: &str, node: Option<usize>, lens: Lens, world: DMat4) -> SceneCamera {
    SceneCamera {
        name: name.into(),
        node,
        orthographic: false,
        fov_y_deg: 2.0 * lens.hy.atan().to_degrees(),
        ortho_height: 0.0,
        znear: 0.01,
        zfar: None,
        world_transform: world.to_cols_array(),
    }
}

/// One posed image of a rig.
struct View {
    name: String,
    pose: DMat4,
    lens: Lens,
    image: Option<PathBuf>,
}

/// Frusta for every view in one line mesh, a selectable camera each, and image thumbnails on the frusta.
fn add_views(scene: &mut Scene, views: &[View], marker: Marker, size: f64) {
    let Some(first) = views.first() else { return };
    let o = first.pose.w_axis.truncate();
    let step = views.len().div_ceil(MAX_FRUSTA).max(1);
    let (mut pos, mut idx) = (Vec::new(), Vec::new());
    for v in views.iter().step_by(step) {
        let (pts, l) = frustum(marker, v.lens, size);
        let base = pos.len() as u32;
        pos.extend(pts.iter().map(|&p| relative(v.pose.transform_point3(p), o)));
        idx.extend(l.iter().map(|i| i + base));
    }
    scene.add_mesh(lines("cameras", o, pos, idx, [0.95, 0.3, 0.05]), None);
    let turn = if marker == Marker::CvCamera { DMat4::from_rotation_x(std::f64::consts::PI) } else { DMat4::IDENTITY };
    for v in views {
        scene.cameras.push(camera(&v.name, None, v.lens, v.pose * turn));
    }

    // Thumbnails: evenly spaced views whose image exists, decoded in parallel at a small size.
    let with_image: Vec<&View> = views.iter().filter(|v| v.image.as_deref().is_some_and(Path::is_file)).collect();
    let step = with_image.len().div_ceil(MAX_THUMBNAILS).max(1);
    let thumbs: Vec<(&View, image::RgbaImage)> = with_image
        .into_iter()
        .step_by(step)
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter_map(|v| {
            let mut r = image::ImageReader::open(v.image.as_ref()?).ok()?.with_guessed_format().ok()?;
            let mut lim = image::Limits::default();
            lim.max_alloc = Some(512 * 1024 * 1024);
            r.limits(lim);
            Some((v, r.decode().ok()?.thumbnail(THUMBNAIL_PX, THUMBNAIL_PX).into_rgba8()))
        })
        .collect();
    for (v, img) in thumbs {
        let tex = scene.textures.len();
        scene.textures.push(Texture {
            name: v.name.clone(),
            width: img.width(),
            height: img.height(),
            srgb: true,
            rgba8: img.into_raw(),
        });
        let mat = scene.materials.len();
        scene.materials.push(PbrMaterial {
            name: v.name.clone(),
            base_color_texture: Some(tex),
            unlit: true,
            ..Default::default()
        });
        let (c, _) = frustum(marker, v.lens, size);
        let quad = [c[1], c[2], c[3], c[4]];
        let n = v.pose.transform_vector3(quad[0] - quad[3]).cross(v.pose.transform_vector3(quad[1] - quad[0]));
        let n = n.normalize_or_zero().as_vec3().to_array();
        scene.add_mesh(
            MeshData {
                name: v.name.clone(),
                origin: o.to_array(),
                positions: quad.iter().map(|&p| relative(v.pose.transform_point3(p), o)).collect(),
                normals: Some(vec![n; 4]),
                uvs: Some(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
                indices: vec![0, 1, 2, 0, 2, 3],
                ..Default::default()
            },
            Some(mat),
        );
    }
}

/// Frustum size for a set of camera centres: a fraction of the spacing of the rig, never zero.
pub(crate) fn marker_size(centres: impl Iterator<Item = DVec3>) -> f64 {
    let d = diagonal(centres) * 0.03;
    if d > 1e-9 { d } else { 0.25 }
}

fn new_scene(path: &Path, kind: Kind, up: &str, detail: &str) -> Scene {
    let mut s = Scene::new(path.file_stem().and_then(|s| s.to_str()).unwrap_or("capture"));
    s.metadata.insert("format".into(), kind.name().into());
    s.metadata.insert("up".into(), up.into());
    s.provenance.push(format!("loaded {} as {} ({detail})", path.display(), kind.name()));
    s
}

/// Load `path` as `kind`. `nested` loads a file the capture refers to (the point cloud of a NeRF rig).
pub(crate) fn load(
    path: &Path,
    kind: Kind,
    nested: &dyn Fn(&Path) -> Result<Scene, LoadError>,
) -> Result<Scene, LoadError> {
    let err = |m: String| LoadError::Parse(format!("{}: {m}", path.display()));
    if matches!(kind, Kind::ColmapBinary | Kind::ColmapText) {
        return colmap(path).map_err(err);
    }
    let bytes = std::fs::read(path).map_err(|e| map_io(&e, path))?;
    if kind == Kind::Velodyne {
        return velodyne(path, &bytes);
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| err("not UTF-8 text".into()))?;
    match kind {
        Kind::G2o => g2o(path, text).map_err(err),
        Kind::Transforms => transforms(path, text, nested).map_err(err),
        _ => trajectory(path, kind, text).map_err(err),
    }
}

fn kitti_pose(r: &[f64]) -> (DMat3, DVec3) {
    (
        DMat3::from_cols(DVec3::new(r[0], r[4], r[8]), DVec3::new(r[1], r[5], r[9]), DVec3::new(r[2], r[6], r[10])),
        DVec3::new(r[3], r[7], r[11]),
    )
}

fn trajectory(path: &Path, kind: Kind, text: &str) -> Result<Scene, String> {
    // KITTI rows carry no time; the sequence's `times.txt` does. Without it, the sensor's 10 Hz.
    let kitti_times: Vec<f64> = if kind == Kind::Kitti {
        path.parent()
            .and_then(|d| std::fs::read_to_string(d.join("times.txt")).ok())
            .map(|t| data_lines(&t).filter_map(|l| l.parse().ok()).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut poses: Vec<Pose> = Vec::new();
    let mut skipped = 0usize;
    for line in data_lines(text) {
        let Some(r) = numbers(line) else {
            skipped += 1;
            continue;
        };
        let i = poses.len();
        let pose = match kind {
            Kind::Kitti if r.len() == 12 => {
                let (m, p) = kitti_pose(&r);
                Pose { time: kitti_times.get(i).copied().unwrap_or(i as f64 * 0.1), pos: p, rot: DQuat::from_mat3(&m) }
            }
            Kind::Euroc if r.len() >= 8 => Pose {
                time: r[0] * 1e-9,
                pos: DVec3::new(r[1], r[2], r[3]),
                rot: DQuat::from_xyzw(r[5], r[6], r[7], r[4]),
            },
            Kind::Tum if r.len() >= 8 => {
                Pose { time: r[0], pos: DVec3::new(r[1], r[2], r[3]), rot: DQuat::from_xyzw(r[4], r[5], r[6], r[7]) }
            }
            _ => {
                skipped += 1;
                continue;
            }
        };
        if !pose.time.is_finite() || !pose.pos.is_finite() || !pose.rot.is_finite() || pose.rot.length_squared() <= 1e-6
        {
            skipped += 1;
            continue;
        }
        if poses.len() >= MAX_POSES {
            return Err(format!("more than {MAX_POSES} poses"));
        }
        poses.push(Pose { rot: pose.rot.normalize(), ..pose });
    }
    if poses.is_empty() {
        return Err("no poses found".into());
    }
    // Playback needs times in order; logs written out of order are sorted, not rejected.
    if !poses.is_sorted_by(|a, b| a.time <= b.time) {
        poses.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
    let duration = poses[poses.len() - 1].time - poses[0].time;
    let length: f64 = poses.windows(2).map(|w| w[0].pos.distance(w[1].pos)).sum();
    let (up, marker) = match kind {
        Kind::Kitti => ("-y", Marker::CvCamera),
        Kind::Tum => ("+z", Marker::CvCamera),
        _ => ("+z", Marker::Body),
    };
    let mut s = new_scene(path, kind, up, &format!("{} poses, {duration:.2} s, path length {length:.3}", poses.len()));
    if skipped > 0 {
        s.provenance.push(format!("{skipped} line(s) were not poses and were skipped"));
    }
    s.metadata.insert("poses".into(), poses.len().to_string());
    s.metadata.insert("duration_s".into(), format!("{duration}"));
    s.metadata.insert("path_length".into(), format!("{length}"));
    let size = marker_size(poses.iter().map(|p| p.pos)) * 1.5;
    add_path(&mut s, &poses);
    add_mover(&mut s, &poses, marker, Lens::DEFAULT, size);
    s.touch();
    Ok(s)
}

fn g2o(path: &Path, text: &str) -> Result<Scene, String> {
    let mut ids: HashMap<i64, usize> = HashMap::new();
    let mut verts: Vec<(i64, DVec3)> = Vec::new();
    let mut edges: Vec<(i64, i64)> = Vec::new();
    let mut planar = true;
    let mut landmarks: Vec<[f64; 3]> = Vec::new();
    for line in data_lines(text) {
        let (tag, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let Some(r) = numbers(rest) else { continue };
        let mut vertex = |id: i64, p: DVec3| {
            if p.is_finite() && ids.insert(id, verts.len()).is_none() {
                verts.push((id, p));
            }
        };
        match tag {
            "VERTEX_SE3:QUAT" if r.len() >= 8 => {
                planar = false;
                vertex(r[0] as i64, DVec3::new(r[1], r[2], r[3]));
            }
            "VERTEX_SE2" | "VERTEX2" if r.len() >= 4 => vertex(r[0] as i64, DVec3::new(r[1], r[2], 0.0)),
            "VERTEX_TRACKXYZ" | "VERTEX_XYZ" if r.len() >= 4 => landmarks.push([r[1], r[2], r[3]]),
            "VERTEX_XY" if r.len() >= 3 => landmarks.push([r[1], r[2], 0.0]),
            "EDGE_SE3:QUAT" | "EDGE_SE2" | "EDGE2" if r.len() >= 2 => edges.push((r[0] as i64, r[1] as i64)),
            _ => {}
        }
        if verts.len() > MAX_POSES || edges.len() > MAX_POSES {
            return Err(format!("more than {MAX_POSES} vertices or edges"));
        }
    }
    let Some(&(_, o)) = verts.first() else { return Err("no SE2 or SE3 vertices".into()) };
    // An edge between consecutive ids is odometry; any other closes a loop.
    let (mut odo, mut loops, mut dangling) = (Vec::new(), Vec::new(), 0usize);
    for (a, b) in edges {
        match (ids.get(&a), ids.get(&b)) {
            (Some(&i), Some(&j)) => {
                let list = if (a - b).abs() == 1 { &mut odo } else { &mut loops };
                list.extend_from_slice(&[i as u32, j as u32]);
            }
            _ => dangling += 1,
        }
    }
    let detail = format!(
        "{} {} poses, {} odometry edges, {} loop closures",
        verts.len(),
        if planar { "SE2" } else { "SE3" },
        odo.len() / 2,
        loops.len() / 2
    );
    let mut s = new_scene(path, Kind::G2o, "+z", &detail);
    if dangling > 0 {
        s.provenance.push(format!("{dangling} edge(s) name a vertex the file does not define"));
    }
    s.metadata.insert("loop_closures".into(), (loops.len() / 2).to_string());
    let positions: Vec<[f32; 3]> = verts.iter().map(|v| relative(v.1, o)).collect();
    for (name, idx, color) in [("odometry", odo, [0.05, 0.3, 0.9]), ("loop closures", loops, [0.9, 0.1, 0.05])] {
        if !idx.is_empty() {
            s.add_mesh(lines(name, o, positions.clone(), idx, color), None);
        }
    }
    s.add_points(PointData {
        name: "poses".into(),
        origin: o.to_array(),
        colors: Some((0..verts.len()).map(|i| rgba(ramp(i as f64 / verts.len().max(2) as f64))).collect()),
        positions,
        normals: None,
        scalars: Vec::new(),
        sweeps: Vec::new(),
    });
    if !landmarks.is_empty() {
        s.add_points(PointData {
            name: "landmarks".into(),
            origin: o.to_array(),
            positions: landmarks.iter().map(|&p| relative(DVec3::from(p), o)).collect(),
            colors: None,
            normals: None,
            scalars: Vec::new(),
            sweeps: Vec::new(),
        });
    }
    s.touch();
    Ok(s)
}

fn rgba(c: [f32; 3]) -> [f32; 4] {
    [c[0], c[1], c[2], 1.0]
}

fn srgb8(c: [u8; 3]) -> [f32; 4] {
    rgba(c.map(|v| igv_scene::srgb_to_linear(f64::from(v) / 255.0) as f32))
}

/// Little-endian reader that never reads past the end.
struct Cur<'a>(&'a [u8]);

impl Cur<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let (a, rest) = self.0.split_first_chunk::<N>().ok_or("file is truncated")?;
        let a = *a;
        self.0 = rest;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take::<1>()?[0])
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take()?))
    }
    fn skip(&mut self, n: u64) -> Result<(), String> {
        let n = usize::try_from(n).map_err(|_| "file is truncated")?;
        self.0 = self.0.get(n..).ok_or("file is truncated")?;
        Ok(())
    }
    /// A record count, refused when that many records of `min` bytes cannot fit in what is left.
    fn count(&mut self, min: u64) -> Result<usize, String> {
        let n = self.u64()?;
        if n.saturating_mul(min) > self.0.len() as u64 {
            return Err(format!("record count {n} is larger than the file"));
        }
        Ok(n as usize)
    }
}

/// COLMAP camera models by id, with their parameter counts.
const COLMAP_MODELS: [(&str, usize); 11] = [
    ("SIMPLE_PINHOLE", 3),
    ("PINHOLE", 4),
    ("SIMPLE_RADIAL", 4),
    ("RADIAL", 5),
    ("OPENCV", 8),
    ("OPENCV_FISHEYE", 8),
    ("FULL_OPENCV", 12),
    ("FOV", 5),
    ("SIMPLE_RADIAL_FISHEYE", 4),
    ("RADIAL_FISHEYE", 5),
    ("THIN_PRISM_FISHEYE", 12),
];

fn colmap_lens(model: &str, w: f64, h: f64, p: &[f64]) -> Lens {
    let two = matches!(model, "PINHOLE" | "OPENCV" | "OPENCV_FISHEYE" | "FULL_OPENCV" | "FOV" | "THIN_PRISM_FISHEYE");
    let fx = p.first().copied().unwrap_or(0.0);
    Lens::new(w, h, fx, if two { p.get(1).copied().unwrap_or(fx) } else { fx })
}

struct ColmapImage {
    name: String,
    camera: i64,
    pose: DMat4,
}

/// COLMAP stores world-to-camera; the frustum needs its inverse.
fn colmap_pose(q: [f64; 4], t: [f64; 3]) -> Option<DMat4> {
    let q = DQuat::from_xyzw(q[1], q[2], q[3], q[0]);
    if !q.is_finite() || q.length_squared() <= 1e-12 || !DVec3::from(t).is_finite() {
        return None;
    }
    let inv = q.normalize().inverse();
    Some(DMat4::from_rotation_translation(inv, -(inv * DVec3::from(t))))
}

#[derive(Default)]
struct ColmapPoints {
    xyz: Vec<DVec3>,
    rgb: Vec<[u8; 3]>,
    error: Vec<f32>,
    track: Vec<f32>,
}

impl ColmapPoints {
    fn push(&mut self, p: [f64; 3], rgb: [u8; 3], error: f64, track: f32) {
        let p = DVec3::from(p);
        if p.is_finite() {
            self.xyz.push(p);
            self.rgb.push(rgb);
            self.error.push(error as f32);
            self.track.push(track);
        }
    }
}

fn colmap(path: &Path) -> Result<Scene, String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let binary = ext_of(path) != "txt";
    let ext = if binary { "bin" } else { "txt" };
    // The three files of a model are opened together, whichever one was named. Points alone are still useful.
    let read = |stem: &str| std::fs::read(dir.join(format!("{stem}.{ext}"))).ok();
    let mut cams: HashMap<i64, Lens> = HashMap::new();
    let mut images: Vec<ColmapImage> = Vec::new();
    let mut pts = ColmapPoints::default();
    if binary {
        if let Some(b) = read("cameras") {
            let mut c = Cur(&b);
            for _ in 0..c.count(24)? {
                let (id, model) = (c.i32()?, c.i32()?);
                let (w, h) = (c.u64()? as f64, c.u64()? as f64);
                let &(name, n) = usize::try_from(model)
                    .ok()
                    .and_then(|m| COLMAP_MODELS.get(m))
                    .ok_or_else(|| format!("unknown COLMAP camera model {model}"))?;
                let p = (0..n).map(|_| c.f64()).collect::<Result<Vec<_>, _>>()?;
                cams.insert(id.into(), colmap_lens(name, w, h, &p));
            }
        }
        if let Some(b) = read("images") {
            let mut c = Cur(&b);
            for _ in 0..c.count(73)? {
                c.i32()?;
                let q = [c.f64()?, c.f64()?, c.f64()?, c.f64()?];
                let t = [c.f64()?, c.f64()?, c.f64()?];
                let camera = c.i32()?.into();
                let mut name = Vec::new();
                loop {
                    match c.u8()? {
                        0 => break,
                        ch => name.push(ch),
                    }
                }
                let n = c.u64()?;
                c.skip(n.saturating_mul(24))?;
                if let Some(pose) = colmap_pose(q, t) {
                    images.push(ColmapImage { name: String::from_utf8_lossy(&name).into_owned(), camera, pose });
                }
            }
        }
        if let Some(b) = read("points3D") {
            let mut c = Cur(&b);
            for _ in 0..c.count(51)? {
                c.u64()?;
                let p = [c.f64()?, c.f64()?, c.f64()?];
                let rgb = c.take::<3>()?;
                let e = c.f64()?;
                let n = c.u64()?;
                c.skip(n.saturating_mul(8))?;
                pts.push(p, rgb, e, n as f32);
            }
        }
    } else {
        let text = |stem| read(stem).map(|b| String::from_utf8_lossy(&b).into_owned());
        for l in text("cameras").iter().flat_map(|t| data_lines(t)) {
            let t: Vec<&str> = l.split_ascii_whitespace().collect();
            if t.len() < 5 {
                continue;
            }
            let (Ok(id), Ok(w), Ok(h)) = (t[0].parse(), t[2].parse(), t[3].parse()) else { continue };
            let p: Vec<f64> = t[4..].iter().filter_map(|v| v.parse().ok()).collect();
            cams.insert(id, colmap_lens(t[1], w, h, &p));
        }
        // Two lines per image; the second (its 2D points) may be empty, so blank lines count here.
        let t = text("images").unwrap_or_default();
        let mut it = t.lines().filter(|l| !l.starts_with('#'));
        while let Some(l) = it.next() {
            let f: Vec<&str> = l.split_ascii_whitespace().collect();
            if f.len() < 10 {
                continue;
            }
            it.next();
            let v: Vec<f64> = f[1..8].iter().filter_map(|v| v.parse().ok()).collect();
            let (Ok(camera), 7) = (f[8].parse(), v.len()) else { continue };
            if let Some(pose) = colmap_pose([v[0], v[1], v[2], v[3]], [v[4], v[5], v[6]]) {
                images.push(ColmapImage { name: f[9..].join(" "), camera, pose });
            }
        }
        for l in text("points3D").iter().flat_map(|t| data_lines(t)) {
            let Some(v) = numbers(l) else { continue };
            if v.len() >= 8 {
                pts.push([v[1], v[2], v[3]], [v[4] as u8, v[5] as u8, v[6] as u8], v[7], ((v.len() - 8) / 2) as f32);
            }
        }
    }
    if images.is_empty() && pts.xyz.is_empty() {
        return Err("the COLMAP model has no images and no points".into());
    }
    images.sort_by(|a, b| a.name.cmp(&b.name));
    let mut s = new_scene(
        path,
        Kind::ColmapBinary,
        "-y",
        &format!("{} cameras, {} images, {} points", cams.len(), images.len(), pts.xyz.len()),
    );
    let centres: Vec<DVec3> = images.iter().map(|i| i.pose.w_axis.truncate()).collect();
    if !pts.xyz.is_empty() {
        let o = pts.xyz[0];
        let scalar = |name: &str, values, units: Option<&str>| ScalarArray {
            name: name.into(),
            location: ScalarLocation::Point,
            components: 1,
            values,
            units: units.map(Into::into),
        };
        s.add_points(PointData {
            name: "points3D".into(),
            origin: o.to_array(),
            positions: pts.xyz.iter().map(|&p| relative(p, o)).collect(),
            colors: Some(pts.rgb.iter().map(|&c| srgb8(c)).collect()),
            normals: None,
            scalars: vec![scalar("ReprojectionError", pts.error, Some("px")), scalar("TrackLength", pts.track, None)],
            sweeps: Vec::new(),
        });
    }
    // The usual layout is `<project>/sparse/0/*.bin` beside `<project>/images/`.
    let image_dir = dir.ancestors().take(4).map(|d| d.join("images")).find(|d| d.is_dir());
    let views: Vec<View> = images
        .into_iter()
        .map(|i| View {
            image: image_dir.as_ref().map(|d| d.join(&i.name)),
            name: i.name,
            pose: i.pose,
            lens: cams.get(&i.camera).copied().unwrap_or(Lens::DEFAULT),
        })
        .collect();
    add_views(&mut s, &views, Marker::CvCamera, marker_size(centres.into_iter()));
    s.touch();
    Ok(s)
}

fn transforms(path: &Path, text: &str, nested: &dyn Fn(&Path) -> Result<Scene, LoadError>) -> Result<Scene, String> {
    let j: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let dir = path.parent().unwrap_or(Path::new("."));
    let frames = j["frames"].as_array().ok_or("no \"frames\" list")?;
    let lens_of = |f: &Value| {
        let get = |k: &str| f[k].as_f64().or_else(|| j[k].as_f64());
        let (w, h) = (get("w").unwrap_or(1.0), get("h").unwrap_or(1.0));
        let fx = get("fl_x").or_else(|| get("camera_angle_x").map(|a| 0.5 * w / (0.5 * a).tan()));
        let fy = get("fl_y").or_else(|| get("camera_angle_y").map(|a| 0.5 * h / (0.5 * a).tan())).or(fx);
        match (fx, fy) {
            (Some(fx), Some(fy)) => Lens::new(w, h, fx, fy),
            _ => Lens::DEFAULT,
        }
    };
    let mut views = Vec::new();
    let mut bad = 0usize;
    for f in frames.iter().take(MAX_POSES) {
        let m: Vec<f64> = f["transform_matrix"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|r| r.as_array())
            .flatten()
            .filter_map(Value::as_f64)
            .collect();
        if m.len() < 12 || m.iter().any(|v| !v.is_finite()) {
            bad += 1;
            continue;
        }
        let pose = DMat4::from_cols_array(&[
            m[0], m[4], m[8], 0.0, m[1], m[5], m[9], 0.0, m[2], m[6], m[10], 0.0, m[3], m[7], m[11], 1.0,
        ]);
        let file = f["file_path"].as_str().unwrap_or("");
        // Blender-style rigs leave the extension off.
        let mut image = dir.join(file);
        if !file.is_empty() && image.extension().is_none() {
            image.set_extension("png");
        }
        views.push(View {
            name: if file.is_empty() { format!("frame {}", views.len()) } else { file.into() },
            pose,
            lens: lens_of(f),
            image: (!file.is_empty()).then_some(image),
        });
    }
    if views.is_empty() {
        return Err("no frame has a valid transform_matrix".into());
    }
    let mut s = new_scene(path, Kind::Transforms, "+z", &format!("{} posed images", views.len()));
    if bad > 0 {
        s.provenance.push(format!("{bad} frame(s) without a valid transform_matrix were skipped"));
    }
    if let Some(ply) = j["ply_file_path"].as_str() {
        match nested(&dir.join(ply)) {
            Ok(cloud) => s.merge(cloud),
            Err(e) => s.provenance.push(format!("point cloud {ply} not loaded: {e}")),
        }
    }
    let size = marker_size(views.iter().map(|v| v.pose.w_axis.truncate()));
    add_views(&mut s, &views, Marker::GlCamera, size);
    s.metadata.insert("up".into(), "+z".into());
    s.touch();
    Ok(s)
}

fn velodyne(path: &Path, bytes: &[u8]) -> Result<Scene, LoadError> {
    let nf = velodyne_floats(path);
    let rec = nf * 4;
    if bytes.is_empty() || !bytes.len().is_multiple_of(rec) {
        return Err(LoadError::Parse(format!("{}: length is not a multiple of {rec} bytes", path.display())));
    }
    let n = bytes.len() / rec;
    let (mut positions, mut intensity, mut ring) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::new());
    for r in bytes.chunks_exact(rec) {
        let v = |k: usize| f32::from_le_bytes([r[4 * k], r[4 * k + 1], r[4 * k + 2], r[4 * k + 3]]);
        let p = [v(0), v(1), v(2)];
        if p.iter().all(|c| c.is_finite()) {
            positions.push(p);
            intensity.push(v(3));
            if nf == 5 {
                ring.push(v(4));
            }
        }
    }
    let mut s = new_scene(path, Kind::Velodyne, "+z", &format!("{} points", positions.len()));
    let mut scalars = vec![ScalarArray {
        name: "Intensity".into(),
        location: ScalarLocation::Point,
        components: 1,
        values: intensity,
        units: None,
    }];
    if !ring.is_empty() {
        scalars.push(ScalarArray {
            name: "Ring".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: ring,
            units: None,
        });
    }
    // Sweeps have no colour of their own. Intensity and ring stay available as scalars.
    let colors = height_colors(&positions);
    let name = s.name.clone();
    s.add_points(PointData {
        name,
        origin: [0.0; 3],
        positions,
        colors: Some(colors),
        normals: None,
        scalars,
        sweeps: Vec::new(),
    });
    Ok(s)
}

/// Colours by height, over the 2nd to 98th percentile so that a few stray returns do not flatten the range.
pub(crate) fn height_colors(positions: &[[f32; 3]]) -> Vec<[f32; 4]> {
    let mut z: Vec<f32> = positions.iter().map(|p| p[2]).collect();
    let mut at = |q: usize| {
        let k = (z.len() * q / 100).min(z.len().saturating_sub(1));
        if z.is_empty() { 0.0 } else { *z.select_nth_unstable_by(k, f32::total_cmp).1 }
    };
    let (lo, hi) = (at(2), at(98));
    let span = (hi - lo).max(1e-3);
    let color = |p: &[f32; 3]| {
        let [r, g, b] = ramp(f64::from((p[2] - lo) / span));
        [r, g, b, 1.0]
    };
    positions.iter().map(color).collect()
}

#[cfg(test)]
mod tests {
    use igv_scene::Loader as _;

    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("igv-capture-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn open(p: &Path) -> Scene {
        crate::ConverterLoader::new().load_with_options(p, None, &Default::default()).unwrap()
    }

    fn near(a: [f64; 3], b: [f64; 3]) {
        assert!(DVec3::from(a).distance(DVec3::from(b)) < 1e-6, "{a:?} != {b:?}");
    }

    /// The same quarter-turn path as TUM, KITTI and EuRoC text: detected by content, and the marker is where the
    /// file says it is halfway through.
    #[test]
    fn trajectories_are_sniffed_and_play() {
        let d = dir("traj");
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let tum = format!("# t x y z qx qy qz qw\n10.0 0 0 0 0 0 0 1\n11.0 1 0 0 0 0 0 1\n12.0 1 2 0 0 0 {h} {h}\n");
        let euroc = format!(
            "#timestamp,px,py,pz,qw,qx,qy,qz,vx,vy,vz\n1403636580838555648,0,0,0,1,0,0,0,0,0,0\n\
             1403636581838555648,1,0,0,1,0,0,0,0,0,0\n1403636582838555648,1,2,0,{h},0,0,{h},0,0,0\n"
        );
        let kitti = "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 1 0 1 0 0 0 0 1 0\n0 -1 0 1 1 0 0 2 0 0 1 0\n";
        for (file, text, fmt) in [
            ("a.txt", tum.as_str(), "TUM trajectory"),
            ("b.csv", euroc.as_str(), "EuRoC ground truth"),
            ("c.txt", kitti, "KITTI poses"),
        ] {
            let p = d.join(file);
            std::fs::write(&p, text).unwrap();
            if fmt == "KITTI poses" {
                std::fs::write(d.join("times.txt"), "0.0\n1.0\n2.0\n").unwrap();
            }
            let mut s = open(&p);
            assert_eq!(s.metadata["format"], fmt, "{file}");
            assert_eq!(s.metadata["path_length"], "3", "{file}");
            assert!((s.animations[0].duration - 2.0).abs() < 1e-3, "{file}");
            assert!(s.evaluate_animation(&[0], 1.5));
            let m = DMat4::from_cols_array(&s.nodes[0].world_transform.unwrap());
            assert!(m.w_axis.truncate().distance(DVec3::new(1.0, 1.0, 0.0)) < 1e-3, "{file}: {m}");
            let x = m.x_axis.truncate();
            assert!(x.distance(DVec3::new(h, h, 0.0)) < 1e-3, "{file}: {x}");
        }
        // A plain XYZ-like text file is not a trajectory.
        assert_eq!(sniff_text("0 0 0 255 0 0 1 9\n1 1 1 255 0 0 1 9\n2 2 2 0 0 0 0 0\n"), None);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn g2o_separates_loop_closures() {
        let d = dir("g2o");
        let p = d.join("graph.g2o");
        std::fs::write(
            &p,
            "VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1 0 0\nVERTEX_SE2 2 1 1 0\nVERTEX_SE2 3 0 1 0\n\
             EDGE_SE2 0 1 1 0 0 1 0 0 1 0 1\nEDGE_SE2 1 2 1 0 0 1 0 0 1 0 1\nEDGE_SE2 2 3 1 0 0 1 0 0 1 0 1\n\
             EDGE_SE2 3 0 1 0 0 1 0 0 1 0 1\nEDGE_SE2 3 99 1 0 0\n",
        )
        .unwrap();
        let s = open(&p);
        let l = |n: &str| s.meshes.iter().find(|m| m.name == n).unwrap().lines.len() / 2;
        assert_eq!((l("odometry"), l("loop closures"), s.points[0].positions.len()), (3, 1, 4));
        assert!(s.provenance.iter().any(|p| p.starts_with("1 edge(s) name a vertex")));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// One COLMAP model written as text and as binary loads the same: camera centre `-R^T t`, looking along its +Z.
    #[test]
    fn colmap_text_and_binary_agree() {
        let d = dir("colmap");
        std::fs::write(d.join("cameras.txt"), "# c\n1 PINHOLE 200 100 100 100 100 50\n").unwrap();
        std::fs::write(d.join("images.txt"), "# i\n7 1 0 0 0 0 0 5 1 a b.png\n\n8 0 0 1 0 0 0 5 1 c.png\n1 2 3\n")
            .unwrap();
        std::fs::write(d.join("points3D.txt"), "1 1 2 3 255 0 0 0.5 7 0 8 0\n2 4 5 6 0 255 0 0.25 7 1\n").unwrap();
        let mut b = 1u64.to_le_bytes().to_vec();
        b.extend(1i32.to_le_bytes());
        b.extend(1i32.to_le_bytes());
        b.extend(200u64.to_le_bytes());
        b.extend(100u64.to_le_bytes());
        [100.0f64, 100.0, 100.0, 50.0].iter().for_each(|v| b.extend(v.to_le_bytes()));
        std::fs::write(d.join("cameras.bin"), &b).unwrap();
        let mut b = 2u64.to_le_bytes().to_vec();
        for (id, q, name) in [(7i32, [1.0f64, 0.0, 0.0, 0.0], "a b.png"), (8, [0.0, 0.0, 1.0, 0.0], "c.png")] {
            b.extend(id.to_le_bytes());
            q.iter().chain(&[0.0, 0.0, 5.0]).for_each(|v| b.extend(v.to_le_bytes()));
            b.extend(1i32.to_le_bytes());
            b.extend(name.as_bytes());
            b.push(0);
            b.extend(1u64.to_le_bytes());
            b.extend([0u8; 24]);
        }
        std::fs::write(d.join("images.bin"), &b).unwrap();
        let mut b = 2u64.to_le_bytes().to_vec();
        for (id, p, c, e, n) in
            [(1u64, [1.0f64, 2.0, 3.0], [255u8, 0, 0], 0.5f64, 2u64), (2, [4.0, 5.0, 6.0], [0, 255, 0], 0.25, 1)]
        {
            b.extend(id.to_le_bytes());
            p.iter().for_each(|v| b.extend(v.to_le_bytes()));
            b.extend(c);
            b.extend(e.to_le_bytes());
            b.extend(n.to_le_bytes());
            b.extend(vec![0u8; 8 * n as usize]);
        }
        std::fs::write(d.join("points3D.bin"), &b).unwrap();
        let (t, b) = (open(&d.join("images.txt")), open(&d.join("points3D.bin")));
        for s in [&t, &b] {
            assert_eq!((s.cameras.len(), s.points[0].positions.len()), (2, 2));
            assert_eq!(s.points[0].scalars[1].values, [2.0, 1.0]);
            assert_eq!(s.points[0].colors.as_ref().unwrap()[1], [0.0, 1.0, 0.0, 1.0]);
            assert_eq!(s.cameras[0].name, "a b.png");
            assert!((s.cameras[0].fov_y_deg - 2.0 * 0.5f64.atan().to_degrees()).abs() < 1e-9);
            // Identity view 5 in front: centre (0,0,-5), viewer forward (-Z of the camera) is world +Z.
            let m = DMat4::from_cols_array(&s.cameras[0].world_transform);
            near(m.w_axis.truncate().to_array(), [0.0, 0.0, -5.0]);
            near((-m.z_axis.truncate()).to_array(), [0.0, 0.0, 1.0]);
            // Turned 180 degrees about Y: centre (0,0,5), looking back along -Z.
            let m = DMat4::from_cols_array(&s.cameras[1].world_transform);
            near(m.w_axis.truncate().to_array(), [0.0, 0.0, 5.0]);
            near((-m.z_axis.truncate()).to_array(), [0.0, 0.0, -1.0]);
        }
        assert_eq!(t.cameras, b.cameras);
        // Any truncation is an error or a smaller model, never a panic.
        for f in ["cameras.bin", "images.bin", "points3D.bin"] {
            let whole = std::fs::read(d.join(f)).unwrap();
            for n in 0..whole.len() {
                std::fs::write(d.join(f), &whole[..n]).unwrap();
                let _ = colmap(&d.join(f));
            }
            std::fs::write(d.join(f), &whole).unwrap();
        }
        std::fs::remove_dir_all(d).unwrap();
    }

    /// A nerfstudio rig: intrinsics from the file, the named cloud merged in, and the image shown on its frustum.
    #[test]
    fn nerf_rig_has_cameras_thumbnails_and_cloud() {
        let d = dir("nerf");
        image::RgbaImage::from_pixel(320, 160, image::Rgba([200, 10, 10, 255])).save(d.join("im.png")).unwrap();
        std::fs::write(d.join("cloud.pts"), "2\n0 0 0 5 255 0 0\n1 1 1 6 0 255 0\n").unwrap();
        std::fs::write(
            d.join("transforms.json"),
            r#"{"w":320,"h":160,"fl_x":160,"fl_y":160,"ply_file_path":"cloud.pts","frames":[
            {"file_path":"im.png","transform_matrix":[[1,0,0,3],[0,1,0,4],[0,0,1,5],[0,0,0,1]]},
            {"file_path":"missing.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
            {"file_path":"bad.png","transform_matrix":[[1,0]]}]}"#,
        )
        .unwrap();
        let s = open(&d.join("transforms.json"));
        assert_eq!((s.cameras.len(), s.textures.len(), s.points.len()), (2, 1, 1));
        assert_eq!((s.textures[0].width, s.textures[0].height), (160, 80));
        assert!((s.cameras[0].fov_y_deg - 2.0 * 0.5f64.atan().to_degrees()).abs() < 1e-9);
        near(DMat4::from_cols_array(&s.cameras[0].world_transform).w_axis.truncate().to_array(), [3.0, 4.0, 5.0]);
        assert!(s.provenance.iter().any(|p| p.starts_with("1 frame(s) without")));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn velodyne_sweeps_are_told_apart_from_other_bin_files() {
        let d = dir("velo");
        let p = d.join("000000.bin");
        let bytes: Vec<u8> = (0..400)
            .flat_map(|i| {
                let a = i as f32 * 0.1;
                [30.0 * a.cos(), 30.0 * a.sin(), -1.5, 0.25].map(f32::to_le_bytes).concat()
            })
            .collect();
        std::fs::write(&p, &bytes).unwrap();
        let s = open(&p);
        assert_eq!((s.points[0].positions.len(), s.points[0].scalars[0].values[7]), (400, 0.25));
        std::fs::write(&p, vec![0xABu8; 1600]).unwrap();
        assert_eq!(detect(&p), None);
        std::fs::remove_dir_all(d).unwrap();
    }
}
