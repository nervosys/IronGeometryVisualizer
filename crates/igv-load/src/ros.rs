//! ROS recordings: MCAP (`.mcap`, ROS 2 CDR or ROS 1 messages), ROS 2 SQLite files (`.db3`) and ROS 1 bags (`.bag`).
//!
//! Poses (`Odometry`, `PoseStamped`, `PoseWithCovarianceStamped`, `TransformStamped`, `Path`) become trajectories with
//! a marker that moves on the timeline. `PointCloud2`, `LaserScan` and `MultiEchoLaserScan` sweeps are placed by the recorded TF tree and
//! gathered into one cloud per topic in the fixed frame, thinned to a point budget. Without a pose topic, the moving
//! TF frames themselves are the trajectories.
//!
//! A robot described in the recording (a `robot_description` topic) or by a URDF beside it (`<recording>.urdf` or
//! `robot.urdf`) is drawn too: TF places it, and `JointState` messages, or else TF, move its joints.
//!
//! MCAP files and bags are lists of records, some of them inside compressed chunks, so the file is mapped and chunks are
//! decoded in parallel, one in memory per thread. The rows of a `.db3` file are shared out by page.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use glam::{DMat4, DQuat, DVec3};
use igv_scene::animation::{AnimationChannel, AnimationClip, ChannelPath, Interpolation, SceneNode};
use igv_scene::{LoadError, PointData, ScalarArray, ScalarLocation, Scene, srgb_to_linear};
use rayon::prelude::*;

use crate::capture::{Lens, Marker, Pose, add_mover, add_path, height_colors, marker_size, ramp};
use crate::urdf::{self, Robot, Tracks};
use crate::{map_io, sqlite};

const MCAP_MAGIC: &[u8] = b"\x89MCAP0\r\n";
const BAG_MAGIC: &[u8] = b"#ROSBAG V2.0\n";
/// Points kept over all sweeps; beyond it every n-th point is taken.
const POINT_BUDGET: usize = 10_000_000;
const MAX_CHUNK: u64 = 4 << 30;
const MAX_POSES: usize = 5_000_000;
/// Trajectories drawn at most.
const MAX_TRACKS: usize = 16;

pub(crate) fn looks_like_ros(bytes: &[u8]) -> bool {
    // Many programs keep SQLite files; the schema at the start tells whose this is.
    let is_db3 = || {
        let column = b"serialization_format";
        bytes.starts_with(sqlite::MAGIC) && bytes[..bytes.len().min(65536)].windows(column.len()).any(|w| w == column)
    };
    bytes.starts_with(MCAP_MAGIC) || bytes.starts_with(BAG_MAGIC) || is_db3()
}

// ---- containers ----

#[derive(Clone, Copy, PartialEq)]
enum Container {
    Mcap,
    Bag,
}

/// One record of either container.
enum Record<'a> {
    Schema { id: u16, name: &'a str },
    Channel { id: u32, schema: u16, topic: &'a str, encoding: &'a str },
    Connection { id: u32, topic: &'a str, ty: &'a str },
    Message { channel: u32, time: f64, data: &'a [u8] },
    Chunk { compression: &'a str, size: u64, data: &'a [u8] },
    Other,
}

/// Little-endian fields read off the front of a slice. `None` past the end.
#[derive(Clone, Copy)]
struct Take<'a>(&'a [u8]);

impl<'a> Take<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.bytes(N)?.try_into().ok()
    }
    fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|b| b[0])
    }
    fn u16(&mut self) -> Option<u16> {
        self.array().map(u16::from_le_bytes)
    }
    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }
    fn block(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        self.bytes(n)
    }
    fn str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.block()?).ok()
    }
}

/// `name=value` fields of a ROS 1 bag record header.
fn bag_fields(header: &[u8]) -> Option<Vec<(&[u8], &[u8])>> {
    let mut t = Take(header);
    let mut out = Vec::new();
    while !t.0.is_empty() {
        let f = t.block()?;
        let eq = f.iter().position(|&b| b == b'=')?;
        out.push((&f[..eq], &f[eq + 1..]));
    }
    Some(out)
}

fn field<'a>(fields: &[(&[u8], &'a [u8])], name: &str) -> Option<&'a [u8]> {
    fields.iter().find(|(k, _)| *k == name.as_bytes()).map(|(_, v)| *v)
}

/// The next record of `t`. `None` at the end, or where the data stops making sense (a recording cut short).
fn next_record<'a>(t: &mut Take<'a>, container: Container) -> Option<Record<'a>> {
    match container {
        Container::Mcap => {
            let op = t.u8()?;
            let len = usize::try_from(t.u64()?).ok()?;
            let mut r = Take(t.bytes(len)?);
            Some(match op {
                0x03 => Record::Schema { id: r.u16()?, name: r.str()? },
                0x04 => {
                    Record::Channel { id: u32::from(r.u16()?), schema: r.u16()?, topic: r.str()?, encoding: r.str()? }
                }
                0x05 => {
                    let channel = u32::from(r.u16()?);
                    r.u32()?;
                    let time = r.u64()? as f64 * 1e-9;
                    r.u64()?;
                    Record::Message { channel, time, data: r.0 }
                }
                0x06 => {
                    r.bytes(16)?;
                    let size = r.u64()?;
                    r.u32()?;
                    let compression = r.str()?;
                    let n = usize::try_from(r.u64()?).ok()?;
                    Record::Chunk { compression, size, data: r.bytes(n)? }
                }
                _ => Record::Other,
            })
        }
        Container::Bag => {
            let fields = bag_fields(t.block()?)?;
            let data = t.block()?;
            let id = |n: &str| Take(field(&fields, n)?).u32();
            let text = |v: &'a [u8]| std::str::from_utf8(v).ok();
            Some(match field(&fields, "op")?.first()? {
                0x02 => {
                    let mut time = Take(field(&fields, "time")?);
                    let time = f64::from(time.u32()?) + f64::from(time.u32()?) * 1e-9;
                    Record::Message { channel: id("conn")?, time, data }
                }
                0x05 => Record::Chunk {
                    compression: text(field(&fields, "compression")?)?,
                    size: u64::from(id("size")?),
                    data,
                },
                0x07 => Record::Connection {
                    id: id("conn")?,
                    topic: text(field(&fields, "topic")?)?,
                    ty: text(field(&bag_fields(data)?, "type")?)?,
                },
                _ => Record::Other,
            })
        }
    }
}

struct Chunk<'a> {
    compression: &'a str,
    size: u64,
    data: &'a [u8],
}

/// The records inside a chunk, decompressed when need be.
fn chunk_records<'a>(c: &Chunk<'a>) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    if matches!(c.compression, "" | "none") {
        return Ok(c.data.into());
    }
    if c.size > MAX_CHUNK {
        return Err(format!("a chunk claims {} bytes", c.size));
    }
    // The size is a claim; a lying one costs at most 64 MB up front.
    let mut out = Vec::with_capacity((c.size as usize).min(64 << 20));
    let read = match c.compression {
        "lz4" => lz4_flex::frame::FrameDecoder::new(c.data).take(c.size).read_to_end(&mut out),
        "zstd" => ruzstd::decoding::StreamingDecoder::new(c.data)
            .map_err(|e| format!("zstd chunk: {e}"))?
            .take(c.size)
            .read_to_end(&mut out),
        "bz2" => bzip2_rs::DecoderReader::new(c.data).take(c.size).read_to_end(&mut out),
        other => return Err(format!("unknown chunk compression '{other}'")),
    };
    read.map_err(|e| format!("{} chunk: {e}", c.compression))?;
    Ok(out.into())
}

// ---- messages ----

#[derive(Clone, Copy, PartialEq)]
enum Ty {
    Tf,
    TransformStamped,
    Odometry,
    PoseStamped,
    PoseCov,
    Path,
    Cloud,
    Scan,
    /// A scan with several echoes per beam, of which the first is used.
    EchoScan,
    Joints,
    /// The URDF of the robot.
    Description,
}

impl Ty {
    /// `pkg/Name` (ROS 1) or `pkg/msg/Name` (ROS 2).
    fn of(name: &str) -> Option<Self> {
        Some(match name.replace("/msg/", "/").as_str() {
            "tf2_msgs/TFMessage" | "tf/tfMessage" => Self::Tf,
            "geometry_msgs/TransformStamped" => Self::TransformStamped,
            "nav_msgs/Odometry" => Self::Odometry,
            "geometry_msgs/PoseStamped" => Self::PoseStamped,
            "geometry_msgs/PoseWithCovarianceStamped" => Self::PoseCov,
            "nav_msgs/Path" => Self::Path,
            "sensor_msgs/PointCloud2" => Self::Cloud,
            "sensor_msgs/LaserScan" => Self::Scan,
            "sensor_msgs/MultiEchoLaserScan" => Self::EchoScan,
            "sensor_msgs/JointState" => Self::Joints,
            "std_msgs/String" => Self::Description,
            _ => return None,
        })
    }
}

struct Topic {
    name: String,
    ty: Option<Ty>,
    ty_name: String,
    /// ROS 1 serialisation rather than CDR.
    ros1: bool,
}

/// Fields of a serialised message: CDR (aligned, with a 4-byte preamble) or ROS 1 (packed, little endian).
struct Msg<'a> {
    b: &'a [u8],
    at: usize,
    ros1: bool,
    big: bool,
    max_align: usize,
}

impl<'a> Msg<'a> {
    fn new(data: &'a [u8], ros1: bool) -> Option<Self> {
        if ros1 {
            return Some(Self { b: data, at: 0, ros1, big: false, max_align: 1 });
        }
        let (head, b) = data.split_at_checked(4)?;
        // Representation: 0/1 is CDR big/little endian; 6 and up is XCDR2, which aligns 8-byte values to 4.
        Some(Self { b, at: 0, ros1, big: head[1] & 1 == 0, max_align: if head[1] >= 6 { 4 } else { 8 } })
    }
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let at = self.at.next_multiple_of(N.min(self.max_align));
        let mut v: [u8; N] = self.b.get(at..at.checked_add(N)?)?.try_into().ok()?;
        self.at = at + N;
        if self.big {
            v.reverse();
        }
        Some(v)
    }
    fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|b| b[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }
    fn f32(&mut self) -> Option<f32> {
        self.array().map(f32::from_le_bytes)
    }
    fn f64(&mut self) -> Option<f64> {
        self.array().map(f64::from_le_bytes)
    }
    fn block(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn str(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.block()?).ok().map(|s| s.trim_end_matches('\0'))
    }
    fn floats(&mut self) -> Option<Vec<f32>> {
        (0..self.u32()?).map(|_| self.f32()).collect()
    }
    /// The first echo of every beam (`LaserEcho[]`).
    fn first_echoes(&mut self) -> Option<Vec<f32>> {
        (0..self.u32()?).map(|_| self.floats().map(|e| e.first().copied().unwrap_or(f32::NAN))).collect()
    }
    /// A frame name, without the leading slash of old ROS 1 names.
    fn frame(&mut self) -> Option<String> {
        self.str().map(|s| s.trim_start_matches('/').to_string())
    }
    /// `std_msgs/Header`: stamp in seconds (the log time when unset) and frame.
    fn header(&mut self, log_time: f64) -> Option<(f64, String)> {
        if self.ros1 {
            self.u32()?;
        }
        let t = f64::from(self.u32()?) + f64::from(self.u32()?) * 1e-9;
        Some((if t > 0.0 { t } else { log_time }, self.frame()?))
    }
    /// Position then orientation, as in `Pose` and `Transform`. `None` for a pose that is not one.
    fn pose(&mut self, time: f64) -> Option<Pose> {
        let mut v = [0.0; 7];
        for x in &mut v {
            *x = self.f64()?;
        }
        let rot = DQuat::from_xyzw(v[3], v[4], v[5], v[6]);
        let ok = v.iter().all(|x| x.is_finite()) && rot.length_squared() > 1e-6;
        ok.then(|| Pose { time, pos: DVec3::new(v[0], v[1], v[2]), rot: rot.normalize() })
    }
}

/// A pose of `child` in `frame`.
struct Link {
    topic: u32,
    frame: String,
    child: String,
    pose: Pose,
}

/// Everything one chunk yields in the first pass.
#[derive(Default)]
struct Found {
    links: Vec<Link>,
    /// Points per sweep topic.
    points: HashMap<u32, usize>,
    /// Time of the earliest sweep.
    first_sweep: Option<f64>,
    /// Latest `Path` message per topic: its time and poses.
    paths: HashMap<u32, (f64, String, Vec<Pose>)>,
    joints: Tracks,
    robot: Option<String>,
    messages: usize,
    bad: usize,
}

fn first_pass(f: &mut Found, channel: u32, topic: &Topic, log_time: f64, data: &[u8]) -> Option<()> {
    let mut m = Msg::new(data, topic.ros1)?;
    let mut link = |frame: String, child: String, pose: Pose| f.links.push(Link { topic: channel, frame, child, pose });
    match topic.ty? {
        Ty::Tf => {
            for _ in 0..m.u32()? {
                let (t, frame) = m.header(log_time)?;
                let child = m.frame()?;
                link(frame, child, m.pose(t)?);
            }
        }
        Ty::TransformStamped | Ty::Odometry => {
            let (t, frame) = m.header(log_time)?;
            let child = m.frame()?;
            link(frame, child, m.pose(t)?);
        }
        Ty::PoseStamped | Ty::PoseCov => {
            let (t, frame) = m.header(log_time)?;
            link(frame, String::new(), m.pose(t)?);
        }
        Ty::Path => {
            let (t, frame) = m.header(log_time)?;
            let n = m.u32()?;
            let mut poses = Vec::new();
            for _ in 0..n {
                let (t, _) = m.header(log_time)?;
                poses.push(m.pose(t)?);
            }
            if f.paths.get(&channel).is_none_or(|(old, ..)| t >= *old) {
                f.paths.insert(channel, (t, frame, poses));
            }
        }
        Ty::Cloud => {
            let (t, _) = m.header(log_time)?;
            f.first_sweep = Some(f.first_sweep.map_or(t, |s| s.min(t)));
            let (h, w) = (m.u32()? as usize, m.u32()? as usize);
            // A sweep cannot have more points than its message has bytes.
            *f.points.entry(channel).or_default() += h.checked_mul(w)?.min(data.len());
        }
        Ty::Scan | Ty::EchoScan => {
            let (t, _) = m.header(log_time)?;
            f.first_sweep = Some(f.first_sweep.map_or(t, |s| s.min(t)));
            for _ in 0..7 {
                m.f32()?;
            }
            *f.points.entry(channel).or_default() += (m.u32()? as usize).min(data.len());
        }
        Ty::Joints => {
            let (t, _) = m.header(log_time)?;
            let names = (0..m.u32()?).map(|_| m.str()).collect::<Option<Vec<_>>>()?;
            // Drivers without encoders leave the positions out.
            for (_, name) in (0..m.u32()?).zip(names) {
                let q = m.f64()?;
                if q.is_finite() {
                    match f.joints.get_mut(name) {
                        Some(track) => track.push((t, q)),
                        None => drop(f.joints.insert(name.into(), vec![(t, q)])),
                    }
                }
            }
        }
        Ty::Description => f.robot = Some(m.str()?.into()),
    }
    Some(())
}

// ---- frames ----

/// The TF tree: every frame's parent and its pose in it over time.
#[derive(Default)]
struct Frames(HashMap<String, (String, Vec<Pose>)>);

impl Frames {
    fn matrix_at(poses: &[Pose], t: f64) -> DMat4 {
        let i = poses.partition_point(|p| p.time <= t);
        let (Some(a), Some(b)) = (i.checked_sub(1).and_then(|k| poses.get(k)), poses.get(i)) else {
            // Before the first or after the last sample: hold it. Static transforms have only one.
            return poses.get(i.min(poses.len().saturating_sub(1))).map_or(DMat4::IDENTITY, Pose::matrix);
        };
        let s = (t - a.time) / (b.time - a.time);
        DMat4::from_rotation_translation(a.rot.slerp(b.rot, s), a.pos.lerp(b.pos, s))
    }

    /// Transform from `frame` to the root of its tree at `t`, and that root's name.
    fn to_root<'a>(&'a self, frame: &'a str, t: f64) -> (DMat4, &'a str) {
        let (mut m, mut at) = (DMat4::IDENTITY, frame);
        // The bound ends a cyclic tree.
        for _ in 0..64 {
            let Some((parent, poses)) = self.0.get(at) else { break };
            m = Self::matrix_at(poses, t) * m;
            at = parent;
        }
        (m, at)
    }

    /// Poses of `frame` in the root of its tree, at every time something between them moved.
    fn path_to_root(&self, frame: &str) -> Vec<Pose> {
        let (mut times, mut at) = (Vec::new(), frame);
        for _ in 0..64 {
            let Some((parent, poses)) = self.0.get(at) else { break };
            if poses.len() > 1 {
                times.extend(poses.iter().map(|p| p.time));
            }
            at = parent;
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        if times.is_empty() {
            times.push(0.0);
        }
        let pose = |time| {
            let (_, rot, pos) = self.to_root(frame, time).0.to_scale_rotation_translation();
            Pose { time, pos, rot }
        };
        times.into_iter().map(pose).collect()
    }
}

// ---- robot ----

type Nested<'a> = &'a dyn Fn(&Path) -> Result<Scene, LoadError>;

/// The robot of a recording: from a file beside it, else from the recording itself.
fn find_robot(path: &Path, described: Option<String>, nested: Nested, notes: &mut Vec<String>) -> Option<Robot> {
    let base = path.parent().unwrap_or(Path::new("."));
    let beside = [path.with_extension("urdf"), base.join("robot.urdf")].into_iter().find(|p| p.is_file());
    let (what, bytes) = match beside {
        Some(p) => {
            (p.display().to_string(), std::fs::read(&p).map_err(|e| notes.push(format!("{}: {e}", p.display()))).ok()?)
        }
        None => ("robot_description".into(), described?.into_bytes()),
    };
    match urdf::build(&what, base, &bytes, nested) {
        Ok(mut r) => {
            notes.push(format!("robot '{}' from {what}", r.scene.name));
            notes.append(&mut r.scene.provenance);
            Some(r)
        }
        Err(e) => {
            notes.push(format!("the robot is not drawn: {e}"));
            None
        }
    }
}

/// Add the robot to the scene, where the recording has it and moving as it did from `start` on.
fn add_robot(scene: &mut Scene, mut robot: Robot, joints: &Tracks, frames: &Frames, start: f64) {
    let relative = |p: &Pose| Pose { time: p.time - start, pos: p.pos, rot: p.rot };
    let tracks = joints.iter().map(|(n, t)| (n.clone(), t.iter().map(|&(t, q)| (t - start, q)).collect())).collect();
    let (mut channels, [by_state, by_tf]) = robot.drive(&tracks, &|child, parent| {
        let (p, poses) = frames.0.get(child)?;
        (p == parent).then(|| poses.iter().map(relative).collect())
    });
    // The link that hangs on something other than the robot places it. TF often starts below the URDF's root.
    let hangs = |l: &&str| frames.0.get(*l).is_some_and(|(parent, _)| !robot.is_link(parent));
    let base = robot.links().find(hangs).map(String::from);
    if let Some(link) = &base {
        let poses: Vec<Pose> = frames.path_to_root(link).iter().map(relative).collect();
        channels.extend(robot.place(link, &poses));
    }
    scene.provenance.push(format!(
        "the robot is {}; {by_state} joints move by joint states, {by_tf} by TF",
        base.map_or("at the origin, as no frame places it".into(), |l| format!("placed by its link {l}"))
    ));
    let nodes = scene.nodes.len();
    let end = channels.iter().filter_map(|c| c.times.last()).copied().fold(0.0, f64::max);
    let metadata = std::mem::take(&mut scene.metadata);
    scene.merge(robot.scene);
    scene.metadata = metadata;
    channels.retain(|c| c.times.len() > 1);
    if channels.is_empty() {
        return;
    }
    for c in &mut channels {
        c.node += nodes;
    }
    if scene.animations.is_empty() {
        scene.animations.push(AnimationClip { name: "robot".into(), channels: Vec::new(), duration: 0.0 });
    }
    let clip = &mut scene.animations[0];
    clip.duration = clip.duration.max(end);
    clip.channels.extend(channels);
}

// ---- sweeps ----

/// Points of one sweep topic in the fixed frame, relative to the scene origin.
#[derive(Default)]
struct Sweep {
    positions: Vec<[f32; 3]>,
    intensity: Vec<f32>,
    colors: Vec<[f32; 4]>,
    time: Vec<f32>,
    /// Time and first point of every message.
    starts: Vec<(f64, usize)>,
}

/// A numeric `PointField` value as `f64`.
fn number(b: &[u8], at: usize, ty: u8, big: bool) -> Option<f64> {
    fn get<const N: usize>(b: &[u8], at: usize, big: bool) -> Option<[u8; N]> {
        let mut v: [u8; N] = b.get(at..at.checked_add(N)?)?.try_into().ok()?;
        if big {
            v.reverse();
        }
        Some(v)
    }
    Some(match ty {
        1 => f64::from(i8::from_le_bytes(get(b, at, big)?)),
        2 => f64::from(*b.get(at)?),
        3 => f64::from(i16::from_le_bytes(get(b, at, big)?)),
        4 => f64::from(u16::from_le_bytes(get(b, at, big)?)),
        5 => f64::from(i32::from_le_bytes(get(b, at, big)?)),
        6 => f64::from(u32::from_le_bytes(get(b, at, big)?)),
        7 => f64::from(f32::from_le_bytes(get(b, at, big)?)),
        8 => f64::from_le_bytes(get(b, at, big)?),
        _ => return None,
    })
}

struct Placement<'a> {
    frames: &'a Frames,
    origin: DVec3,
    start: f64,
    stride: usize,
}

fn sweep(out: &mut Sweep, topic: &Topic, log_time: f64, data: &[u8], place: &Placement) -> Option<()> {
    let mut m = Msg::new(data, topic.ros1)?;
    let (t, frame) = m.header(log_time)?;
    let to_scene = DMat4::from_translation(-place.origin) * place.frames.to_root(&frame, t).0;
    let time = (t - place.start) as f32;
    out.starts.push((t - place.start, out.positions.len()));
    let mut push = |p: DVec3, intensity: f32| {
        let p = to_scene.transform_point3(p);
        let ok = p.is_finite();
        if ok {
            out.positions.push(p.as_vec3().to_array());
            out.intensity.push(intensity);
            out.time.push(time);
        }
        ok
    };
    if matches!(topic.ty, Some(Ty::Scan | Ty::EchoScan)) {
        let angle = m.f32()?;
        m.f32()?;
        let step = m.f32()?;
        m.f32()?;
        m.f32()?;
        let (lo, hi) = (m.f32()?, m.f32()?);
        let mut beams = || if topic.ty == Some(Ty::Scan) { m.floats() } else { m.first_echoes() };
        let (ranges, strength) = (beams()?, beams()?);
        for (i, &r) in ranges.iter().enumerate().step_by(place.stride) {
            if r >= lo && r <= hi {
                let a = f64::from(angle) + i as f64 * f64::from(step);
                let p = DVec3::new(a.cos(), a.sin(), 0.0) * f64::from(r);
                push(p, strength.get(i).copied().unwrap_or(f32::NAN));
            }
        }
        return Some(());
    }
    let (h, w) = (m.u32()? as usize, m.u32()? as usize);
    let mut fields: HashMap<&str, (usize, u8)> = HashMap::new();
    for _ in 0..m.u32()? {
        let (name, offset, ty) = (m.str()?, m.u32()? as usize, m.u8()?);
        m.u32()?;
        fields.insert(name, (offset, ty));
    }
    let big = m.u8()? != 0;
    let (step, row) = (m.u32()? as usize, m.u32()? as usize);
    let points = m.block()?;
    let xyz = [*fields.get("x")?, *fields.get("y")?, *fields.get("z")?];
    let strength = ["intensity", "intensities", "reflectivity", "i"].iter().find_map(|n| fields.get(n).copied());
    let rgb = fields.get("rgb").or_else(|| fields.get("rgba")).copied();
    let linear = |v: u8| srgb_to_linear(f64::from(v) / 255.0) as f32;
    if step == 0 {
        return None;
    }
    for i in (0..h.checked_mul(w)?.min(points.len() / step)).step_by(place.stride) {
        let at = (i / w).checked_mul(row.max(w * step))? + (i % w) * step;
        let get = |(offset, ty): (usize, u8)| number(points, at + offset, ty, big);
        let p = DVec3::new(get(xyz[0])?, get(xyz[1])?, get(xyz[2])?);
        // Drivers mark missing returns as NaN or as the sensor's own position.
        if p == DVec3::ZERO {
            continue;
        }
        let kept = push(p, strength.and_then(get).map_or(f32::NAN, |v| v as f32));
        if let (true, Some((offset, _))) = (kept, rgb) {
            // Packed 0x00RRGGBB, whatever numeric type the field claims.
            let c = number(points, at + offset, 6, big)? as u32;
            out.colors.push([linear((c >> 16) as u8), linear((c >> 8) as u8), linear(c as u8), 1.0]);
        }
    }
    Some(())
}

/// The parts of a topic as one cloud with its sweeps in time order, which is not always the order of the file.
fn in_time_order(parts: Vec<Sweep>) -> (Sweep, Vec<igv_scene::Sweep>) {
    let mut spans: Vec<(f64, &Sweep, std::ops::Range<usize>)> = Vec::new();
    for s in &parts {
        for (i, &(time, start)) in s.starts.iter().enumerate() {
            let end = s.starts.get(i + 1).map_or(s.positions.len(), |n| n.1);
            if end > start {
                spans.push((time, s, start..end));
            }
        }
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total = parts.iter().map(|s| s.positions.len()).sum();
    let colored = parts.iter().all(|s| s.colors.len() == s.positions.len());
    let mut all = Sweep::default();
    all.positions.reserve_exact(total);
    all.intensity.reserve_exact(total);
    all.time.reserve_exact(total);
    all.colors.reserve_exact(if colored { total } else { 0 });
    let mut sweeps = Vec::with_capacity(spans.len());
    for (time, s, r) in spans {
        sweeps.push(igv_scene::Sweep { time, start: all.positions.len() });
        all.positions.extend_from_slice(&s.positions[r.clone()]);
        all.intensity.extend_from_slice(&s.intensity[r.clone()]);
        all.time.extend_from_slice(&s.time[r.clone()]);
        if colored {
            all.colors.extend_from_slice(&s.colors[r]);
        }
    }
    (all, sweeps)
}

/// Make the timeline cover the sweeps, also where no pose was recorded: an animated node that nothing hangs on.
fn add_clock(scene: &mut Scene) {
    let ends = |p: &PointData| Some([p.sweeps.first()?.time, p.sweeps.last()?.time]);
    let ends: Vec<f64> = scene.points.iter().filter_map(ends).flatten().collect();
    let first = ends.iter().copied().fold(f64::INFINITY, f64::min);
    let last = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(first.is_finite() && last > first) {
        return;
    }
    if scene.animations.is_empty() {
        scene.animations.push(AnimationClip { name: "sweeps".into(), channels: Vec::new(), duration: 0.0 });
    }
    let clip = &mut scene.animations[0];
    clip.duration = clip.duration.max(last);
    clip.channels.push(AnimationChannel {
        node: scene.nodes.len(),
        path: ChannelPath::Translation,
        interpolation: Interpolation::Linear,
        times: vec![first, last],
        values: vec![0.0; 6],
    });
    scene.nodes.push(SceneNode { name: "clock".into(), ..Default::default() });
}

// ---- loading ----

/// Where the messages of a recording are.
enum Source<'a> {
    /// Chunks and the messages outside them.
    Records(Container, Vec<Chunk<'a>>, Vec<(u32, f64, &'a [u8])>),
    Db3(Db3<'a>),
}

impl Source<'_> {
    /// Run `f` over every message, part by part in parallel, and return one accumulator per part in file order.
    fn for_messages<A: Default + Send>(&self, f: impl Fn(&mut A, u32, f64, &[u8]) + Sync) -> Result<Vec<A>, String> {
        match self {
            Self::Records(container, chunks, loose) => for_records(*container, chunks, loose, f),
            Self::Db3(d) => Ok(d.for_messages(f)),
        }
    }
}

/// A ROS 2 recording in SQLite.
struct Db3<'a> {
    db: sqlite::Db<'a>,
    leaves: Vec<u32>,
    /// Columns of the topic, the time and the message.
    columns: [usize; 3],
    /// Messages that could not be read.
    bad: AtomicUsize,
}

impl<'a> Db3<'a> {
    fn open(bytes: &'a [u8], tables: &mut Tables) -> Result<Self, String> {
        let db = sqlite::Db::open(bytes)?;
        let find = |name: &str, columns: &[&str]| {
            let table = db.table(name)?;
            let at = columns.iter().map(|c| table.column(c)).collect::<Option<Vec<_>>>()?;
            Some((db.table_leaves(&table), at))
        };
        let none = "an SQLite file, but not a ROS 2 recording";
        let (leaves, at) = find("topics", &["name", "type", "serialization_format"]).ok_or(none)?;
        for leaf in leaves {
            db.rows(leaf, |id, record| {
                let text = |v: &[sqlite::Value], c: usize| v.get(at[c])?.text().map(String::from);
                if let Some(v) = sqlite::values(record)
                    && let (Some(name), Some(ty), Some(encoding)) = (text(&v, 0), text(&v, 1), text(&v, 2))
                    && let Ok(id) = u32::try_from(id)
                {
                    tables.channels.insert(id, (name, Ok(ty), encoding));
                }
            });
        }
        let (leaves, at) = find("messages", &["topic_id", "timestamp", "data"]).ok_or(none)?;
        Ok(Self { db, leaves, columns: [at[0], at[1], at[2]], bad: AtomicUsize::new(0) })
    }

    fn for_messages<A: Default + Send>(&self, f: impl Fn(&mut A, u32, f64, &[u8]) + Sync) -> Vec<A> {
        let bad = AtomicUsize::new(0);
        let part = |leaves: &[u32]| {
            let mut acc = A::default();
            for &leaf in leaves {
                let mut unread = 0;
                unread += self.db.rows(leaf, |_, record| {
                    if self.message(record, |topic, time, data| f(&mut acc, topic, time, data)).is_none() {
                        bad.fetch_add(1, Ordering::Relaxed);
                    }
                });
                bad.fetch_add(unread, Ordering::Relaxed);
            }
            acc
        };
        let all = self.leaves.par_chunks(self.leaves.len().div_ceil(256).max(1)).map(part).collect();
        self.bad.store(bad.into_inner(), Ordering::Relaxed);
        all
    }

    fn message(&self, record: &[u8], f: impl FnOnce(u32, f64, &[u8])) -> Option<()> {
        let v = sqlite::values(record)?;
        let [topic, time, data] = self.columns.map(|c| v.get(c).copied());
        let topic = u32::try_from(topic?.int()?).ok()?;
        let (time, data) = (time?.int()? as f64 * 1e-9, data?.bytes()?);
        // Recorders can compress every message by itself. No message begins like a zstd frame.
        if data.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            let mut out = Vec::new();
            ruzstd::decoding::StreamingDecoder::new(data).ok()?.take(MAX_CHUNK).read_to_end(&mut out).ok()?;
            f(topic, time, &out);
        } else {
            f(topic, time, data);
        }
        Some(())
    }
}

/// Messages outside chunks come last.
fn for_records<A: Default + Send>(
    container: Container,
    chunks: &[Chunk],
    loose: &[(u32, f64, &[u8])],
    f: impl Fn(&mut A, u32, f64, &[u8]) + Sync,
) -> Result<Vec<A>, String> {
    let mut all = chunks
        .par_iter()
        .map(|c| {
            let records = chunk_records(c)?;
            let (mut t, mut acc) = (Take(&records), A::default());
            while let Some(r) = next_record(&mut t, container) {
                if let Record::Message { channel, time, data } = r {
                    f(&mut acc, channel, time, data);
                }
            }
            Ok(acc)
        })
        .collect::<Result<Vec<A>, String>>()?;
    let mut acc = A::default();
    for &(channel, time, data) in loose {
        f(&mut acc, channel, time, data);
    }
    all.push(acc);
    Ok(all)
}

#[derive(Default)]
struct Tables {
    schemas: HashMap<u16, String>,
    /// Topic, type or schema id, and encoding.
    channels: BTreeMap<u32, (String, Result<String, u16>, String)>,
}

impl Tables {
    fn add(&mut self, r: &Record) {
        match *r {
            Record::Schema { id, name } => {
                self.schemas.insert(id, name.into());
            }
            Record::Channel { id, schema, topic, encoding } => {
                self.channels.insert(id, (topic.into(), Err(schema), encoding.into()));
            }
            Record::Connection { id, topic, ty } => {
                self.channels.insert(id, (topic.into(), Ok(ty.into()), "ros1".into()));
            }
            _ => {}
        }
    }

    fn topics(self) -> BTreeMap<u32, Topic> {
        let Self { schemas, channels } = self;
        let topic = |(name, ty, encoding): (String, Result<String, u16>, String)| {
            let ty_name = ty.unwrap_or_else(|id| schemas.get(&id).cloned().unwrap_or_default());
            let ty = Ty::of(&ty_name)
                .filter(|_| matches!(encoding.as_str(), "ros1" | "cdr"))
                .filter(|t| *t != Ty::Description || name.ends_with("robot_description"));
            Topic { name, ty, ty_name, ros1: encoding == "ros1" }
        };
        channels.into_iter().map(|(id, c)| (id, topic(c))).collect()
    }
}

pub(crate) fn load(path: &Path, nested: Nested) -> Result<Scene, LoadError> {
    let file = std::fs::File::open(path).map_err(|e| map_io(&e, path))?;
    // SAFETY: the map is read-only and dropped before this returns. As with every memory-mapped reader, a program
    // that truncates the file meanwhile could fault it.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| map_io(&e, path))?;
    read_with(path, &map, nested).map_err(|m| LoadError::Parse(format!("{}: {m}", path.display())))
}

fn read_with(path: &Path, bytes: &[u8], nested: Nested) -> Result<Scene, String> {
    let mut tables = Tables::default();
    let (source, format, cut_short) = if bytes.starts_with(sqlite::MAGIC) {
        let d = Db3::open(bytes, &mut tables)?;
        let cut_short = d.db.cut_short();
        (Source::Db3(d), "ROS 2 bag", cut_short)
    } else {
        read_records(bytes, &mut tables)?
    };
    let topics = tables.topics();

    let found = source.for_messages(|f: &mut Found, channel, time, data| {
        f.messages += 1;
        if let Some(topic) = topics.get(&channel).filter(|t| t.ty.is_some())
            && first_pass(f, channel, topic, time, data).is_none()
        {
            f.bad += 1;
        }
    })?;
    let (mut links, mut paths, mut points) = (Vec::new(), BTreeMap::new(), BTreeMap::<u32, usize>::new());
    let (mut messages, mut bad, mut first_sweep) = (0, 0, f64::INFINITY);
    let (mut joints, mut described) = (Tracks::new(), None);
    for f in found {
        links.extend(f.links);
        for (name, track) in f.joints {
            joints.entry(name).or_default().extend(track);
        }
        described = f.robot.or(described);
        messages += f.messages;
        bad += f.bad;
        first_sweep = first_sweep.min(f.first_sweep.unwrap_or(f64::INFINITY));
        for (id, n) in f.points {
            *points.entry(id).or_default() += n;
        }
        for (id, p) in f.paths {
            if paths.get(&id).is_none_or(|(old, ..): &(f64, String, Vec<Pose>)| p.0 >= *old) {
                paths.insert(id, p);
            }
        }
    }
    if links.len() > MAX_POSES {
        return Err(format!("{} poses is over the limit of {MAX_POSES}", links.len()));
    }

    let ty = |id: u32| topics.get(&id).and_then(|t| t.ty);
    let mut frames = Frames::default();
    let mut tracks: BTreeMap<u32, (String, Vec<Pose>)> = BTreeMap::new();
    let mut odometry = Vec::new();
    let copy = |p: &Pose| Pose { time: p.time, pos: p.pos, rot: p.rot };
    for l in links {
        match ty(l.topic) {
            Some(Ty::Tf) => {
                let f = frames.0.entry(l.child).or_default();
                f.0 = l.frame;
                f.1.push(l.pose);
            }
            kind => {
                if matches!(kind, Some(Ty::Odometry | Ty::TransformStamped)) && !l.child.is_empty() {
                    odometry.push((l.child, l.frame.clone(), copy(&l.pose)));
                }
                let track = tracks.entry(l.topic).or_insert_with(|| (l.frame, Vec::new()));
                track.1.push(l.pose);
            }
        }
    }
    // Odometry says where its child frame is, which places sweeps in recordings that lack that part of the tree.
    let known: HashSet<String> = frames.0.keys().cloned().collect();
    for (child, frame, pose) in odometry {
        if !known.contains(&child) && child != frame {
            let f = frames.0.entry(child).or_default();
            f.0 = frame;
            f.1.push(pose);
        }
    }
    for (_, poses) in frames.0.values_mut() {
        poses.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
    for track in joints.values_mut() {
        track.sort_by(|a, b| a.0.total_cmp(&b.0));
        track.dedup_by_key(|s| s.0);
    }
    let mut notes = Vec::new();
    let robot = find_robot(path, described, nested, &mut notes);

    // Trajectories, in the fixed frame.
    let mut named: Vec<(String, Vec<Pose>)> = Vec::new();
    for (id, (_, frame, poses)) in paths {
        tracks.insert(id, (frame, poses));
    }
    for (id, (frame, mut poses)) in tracks {
        for p in &mut poses {
            let m = frames.to_root(&frame, p.time).0 * p.matrix();
            (_, p.rot, p.pos) = m.to_scale_rotation_translation();
        }
        named.push((topics.get(&id).map(|t| t.name.clone()).unwrap_or_default(), poses));
    }
    let length = |p: &[Pose]| p.windows(2).map(|w| w[0].pos.distance(w[1].pos)).sum::<f64>();
    if !named.iter().any(|(_, p)| p.len() > 1) {
        // No pose topic: follow the frames that move against their parent, but not the joints inside the robot.
        for (child, (parent, poses)) in &frames.0 {
            let joint = robot.as_ref().is_some_and(|r| r.is_link(child) && r.is_link(parent));
            if !joint && length(poses) > 1e-3 {
                let at = |p: &Pose| {
                    let (_, rot, pos) = frames.to_root(child, p.time).0.to_scale_rotation_translation();
                    Pose { time: p.time, pos, rot }
                };
                named.push((format!("tf {child}"), poses.iter().map(at).collect()));
            }
        }
    }
    for (_, poses) in &mut named {
        poses.sort_by(|a, b| a.time.total_cmp(&b.time));
    }
    // The longest path is the robot's; it carries the marker.
    named.sort_by(|a, b| length(&b.1).total_cmp(&length(&a.1)).then_with(|| a.0.cmp(&b.0)));
    let left_out = named.len().saturating_sub(MAX_TRACKS);
    named.truncate(MAX_TRACKS);

    let total: usize = points.values().sum();
    if named.iter().all(|(_, p)| p.is_empty()) && total == 0 && robot.is_none() {
        let mut kinds: Vec<&str> = topics.values().map(|t| t.ty_name.as_str()).filter(|n| !n.is_empty()).collect();
        kinds.sort_unstable();
        kinds.dedup();
        return Err(format!(
            "no poses, point clouds or laser scans in {messages} messages (message types: {})",
            if kinds.is_empty() { "none".into() } else { kinds.join(", ") }
        ));
    }

    let mut scene = Scene::new(path.file_stem().and_then(|s| s.to_str()).unwrap_or("recording"));
    scene.metadata.insert("format".into(), format.into());
    scene.metadata.insert("up".into(), "+z".into());
    let first_joint = joints.values().filter_map(|t| t.first()).map(|s| s.0).fold(f64::INFINITY, f64::min);
    let first_sweep = if first_sweep.is_finite() { first_sweep } else { first_joint };
    let first = named.iter().find_map(|(_, p)| p.first());
    let place = Placement {
        frames: &frames,
        origin: first.map_or(DVec3::ZERO, |p| p.pos),
        // The timeline starts with the trajectory; times are kept relative because f32 cannot hold absolute ones.
        start: first.map_or(first_sweep, |p| p.time),
        stride: total.div_ceil(POINT_BUDGET).max(1),
    };

    // Sweeps, now that the whole TF tree is known.
    if total > 0 {
        let failed = AtomicUsize::new(0);
        let parts = source.for_messages(|acc: &mut BTreeMap<u32, Sweep>, channel, time, data| {
            let Some(topic) =
                topics.get(&channel).filter(|t| matches!(t.ty, Some(Ty::Cloud | Ty::Scan | Ty::EchoScan)))
            else {
                return;
            };
            if sweep(acc.entry(channel).or_default(), topic, time, data, &place).is_none() {
                failed.fetch_add(1, Ordering::Relaxed);
            }
        })?;
        bad += failed.into_inner();
        let mut clouds: BTreeMap<u32, Vec<Sweep>> = BTreeMap::new();
        for (id, s) in parts.into_iter().flatten() {
            clouds.entry(id).or_default().push(s);
        }
        for (id, parts) in clouds {
            let (c, sweeps) = in_time_order(parts);
            if c.positions.is_empty() {
                continue;
            }
            let array = |name: &str, values, units: Option<&str>| ScalarArray {
                name: name.into(),
                location: ScalarLocation::Point,
                components: 1,
                values,
                units: units.map(Into::into),
            };
            let flat = c.positions.iter().all(|p| (p[2] - c.positions[0][2]).abs() < 1e-3);
            let colors = if c.colors.len() == c.positions.len() {
                c.colors
            } else if flat {
                // A 2D scanner on level ground: colour along time, like the trajectory.
                let end = c.time.iter().copied().fold(1e-3, f32::max);
                let color = |t: &f32| {
                    let [r, g, b] = ramp(f64::from(t / end));
                    [r, g, b, 1.0]
                };
                c.time.iter().map(color).collect()
            } else {
                height_colors(&c.positions)
            };
            let mut scalars = Vec::new();
            if c.intensity.iter().any(|v| v.is_finite()) {
                scalars.push(array("Intensity", c.intensity, None));
            }
            scalars.push(array("Time", c.time, Some("s")));
            scene.add_points(PointData {
                name: topics.get(&id).map(|t| t.name.clone()).unwrap_or_default(),
                origin: place.origin.to_array(),
                positions: c.positions,
                colors: Some(colors),
                normals: None,
                scalars,
                sweeps,
            });
        }
    }

    for (i, (_, poses)) in named.iter().enumerate() {
        add_path(&mut scene, poses);
        if i == 0 && !poses.is_empty() {
            let size = marker_size(poses.iter().map(|p| p.pos)) * 1.5;
            add_mover(&mut scene, poses, Marker::Body, Lens::DEFAULT, size);
        }
    }

    if let Some(robot) = robot {
        let start = if place.start.is_finite() { place.start } else { 0.0 };
        add_robot(&mut scene, robot, &joints, &frames, start);
    }
    add_clock(&mut scene);

    let kept: usize = scene.points.iter().map(|p| p.positions.len()).sum();
    scene.provenance.push(format!(
        "loaded {} as {format}: {messages} messages, {} topics",
        path.display(),
        topics.len()
    ));
    for (name, poses) in &named {
        scene.provenance.push(format!("{name}: {} poses, path length {:.3}", poses.len(), length(poses)));
    }
    scene.provenance.extend(notes);
    for p in &scene.points {
        scene.provenance.push(format!("{}: {} points", p.name, p.positions.len()));
    }
    if kept > 0 && !named.iter().any(|(_, p)| length(p) > 1e-3) {
        scene.provenance.push("no motion was recorded, so all sweeps are drawn around the sensor".into());
    }
    if place.stride > 1 {
        scene.provenance.push(format!("kept every {}th of {total} sweep points ({kept})", place.stride));
    }
    let unread: Vec<String> =
        topics.values().filter(|t| t.ty.is_none()).map(|t| format!("{} ({})", t.name, t.ty_name)).collect();
    if !unread.is_empty() {
        scene.provenance.push(format!("topics not shown: {}", unread.join(", ")));
    }
    if left_out > 0 {
        scene.provenance.push(format!("{left_out} shorter trajectories are not drawn"));
    }
    if let Source::Db3(d) = &source {
        bad += d.bad.load(Ordering::Relaxed);
    }
    if bad > 0 {
        scene.provenance.push(format!("{bad} message(s) could not be decoded and were skipped"));
    }
    // Recorders write to a log beside the file first, and move it in when they close it.
    let wal = std::path::PathBuf::from([path.as_os_str(), "-wal".as_ref()].join("".as_ref()));
    if matches!(source, Source::Db3(_)) && std::fs::metadata(&wal).is_ok_and(|m| m.len() > 0) {
        scene.provenance.push(format!("the recording was not closed: what is still in {} is not shown", wal.display()));
    }
    if cut_short {
        scene.provenance.push("the recording ends early; everything before that point is shown".into());
    }
    scene.touch();
    Ok(scene)
}

/// The records of an MCAP file or a bag, and whether the recording was cut short.
fn read_records<'a>(bytes: &'a [u8], tables: &mut Tables) -> Result<(Source<'a>, &'static str, bool), String> {
    let (container, format, magic) = if bytes.starts_with(MCAP_MAGIC) {
        (Container::Mcap, "MCAP", MCAP_MAGIC)
    } else if bytes.starts_with(BAG_MAGIC) {
        (Container::Bag, "ROS bag", BAG_MAGIC)
    } else {
        return Err("not an MCAP file, a ROS 1 bag (version 2.0) or a ROS 2 .db3 file".into());
    };
    let (mut chunks, mut loose) = (Vec::new(), Vec::new());
    let mut t = Take(&bytes[magic.len()..]);
    let mut rest = t.0;
    while let Some(r) = next_record(&mut t, container) {
        rest = t.0;
        match r {
            Record::Chunk { compression, size, data } => chunks.push(Chunk { compression, size, data }),
            Record::Message { channel, time, data } => loose.push((channel, time, data)),
            r => tables.add(&r),
        }
    }
    // A complete MCAP ends in its magic, which is no record. Anything else left over is a recording cut short.
    let cut_short = !(rest.is_empty() || container == Container::Mcap && rest == MCAP_MAGIC);
    // Both formats repeat the channels at the end; a file without that index has them only inside the chunks.
    if !chunks.is_empty() && (cut_short || tables.channels.is_empty()) {
        for c in &chunks {
            let records = chunk_records(c)?;
            let mut t = Take(&records);
            while let Some(r) = next_record(&mut t, container) {
                tables.add(&r);
            }
        }
    }
    Ok((Source::Records(container, chunks, loose), format, cut_short))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Serialises like ROS 1 (packed) or CDR (aligned, little endian).
    struct Out {
        b: Vec<u8>,
        ros1: bool,
    }

    impl Out {
        fn new(ros1: bool) -> Self {
            Self { b: Vec::new(), ros1 }
        }
        fn put<const N: usize>(&mut self, v: [u8; N]) -> &mut Self {
            while !self.ros1 && !self.b.len().is_multiple_of(N) {
                self.b.push(0);
            }
            self.b.extend(v);
            self
        }
        fn u32(&mut self, v: usize) -> &mut Self {
            self.put((v as u32).to_le_bytes())
        }
        fn str(&mut self, s: &str) -> &mut Self {
            let nul = usize::from(!self.ros1);
            self.u32(s.len() + nul);
            self.b.extend(s.as_bytes());
            self.b.extend(std::iter::repeat_n(0, nul));
            self
        }
        fn header(&mut self, t: u32, frame: &str) -> &mut Self {
            if self.ros1 {
                self.u32(7);
            }
            self.u32(t as usize).u32(500_000_000).str(frame)
        }
        fn pose(&mut self, p: [f64; 3], q: [f64; 4]) -> &mut Self {
            for v in p.iter().chain(&q) {
                self.put(v.to_le_bytes());
            }
            self
        }
        fn done(&mut self) -> Vec<u8> {
            let head: &[u8] = if self.ros1 { &[] } else { &[0, 1, 0, 0] };
            [head, &self.b].concat()
        }
    }

    fn read(path: &Path, bytes: &[u8]) -> Result<Scene, String> {
        read_with(path, bytes, &|_| Err(LoadError::Parse("no meshes here".into())))
    }

    const H: f64 = std::f64::consts::FRAC_1_SQRT_2;

    /// Odometry (map to base) moving along +x and turning left, a lidar 2 m above the base through static TF, and a
    /// sweep of three points (one of them missing) per pose.
    fn messages(ros1: bool) -> Vec<(u16, Vec<u8>)> {
        let mut out = vec![(1, {
            let mut o = Out::new(ros1);
            o.u32(1).header(1, "base").str("/lidar").pose([0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0]);
            o.done()
        })];
        for (i, (p, q)) in
            [([0.0; 3], [0.0, 0.0, 0.0, 1.0]), ([4.0, 0.0, 0.0], [0.0, 0.0, H, H])].into_iter().enumerate()
        {
            let t = 1_700_000_000 + i as u32;
            let mut o = Out::new(ros1);
            o.header(t, "map").str("base").pose(p, q);
            out.push((0, o.done()));
            let mut o = Out::new(ros1);
            o.header(t, "lidar").u32(1).u32(3).u32(4);
            for (k, name) in ["x", "y", "z", "intensity"].iter().enumerate() {
                o.str(name).u32(4 * k).put([7]).u32(1);
            }
            o.put([0]).u32(16).u32(48).u32(48);
            for v in [1.0f32, 0.0, 0.0, 9.0, f32::NAN, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0] {
                o.b.extend(v.to_le_bytes());
            }
            o.put([1]);
            out.push((2, o.done()));
        }
        out
    }

    const TOPICS: [(&str, &str); 3] =
        [("/odom", "nav_msgs/Odometry"), ("/tf_static", "tf2_msgs/TFMessage"), ("/points", "sensor_msgs/PointCloud2")];

    fn block(b: &[u8]) -> Vec<u8> {
        [&(b.len() as u32).to_le_bytes(), b].concat()
    }

    fn compress(how: &str, b: &[u8]) -> Vec<u8> {
        match how {
            "lz4" => {
                let mut e = lz4_flex::frame::FrameEncoder::new(Vec::new());
                e.write_all(b).unwrap();
                e.finish().unwrap()
            }
            "zstd" => ruzstd::encoding::compress_to_vec(b, ruzstd::encoding::CompressionLevel::Fastest),
            _ => b.to_vec(),
        }
    }

    /// `index`: channels are repeated after the chunk, as in a recording that was closed properly.
    fn mcap(ros1: bool, how: &str, index: bool) -> Vec<u8> {
        let rec = |op: u8, body: Vec<u8>| [&[op][..], &(body.len() as u64).to_le_bytes(), &body].concat();
        let mut channels = Vec::new();
        for (i, (topic, ty)) in TOPICS.iter().enumerate() {
            let id = (i as u16).to_le_bytes();
            let ty = if ros1 { (*ty).to_string() } else { ty.replace('/', "/msg/") };
            // Schema ids start at 1.
            let schema = (i as u16 + 1).to_le_bytes();
            channels.extend(rec(3, [&schema[..], &block(ty.as_bytes()), &block(b"ros2msg"), &block(b"")].concat()));
            let encoding: &[u8] = if ros1 { b"ros1" } else { b"cdr" };
            channels
                .extend(rec(4, [&id, &schema, &block(topic.as_bytes())[..], &block(encoding), &block(b"")].concat()));
        }
        let mut inner = channels.clone();
        for (c, m) in messages(ros1) {
            inner.extend(rec(5, [&c.to_le_bytes()[..], &[0; 20], &m].concat()));
        }
        let packed = compress(how, &inner);
        let mut chunk = [&[0u8; 16][..], &(inner.len() as u64).to_le_bytes(), &[0; 4], &block(how.as_bytes())].concat();
        chunk.extend((packed.len() as u64).to_le_bytes());
        chunk.extend(packed);
        let mut f = [MCAP_MAGIC, &rec(1, [block(b""), block(b"t")].concat()), &rec(6, chunk)].concat();
        if index {
            f.extend(rec(0x0F, vec![0; 4]));
            f.extend(channels);
            f.extend(rec(2, vec![0; 20]));
            f.extend(MCAP_MAGIC);
        }
        f
    }

    fn bag(how: &str, index: bool) -> Vec<u8> {
        let rec = |fields: &[(&str, &[u8])], data: &[u8]| {
            let h: Vec<u8> = fields.iter().flat_map(|(k, v)| block(&[k.as_bytes(), b"=", v].concat())).collect();
            [block(&h), block(data)].concat()
        };
        let mut connections = Vec::new();
        for (i, (topic, ty)) in TOPICS.iter().enumerate() {
            let data = block(&[b"type=", ty.as_bytes()].concat());
            let id = (i as u32).to_le_bytes();
            connections.extend(rec(&[("op", &[7]), ("conn", &id), ("topic", topic.as_bytes())], &data));
        }
        let mut inner = connections.clone();
        for (c, m) in messages(true) {
            inner.extend(rec(&[("op", &[2]), ("conn", &u32::from(c).to_le_bytes()), ("time", &[0; 8])], &m));
        }
        let size = (inner.len() as u32).to_le_bytes();
        let mut f = [BAG_MAGIC, &rec(&[("op", &[3])], &[b' '; 64])].concat();
        f.extend(rec(&[("op", &[5]), ("compression", how.as_bytes()), ("size", &size)], &compress(how, &inner)));
        if index {
            f.extend(connections);
        }
        f
    }

    fn db3(zstd: bool) -> Vec<u8> {
        use sqlite::Value::{Bytes, Int, Null};
        let msgs: Vec<_> = messages(false)
            .into_iter()
            .map(|(topic, m)| (topic, if zstd { compress("zstd", &m) } else { m }))
            .collect();
        let ty: Vec<_> = TOPICS.iter().map(|t| t.1.replace('/', "/msg/")).collect();
        let topics = TOPICS.iter().zip(&ty);
        let topics = topics.map(|(t, ty)| vec![Null, Bytes(t.0.as_bytes()), Bytes(ty.as_bytes()), Bytes(b"cdr")]);
        let rows = msgs.iter().map(|(topic, m)| vec![Null, Int(i64::from(*topic) + 1), Int(1), Bytes(m)]);
        sqlite::tests::database(&[
            (
                "topics",
                "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,type TEXT,serialization_format TEXT)",
                topics.collect(),
            ),
            (
                "messages",
                "CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER,timestamp INTEGER,data BLOB NOT NULL)",
                rows.collect(),
            ),
        ])
    }

    fn check(what: &str, s: &Scene) {
        let p = &s.points[0];
        assert_eq!((s.points.len(), p.name.as_str(), p.positions.len()), (1, "/points", 4), "{what}");
        // Both returns of each pose: the sensor is 2 m up, and the second pose is at x = 4, turned left.
        for (got, want) in p.positions.iter().zip([[1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [4.0, 1.0, 2.0], [3.0, 0.0, 2.0]])
        {
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "{what}: {:?}", p.positions);
            }
        }
        let scalar = |n: &str| p.scalars.iter().find(|s| s.name == n).unwrap().values.clone();
        assert_eq!(scalar("Intensity"), [9.0, 5.0, 9.0, 5.0], "{what}");
        assert_eq!(scalar("Time"), [0.0, 0.0, 1.0, 1.0], "{what}");
        let sweeps: Vec<_> = p.sweeps.iter().map(|s| (s.time, s.start)).collect();
        assert_eq!(sweeps, [(0.0, 0), (1.0, 2)], "{what}");
        assert_eq!(s.animations.len(), 1, "{what}");
        assert!((s.animations[0].duration - 1.0).abs() < 1e-6, "{what}");
    }

    #[test]
    fn mcap_and_bags_agree() {
        for zstd in [false, true] {
            let file = db3(zstd);
            assert!(looks_like_ros(&file));
            check("db3", &read(Path::new("t.db3"), &file).unwrap());
        }
        for index in [true, false] {
            for how in ["", "lz4", "zstd"] {
                for ros1 in [false, true] {
                    let what = format!("mcap ros1={ros1} '{how}' index={index}");
                    let s =
                        read(Path::new("t.mcap"), &mcap(ros1, how, index)).unwrap_or_else(|e| panic!("{what}: {e}"));
                    check(&what, &s);
                }
            }
            for how in ["none", "lz4"] {
                let what = format!("bag '{how}' index={index}");
                check(&what, &read(Path::new("t.bag"), &bag(how, index)).unwrap_or_else(|e| panic!("{what}: {e}")));
            }
        }
        let e = read(Path::new("t.bag"), &bag("rar", true)).unwrap_err();
        assert!(e.contains("unknown chunk compression 'rar'"), "{e}");
    }

    #[test]
    fn scans_use_the_first_echo() {
        for (ty, echo) in [(Ty::Scan, false), (Ty::EchoScan, true)] {
            let mut o = Out::new(true);
            o.header(1, "laser");
            // From 0 rad in quarter turns, valid from 0.1 m to 30 m.
            for v in [0.0f32, 3.0, std::f32::consts::FRAC_PI_2, 0.0, 0.0, 0.1, 30.0] {
                o.put(v.to_le_bytes());
            }
            for beams in [[2.0f32, 99.0, 3.0], [7.0, 8.0, 9.0]] {
                o.u32(3);
                for v in beams {
                    if echo {
                        o.u32(2).put(v.to_le_bytes()).put(1.0f32.to_le_bytes());
                    } else {
                        o.put(v.to_le_bytes());
                    }
                }
            }
            let topic = Topic { name: "/scan".into(), ty: Some(ty), ty_name: String::new(), ros1: true };
            let frames = Frames::default();
            let place = Placement { frames: &frames, origin: DVec3::ZERO, start: 0.0, stride: 1 };
            let mut s = Sweep::default();
            sweep(&mut s, &topic, 0.0, &o.done(), &place).unwrap();
            assert_eq!(s.intensity, [7.0, 9.0], "the beam out of range is dropped");
            assert!((s.positions[0][0] - 2.0).abs() < 1e-6 && (s.positions[1][0] + 3.0).abs() < 1e-6);
        }
    }

    /// The description hangs a lidar mast (`lift`) and an arm on `base`, whose URDF root is a link TF does not know.
    /// `lift` is only in TF; `arm` only in the joint states, and `claw` mimics it.
    #[test]
    fn robots_move_as_recorded() {
        const ROBOT: &str = r#"<robot name="r"><link name="footprint"/><link name="base"/><link name="lift"/>
          <link name="arm"><visual><geometry><box size="1 1 1"/></geometry></visual></link><link name="claw"/>
          <joint name="up" type="fixed"><parent link="footprint"/><child link="base"/><origin xyz="0 0 0.5"/></joint>
          <joint name="mast" type="prismatic"><parent link="base"/><child link="lift"/><origin xyz="0 0 1"/>
            <axis xyz="0 0 1"/></joint>
          <joint name="elbow" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="1 0 0"/>
            <axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint>
          <joint name="claw" type="prismatic"><parent link="arm"/><child link="claw"/><axis xyz="1 0 0"/>
            <mimic joint="elbow" multiplier="2"/></joint></robot>"#;
        for ros1 in [false, true] {
            let mut msgs = vec![(0, {
                let mut o = Out::new(ros1);
                o.str(ROBOT);
                o.done()
            })];
            for (t, x, lift, q) in [(1_700_000_000, 0.0, 1.0, 0.0), (1_700_000_002, 4.0, 3.0, 2.0 * H * H)] {
                let mut o = Out::new(ros1);
                o.u32(2).header(t, "map").str("base").pose([x, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0]);
                o.header(t, "base").str("lift").pose([0.0, 0.0, lift], [0.0, 0.0, 0.0, 1.0]);
                msgs.push((1, o.done()));
                let mut o = Out::new(ros1);
                o.header(t, "").u32(2).str("wheel").str("elbow").u32(2).put(9.0f64.to_le_bytes()).put(q.to_le_bytes());
                o.u32(0).u32(0);
                msgs.push((2, o.done()));
            }
            let topics =
                [(0, "/robot_description", Ty::Description), (1, "/tf", Ty::Tf), (2, "/joint_states", Ty::Joints)];
            let topics: BTreeMap<u32, Topic> = topics
                .into_iter()
                .map(|(i, name, ty)| (i, Topic { name: name.into(), ty: Some(ty), ty_name: String::new(), ros1 }))
                .collect();
            let mut f = Found::default();
            for (topic, data) in &msgs {
                first_pass(&mut f, *topic, &topics[topic], 0.0, data).expect("message");
            }
            let mut frames = Frames::default();
            for l in f.links {
                let e = frames.0.entry(l.child).or_default();
                e.0 = l.frame;
                e.1.push(l.pose);
            }
            let mut notes = Vec::new();
            let none: Nested = &|_| Err(LoadError::Parse("no".into()));
            let robot = find_robot(Path::new("nowhere/t.bag"), f.robot, none, &mut notes).expect("robot");
            let mut s = Scene::new("s");
            s.nodes.push(SceneNode::default());
            add_robot(&mut s, robot, &f.joints, &frames, 1_700_000_000.5);
            assert!(
                s.provenance.iter().any(|p| p.contains("link base; 2 joints move by joint states, 1 by TF")),
                "{:?}",
                s.provenance
            );
            let mut at = |t: f64, link: &str| {
                assert!(s.evaluate_animation(&[0], t));
                let i = s.nodes.iter().position(|n| n.name == link).unwrap();
                DMat4::from_cols_array(&s.nodes[i].world_transform.unwrap()).w_axis.truncate()
            };
            let q = 1.0f64;
            for (t, link, want) in [
                (0.0, "footprint", DVec3::ZERO),
                (2.0, "footprint", DVec3::new(4.0, 0.0, 0.0)),
                (1.0, "lift", DVec3::new(2.0, 0.0, 2.5)),
                (2.0, "arm", DVec3::new(5.0, 0.0, 0.5)),
                (2.0, "claw", DVec3::new(5.0 + 2.0 * q.cos(), 2.0 * q.sin(), 0.5)),
            ] {
                assert!(at(t, link).distance(want) < 1e-6, "{link} at {t}: {}", at(t, link));
            }
        }
    }

    #[test]
    fn sweeps_are_put_in_time_order() {
        let part = |x: &[f32], starts: &[(f64, usize)]| Sweep {
            positions: x.iter().map(|&x| [x, 0.0, 0.0]).collect(),
            intensity: x.to_vec(),
            time: x.to_vec(),
            starts: starts.to_vec(),
            ..Default::default()
        };
        // The second part starts before the first one ends, and has a sweep without points.
        let (c, s) =
            in_time_order(vec![part(&[1.0, 1.0, 3.0], &[(1.0, 0), (3.0, 2)]), part(&[2.0], &[(2.5, 0), (2.0, 0)])]);
        assert_eq!(c.intensity, [1.0, 1.0, 2.0, 3.0]);
        assert_eq!(s.iter().map(|s| (s.time, s.start)).collect::<Vec<_>>(), [(1.0, 0), (2.0, 2), (3.0, 3)]);
    }

    #[test]
    fn tf_interpolates_and_survives_cycles() {
        let pose = |t, x| Pose { time: t, pos: DVec3::new(x, 0.0, 0.0), rot: DQuat::IDENTITY };
        let mut f = Frames::default();
        f.0.insert("b".into(), ("a".into(), vec![pose(0.0, 0.0), pose(2.0, 4.0)]));
        for (t, x) in [(-1.0, 0.0), (0.5, 1.0), (2.0, 4.0), (9.0, 4.0)] {
            let (m, root) = f.to_root("b", t);
            assert_eq!((m.w_axis.x, root), (x, "a"), "at {t}");
        }
        f.0.insert("a".into(), ("b".into(), vec![pose(0.0, 1.0)]));
        f.to_root("b", 0.0);
    }

    #[test]
    fn sweeps_without_motion_are_timed_from_the_first() {
        let mut m = mcap(false, "", true);
        // Rename both pose types so that only the sweeps are left.
        for name in [&b"nav_msgs/msg/Odometry"[..], b"tf2_msgs/msg/TFMessage"] {
            while let Some(i) = m.windows(name.len()).position(|w| w == name) {
                m[i] = b'x';
            }
        }
        let s = read(Path::new("t.mcap"), &m).unwrap();
        let time = s.points[0].scalars.iter().find(|s| s.name == "Time").unwrap();
        assert_eq!(time.values, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(s.animation_range(&[0]), Some((0.0, 1.0)));
        assert!(s.provenance.iter().any(|p| p.contains("no motion")), "{:?}", s.provenance);
    }

    /// Recordings that are cut short or damaged load what they can or fail with an error.
    #[test]
    fn only_recordings_cut_short_say_so() {
        for whole in [mcap(false, "", true), mcap(false, "zstd", true), bag("none", true), bag("lz4", true)] {
            let early = |b: &[u8]| read(Path::new("t"), b).unwrap().provenance.iter().any(|p| p.contains("ends early"));
            assert!(!early(&whole));
            assert!(early(&whole[..whole.len() - 3]));
        }
    }

    #[test]
    fn damaged_recordings_do_not_panic() {
        for good in [
            db3(false),
            db3(true),
            mcap(false, "", true),
            mcap(false, "zstd", true),
            bag("none", true),
            bag("lz4", true),
        ] {
            for n in (0..good.len()).step_by(41) {
                let _ = read(Path::new("t"), &good[..n]);
                let mut b = good.clone();
                b[n] ^= 0xA5;
                let _ = read(Path::new("t"), &b);
            }
        }
    }
}
