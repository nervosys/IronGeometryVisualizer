//! Streamlines: integral curves of a point vector field through a tetrahedral volume (CFD post-processing).
//!
//! Method: classical fourth-order Runge-Kutta in `f64` on the piecewise-linear field (barycentric interpolation in
//! the containing tetrahedron). The step is a fixed arc length, `step_fraction` times the size of the current
//! tetrahedron (the cube root of its volume), so the integration adapts to the local mesh without error control.
//! A trace ends when it leaves the volume (the last step is shortened by bisection so the curve reaches the
//! boundary), when the local speed falls below `min_speed`, or at the length or step caps.
//!
//! Point location: tetrahedron face adjacency is built once alongside a 3D uniform spatial grid ([`TetGrid`]);
//! each query walks from the previous cell towards the point across the face with the most negative barycentric
//! weight and falls back to the spatial grid when reaching a boundary or non-convex gap.
//!
//! When [`StreamOptions::follow_walls`] is enabled, a trace that hits a boundary face with a non-zero tangential
//! velocity projects the velocity onto the boundary plane (or the intersection edge of two adjacent boundary faces)
//! and slides along the wall until the tangential speed drops below `min_speed`, an outlet is reached, or the step
//! leaves the volume. Named boundary-patch seeding is provided by [`patch_seeds`].
//!
//! The result is one [`MeshData`] of line segments (or tubes). Every vertex carries every point array of the volume
//! interpolated there, the field magnitude (`<field> magnitude`), the integration time (`integration time`, signed:
//! negative on the backward part, 0 at the seed), the arc length from the seed (`arc length`, signed the same way)
//! and the streamline number (`streamline`), so colouring works.
//!
//! Field lines ([`field_lines`]) use the same integrator on any vector field (magnetic B, electric E): both directions
//! by default, closed-loop detection (a trace that comes back within a tolerance of its seed after a minimum arc
//! length ends there with [`StopReason::Closed`], and the other direction is skipped), and a cell-data field averaged
//! to the points first (each source cell once, as in the calculator). [`Seeds::Magnitude`] places seeds with a
//! probability proportional to the field magnitude times the cell volume, so line density follows field strength;
//! it is deterministic for a given seed (an inline SplitMix64 generator).
//!
//! Todo: following walls (sliding along no-slip boundaries) is not done; a trace simply ends where it leaves the
//! volume. Point location has no spatial index, so a point outside the volume costs a full scan.

use crate::probe::{TetGrid, tet_bary};
use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::volume::{VolumeMesh, boundary_faces};
use glam::{DMat3, DVec3};
use std::collections::HashMap;

const NONE: u32 = u32::MAX;
const TOL: f64 = 1e-9;
pub(crate) const MAX_SEEDS: usize = 100_000;

/// Which way to integrate from a seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDirection {
    Forward,
    Backward,
    Both,
}

impl StreamDirection {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "forward" => Some(Self::Forward),
            "backward" => Some(Self::Backward),
            "both" => Some(Self::Both),
            _ => None,
        }
    }
}

/// Why a trace ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    LeftVolume,
    ZeroSpeed,
    MaxLength,
    MaxSteps,
    /// The trace came back to its seed (closed-loop detection, see [`StreamOptions::closed_loops`]).
    Closed,
}

impl StopReason {
    pub fn name(self) -> &'static str {
        match self {
            StopReason::LeftVolume => "left_volume",
            StopReason::ZeroSpeed => "zero_speed",
            StopReason::MaxLength => "max_length",
            StopReason::MaxSteps => "max_steps",
            StopReason::Closed => "closed",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StreamOptions {
    pub direction: StreamDirection,
    /// Step length as a fraction of the local tetrahedron size. Default 0.25.
    pub step_fraction: f64,
    /// Cap on the arc length of each direction, in source units. `None`: 10 times the bounds diagonal.
    pub max_length: Option<f64>,
    /// Cap on the steps of each direction. Default 10 000.
    pub max_steps: usize,
    /// Stop below this speed. `None`: 1e-6 of the largest magnitude of the field.
    pub min_speed: Option<f64>,
    /// Build tubes of this radius instead of line segments.
    pub tube_radius: Option<f64>,
    /// Sides of a tube (at least 3). Default 8.
    pub tube_sides: usize,
    /// End a trace that returns within `closed_tolerance` of its seed after `min_loop_length` of arc length, with
    /// [`StopReason::Closed`]; the last point is moved onto the seed so the loop closes, and with
    /// [`StreamDirection::Both`] the backward part is skipped. Default off (on for [`StreamOptions::field_lines`]).
    pub closed_loops: bool,
    /// Distance from the seed (to a step's segment) that counts as returning, in source units. `None`: half the size
    /// of the seed's tetrahedron (the cube root of its volume).
    pub closed_tolerance: Option<f64>,
    /// Arc length before a return counts, in source units. `None`: four times the tolerance.
    pub min_loop_length: Option<f64>,
    /// Slide tangentially along boundary walls instead of stopping immediately on wall contact. Default off.
    pub follow_walls: bool,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions {
            direction: StreamDirection::Forward,
            step_fraction: 0.25,
            max_length: None,
            max_steps: 10_000,
            min_speed: None,
            tube_radius: None,
            tube_sides: 8,
            closed_loops: false,
            closed_tolerance: None,
            min_loop_length: None,
            follow_walls: false,
        }
    }
}

impl StreamOptions {
    /// The defaults for field lines: both directions and closed-loop detection.
    pub fn field_lines() -> Self {
        StreamOptions { direction: StreamDirection::Both, closed_loops: true, ..Default::default() }
    }
}

/// Where streamlines start. Points are in the volume's own coordinates including its `origin`.
#[derive(Debug, Clone, PartialEq)]
pub enum Seeds {
    Points(Vec<[f64; 3]>),
    /// `count` points from `a` to `b`, both included (one point: the midpoint).
    Line {
        a: [f64; 3],
        b: [f64; 3],
        count: usize,
    },
    /// `count` points on a disc (a sunflower spiral, so the density is even).
    Disc {
        center: [f64; 3],
        normal: [f64; 3],
        radius: f64,
        count: usize,
    },
    /// `nu` x `nv` points on a rectangle centred at `center`, spanned by the full edge vectors `u` and `v`.
    Rect {
        center: [f64; 3],
        u: [f64; 3],
        v: [f64; 3],
        nu: usize,
        nv: usize,
    },
    /// Centroids of boundary faces whose field points into the volume, at most `max_count` (even stride). A simple
    /// stand-in for an inlet patch: it does not know the patches, so every inward-flowing wall face counts too.
    Inlet {
        max_count: usize,
    },
    /// `count` random points inside the volume, each in a tetrahedron picked with probability proportional to the
    /// field magnitude (the mean of its corners) times its volume, uniform inside it. The same `seed` gives the same
    /// points.
    Magnitude {
        count: usize,
        seed: u64,
    },
}

/// SplitMix64 (Steele, Lea and Flood): a small, fast generator, enough for seed placement. Inline so seeding needs
/// no dependency. Also used for glyph and LIC sampling.
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub(crate) fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Seeds weighted by magnitude times volume (see [`Seeds::Magnitude`]).
fn magnitude_seeds(vol: &VolumeMesh, vecs: &[f32], count: usize, seed: u64) -> Result<Vec<[f64; 3]>, String> {
    let mag = |i: u32| {
        let s = &vecs[i as usize * 3..i as usize * 3 + 3];
        s.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()
    };
    let mut cum = Vec::with_capacity(vol.tets.len());
    let mut total = 0.0;
    for (c, t) in vol.tets.iter().enumerate() {
        let w = match corners(vol, c) {
            Some(v) => {
                let volume = (v[1] - v[0]).cross(v[2] - v[0]).dot(v[3] - v[0]).abs() / 6.0;
                let m = t.iter().map(|&i| mag(i)).sum::<f64>() / 4.0;
                volume * m
            }
            None => 0.0,
        };
        if w.is_finite() && w > 0.0 {
            total += w;
        }
        cum.push(total);
    }
    if !(total.is_finite() && total > 0.0) {
        return Err("magnitude seeds need a field that is non-zero somewhere in the volume".into());
    }
    let mut rng = SplitMix64(seed);
    let origin = DVec3::from(vol.origin);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let u = rng.unit() * total;
        let c = cum.partition_point(|&x| x <= u).min(cum.len() - 1);
        let Some(v) = corners(vol, c) else { continue };
        // A uniform point in a tetrahedron by folding the unit cube (Rocchini and Cignoni, 2000).
        let (mut a, mut b, mut d) = (rng.unit(), rng.unit(), rng.unit());
        if a + b > 1.0 {
            a = 1.0 - a;
            b = 1.0 - b;
        }
        if b + d > 1.0 {
            let t = d;
            d = 1.0 - a - b;
            b = 1.0 - t;
        } else if a + b + d > 1.0 {
            let t = d;
            d = a + b + d - 1.0;
            a = 1.0 - b - t;
        }
        let p = v[0] * (1.0 - a - b - d) + v[1] * a + v[2] * b + v[3] * d;
        out.push((p + origin).to_array());
    }
    Ok(out)
}

fn unit(v: DVec3) -> Option<DVec3> {
    let l = v.length();
    (l.is_finite() && l > 0.0).then(|| v / l)
}

/// Two unit vectors perpendicular to `n` (unit) and to each other.
fn basis(n: DVec3) -> (DVec3, DVec3) {
    let a = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let u = n.cross(a).normalize();
    (u, n.cross(u))
}

impl Seeds {
    /// The seed points for the 3-component point array `field` (only inlet and magnitude seeds read it).
    pub fn generate(&self, vol: &VolumeMesh, field: &str) -> Result<Vec<[f64; 3]>, String> {
        match self {
            Seeds::Inlet { .. } | Seeds::Magnitude { .. } => self.generate_with(vol, vector_field(vol, field)?),
            _ => self.generate_with(vol, &[]),
        }
    }

    /// The seed points, with the field's point values (3 per point) in `vecs`.
    pub(crate) fn generate_with(&self, vol: &VolumeMesh, vecs: &[f32]) -> Result<Vec<[f64; 3]>, String> {
        let finite = |v: [f64; 3]| v.iter().all(|x| x.is_finite());
        let pts: Vec<[f64; 3]> = match self {
            Seeds::Points(p) => {
                if p.iter().any(|q| !finite(*q)) {
                    return Err("seed points must be finite".into());
                }
                p.clone()
            }
            Seeds::Line { a, b, count } => {
                if !finite(*a) || !finite(*b) {
                    return Err("line seed ends must be finite".into());
                }
                if *count == 0 || *count > MAX_SEEDS {
                    return Err(format!("line seeds need count between 1 and {MAX_SEEDS}"));
                }
                let (a, b) = (DVec3::from(*a), DVec3::from(*b));
                (0..*count)
                    .map(|i| {
                        let t = if *count == 1 { 0.5 } else { i as f64 / (*count - 1) as f64 };
                        a.lerp(b, t).to_array()
                    })
                    .collect()
            }
            Seeds::Disc { center, normal, radius, count } => {
                if !finite(*center) || !radius.is_finite() || *radius < 0.0 {
                    return Err("disc seeds need a finite centre and a non-negative radius".into());
                }
                let n = unit(DVec3::from(*normal)).ok_or("disc normal must be a non-zero vector")?;
                if *count == 0 || *count > MAX_SEEDS {
                    return Err(format!("disc seeds need count between 1 and {MAX_SEEDS}"));
                }
                let (u, v) = basis(n);
                let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
                (0..*count)
                    .map(|i| {
                        let r = radius * ((i as f64 + 0.5) / *count as f64).sqrt();
                        let th = i as f64 * golden;
                        (DVec3::from(*center) + u * (r * th.cos()) + v * (r * th.sin())).to_array()
                    })
                    .collect()
            }
            Seeds::Rect { center, u, v, nu, nv } => {
                if !finite(*center) || !finite(*u) || !finite(*v) {
                    return Err("rectangle seeds must be finite".into());
                }
                if *nu == 0 || *nv == 0 || nu.saturating_mul(*nv) > MAX_SEEDS {
                    return Err(format!(
                        "rectangle seeds need nu and nv of at least 1 and at most {MAX_SEEDS} in total"
                    ));
                }
                let frac = |i: usize, n: usize| if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 - 0.5 };
                let (c, u, v) = (DVec3::from(*center), DVec3::from(*u), DVec3::from(*v));
                let mut out = Vec::with_capacity(nu * nv);
                for j in 0..*nv {
                    for i in 0..*nu {
                        out.push((c + u * frac(i, *nu) + v * frac(j, *nv)).to_array());
                    }
                }
                out
            }
            Seeds::Inlet { max_count } => {
                if *max_count == 0 {
                    return Err("inlet seeds need max_count of at least 1".into());
                }
                let mut found = Vec::new();
                for (ids, _) in boundary_faces(vol) {
                    let p = ids.map(|i| DVec3::from(vol.positions[i as usize].map(f64::from)));
                    let cross = (p[1] - p[0]).cross(p[2] - p[0]);
                    let Some(n) = unit(cross) else { continue };
                    let f: DVec3 = ids
                        .iter()
                        .map(|&i| {
                            let s = &vecs[i as usize * 3..i as usize * 3 + 3];
                            DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2]))
                        })
                        .sum::<DVec3>()
                        / 3.0;
                    if f.length() > 0.0 && f.dot(n) < -1e-12 * f.length() {
                        // nudge inward so the seed is not on the face itself
                        let nudge = 1e-4 * (cross.length() * 0.5).sqrt();
                        found.push(((p[0] + p[1] + p[2]) / 3.0 - n * nudge + DVec3::from(vol.origin)).to_array());
                    }
                }
                if found.len() > *max_count {
                    let stride = found.len().div_ceil(*max_count);
                    found = found.into_iter().step_by(stride).collect();
                }
                found
            }
            Seeds::Magnitude { count, seed } => {
                if *count == 0 || *count > MAX_SEEDS {
                    return Err(format!("magnitude seeds need count between 1 and {MAX_SEEDS}"));
                }
                magnitude_seeds(vol, vecs, *count, *seed)?
            }
        };
        if pts.len() > MAX_SEEDS {
            return Err(format!("too many seeds (limit {MAX_SEEDS})"));
        }
        Ok(pts)
    }

    /// The row generated seed `i` belongs to, for joining seeds into curves: a rectangle has `nv` rows of `nu`
    /// seeds, every other kind one row.
    pub(crate) fn row_of(&self, i: usize) -> usize {
        match self {
            Seeds::Rect { nu, .. } => i / (*nu).max(1),
            _ => 0,
        }
    }
}

/// The values of the 3-component point array `field`.
pub(crate) fn vector_field<'a>(vol: &'a VolumeMesh, field: &str) -> Result<&'a [f32], String> {
    let a = vol
        .scalars
        .iter()
        .find(|a| a.name == field && a.location == ScalarLocation::Point)
        .ok_or_else(|| format!("volume has no point array named '{field}'"))?;
    if a.components != 3 {
        return Err(format!("'{field}' has {} components; tracing needs a 3-component vector", a.components));
    }
    if a.values.len() != vol.positions.len() * 3 {
        return Err(format!("point array '{field}' does not have one tuple per vertex"));
    }
    Ok(&a.values)
}

/// A sample on a streamline: local position, containing cell, corner weights and signed time.
#[derive(Clone, Copy)]
struct Sample {
    x: DVec3,
    cell: usize,
    w: [f64; 4],
    t: f64,
}

struct Tracer<'a> {
    vol: &'a VolumeMesh,
    vecs: &'a [f32],
    loc: Locator,
}

fn corners(vol: &VolumeMesh, c: usize) -> Option<[DVec3; 4]> {
    let t = vol.tets.get(c)?;
    let mut v = [DVec3::ZERO; 4];
    for (k, &i) in t.iter().enumerate() {
        v[k] = DVec3::from(vol.positions.get(i as usize)?.map(f64::from));
    }
    Some(v)
}

/// Neighbour across the face opposite each vertex of every tetrahedron.
fn adjacency(vol: &VolumeMesh) -> Vec<[u32; 4]> {
    let mut adj = vec![[NONE; 4]; vol.tets.len()];
    let mut open: HashMap<[u32; 3], (u32, usize)> = HashMap::new();
    for (ci, t) in vol.tets.iter().enumerate() {
        for f in 0..4 {
            let mut key = [0u32; 3];
            let mut n = 0;
            for (k, &i) in t.iter().enumerate() {
                if k != f {
                    key[n] = i;
                    n += 1;
                }
            }
            key.sort_unstable();
            match open.remove(&key) {
                Some((other, of)) => {
                    adj[ci][f] = other;
                    adj[other as usize][of] = ci as u32;
                }
                None => {
                    open.insert(key, (ci as u32, f));
                }
            }
        }
    }
    adj
}

/// Point location in a tetrahedral mesh. It depends only on the topology, so one locator serves every snapshot of
/// a series on the same mesh. Walks tetrahedron adjacency from `hint` first and falls back to a 3D uniform spatial
/// grid (`TetGrid`) so out-of-volume and non-convex boundary queries stay O(1) on average instead of scanning every tet.
pub(crate) struct Locator {
    adj: Vec<[u32; 4]>,
    grid: TetGrid,
}

impl Locator {
    pub(crate) fn new(vol: &VolumeMesh) -> Self {
        Locator { adj: adjacency(vol), grid: TetGrid::new(vol) }
    }

    /// Locate `p` (local coordinates) in `vol`, walking from `hint` and falling back to the spatial grid.
    pub(crate) fn locate(&self, vol: &VolumeMesh, p: DVec3, hint: Option<usize>) -> Option<(usize, [f64; 4])> {
        if let Some(mut c) = hint {
            for _ in 0..256 {
                let Some(v) = corners(vol, c) else { break };
                let Some(w) = tet_bary(p, v) else { break };
                let (mi, mw) =
                    w.iter().enumerate().fold((0, f64::INFINITY), |m, (i, &x)| if x < m.1 { (i, x) } else { m });
                if mw >= -TOL {
                    return Some((c, w));
                }
                let Some(&n) = self.adj.get(c).map(|a| &a[mi]) else { break };
                if n == NONE {
                    break;
                }
                c = n as usize;
            }
        }
        self.grid.locate(vol, p)
    }

    /// Walk tetrahedron adjacency from `hint` towards `target` and return the outward unit normal of the first
    /// boundary face crossed, if any. Works even when the blocking boundary face belongs to a neighbouring tet
    /// sharing a crease edge with `hint`.
    pub(crate) fn blocking_boundary_normal(&self, vol: &VolumeMesh, hint: usize, target: DVec3) -> Option<DVec3> {
        let mut c = hint;
        for _ in 0..32 {
            let v = corners(vol, c)?;
            let w = tet_bary(target, v)?;
            let (mi, mw) = w.iter().enumerate().fold((0, f64::INFINITY), |m, (i, &x)| if x < m.1 { (i, x) } else { m });
            if mw >= -TOL {
                return None;
            }
            let n_adj = *self.adj.get(c)?.get(mi)?;
            if n_adj == NONE {
                let mut tri = [DVec3::ZERO; 3];
                let mut k = 0;
                for (i, &vi) in v.iter().enumerate() {
                    if i != mi {
                        tri[k] = vi;
                        k += 1;
                    }
                }
                let mut n = unit((tri[1] - tri[0]).cross(tri[2] - tri[0]))?;
                if n.dot(v[mi] - tri[0]) > 0.0 {
                    n = -n;
                }
                return Some(n);
            }
            c = n_adj as usize;
        }
        None
    }
}

/// The vector array `vecs` (3 components per vertex) interpolated with corner weights `w` in tetrahedron `tet`.
pub(crate) fn interp_vec(vecs: &[f32], tet: &[u32; 4], w: &[f64; 4]) -> DVec3 {
    let mut v = DVec3::ZERO;
    for (k, &i) in tet.iter().enumerate() {
        let s = &vecs[i as usize * 3..i as usize * 3 + 3];
        v += DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2])) * w[k];
    }
    v
}

/// Size (cube root of the volume) of tetrahedron `cell` and the Frobenius norm of the gradient of the vector array
/// `vecs` in it.
pub(crate) fn cell_scales(vol: &VolumeMesh, vecs: &[f32], cell: usize) -> (f64, f64) {
    let Some(v) = corners(vol, cell) else { return (0.0, 0.0) };
    let m = DMat3::from_cols(v[0] - v[3], v[1] - v[3], v[2] - v[3]);
    let det = m.determinant();
    let size = (det.abs() / 6.0).cbrt();
    let f = |k: usize| {
        let s = &vecs[vol.tets[cell][k] as usize * 3..][..3];
        DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2]))
    };
    let g = DMat3::from_cols(f(0) - f(3), f(1) - f(3), f(2) - f(3)) * m.inverse();
    let l = (g.x_axis.length_squared() + g.y_axis.length_squared() + g.z_axis.length_squared()).sqrt();
    (size, if l.is_finite() { l } else { 0.0 })
}

/// Seed streamlines on the triangles of one or more named boundary surface meshes (e.g. a VTM/OpenFOAM `"inlet"`
/// patch). Each triangle centroid is nudged slightly into the volume along its normal (handling either winding) and
/// validated against `vol` via [`TetGrid`]; if more than `max_count` seeds are found, an even stride keeps at most
/// `max_count`.
pub fn patch_seeds(meshes: &[&MeshData], vol: &VolumeMesh, max_count: usize) -> Result<Vec<[f64; 3]>, String> {
    if max_count == 0 || max_count > MAX_SEEDS {
        return Err(format!("patch seeds need max_count between 1 and {MAX_SEEDS}"));
    }
    let grid = TetGrid::new(vol);
    let vol_origin = DVec3::from(vol.origin);
    let mut found = Vec::new();
    for mesh in meshes {
        let m_origin = DVec3::from(mesh.origin);
        for tri in mesh.indices.as_chunks::<3>().0 {
            let (Some(a), Some(b), Some(c)) = (
                mesh.positions.get(tri[0] as usize),
                mesh.positions.get(tri[1] as usize),
                mesh.positions.get(tri[2] as usize),
            ) else {
                continue;
            };
            let pa = DVec3::from(a.map(f64::from));
            let pb = DVec3::from(b.map(f64::from));
            let pc = DVec3::from(c.map(f64::from));
            let cross = (pb - pa).cross(pc - pa);
            let Some(n) = unit(cross) else { continue };
            let nudge = 1e-4 * (cross.length() * 0.5).sqrt().max(1e-6);
            let centroid_loc = (pa + pb + pc) / 3.0 + m_origin - vol_origin;
            // Try inward/outward nudges first so the seed sits cleanly inside the boundary tet regardless of winding.
            let candidate = [centroid_loc - n * nudge, centroid_loc + n * nudge, centroid_loc]
                .into_iter()
                .find(|&p| grid.locate(vol, p).is_some());
            if let Some(p_loc) = candidate {
                found.push((p_loc + vol_origin).to_array());
            }
        }
    }
    if found.len() > max_count {
        let stride = found.len().div_ceil(max_count);
        found = found.into_iter().step_by(stride).collect();
    }
    Ok(found)
}

impl Tracer<'_> {
    fn locate(&self, p: DVec3, hint: Option<usize>) -> Option<(usize, [f64; 4])> {
        self.loc.locate(self.vol, p, hint)
    }

    fn field(&self, cell: usize, w: &[f64; 4]) -> DVec3 {
        interp_vec(self.vecs, &self.vol.tets[cell], w)
    }

    fn cell_scales(&self, cell: usize) -> (f64, f64) {
        cell_scales(self.vol, self.vecs, cell)
    }

    /// Velocity (times `sign`) at `p`; `None` outside the volume.
    fn velocity(&self, p: DVec3, hint: usize, sign: f64) -> Option<DVec3> {
        let (c, w) = self.locate(p, Some(hint))?;
        Some(self.field(c, &w) * sign)
    }

    /// Try one wall-sliding step of length up to `dt` along `v_tan` with inward nudge `inward`.
    fn try_wall_step(
        &self,
        cur: &Sample,
        v_tan: DVec3,
        inward: DVec3,
        dt_init: f64,
        size: f64,
    ) -> Option<(DVec3, usize, [f64; 4], f64)> {
        let mut dt_w = dt_init;
        for _ in 0..8 {
            let nudge = inward * (1e-4 * size);
            let step = [cur.x + v_tan * dt_w + nudge, cur.x + v_tan * dt_w]
                .into_iter()
                .find_map(|cand| self.locate(cand, Some(cur.cell)).map(|(c, w)| (cand, c, w)));
            if let Some((x, c, w)) = step
                && (x - cur.x).length() > 1e-9 * size
            {
                return Some((x, c, w, dt_w));
            }
            dt_w *= 0.5;
        }
        None
    }

    /// One RK4 step of length `dt` from `s` whose velocity is `v0`; `None` when any stage leaves the volume.
    fn rk4(&self, s: &Sample, v0: DVec3, dt: f64, sign: f64) -> Option<(DVec3, usize, [f64; 4])> {
        let k2 = self.velocity(s.x + v0 * (dt / 2.0), s.cell, sign)?;
        let k3 = self.velocity(s.x + k2 * (dt / 2.0), s.cell, sign)?;
        let k4 = self.velocity(s.x + k3 * dt, s.cell, sign)?;
        let x = s.x + (v0 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
        let (c, w) = self.locate(x, Some(s.cell))?;
        Some((x, c, w))
    }

    /// Trace from `start` in one direction (`sign` is 1 or -1). Returns the samples after the seed and the reason.
    /// `closed` is the closed-loop tolerance and minimum arc length, when detecting loops.
    fn trace(
        &self,
        start: Sample,
        sign: f64,
        o: &StreamOptions,
        max_length: f64,
        min_speed: f64,
        closed: Option<(f64, f64)>,
    ) -> (Vec<Sample>, StopReason) {
        let mut out = Vec::new();
        let mut cur = start;
        let mut length = 0.0;
        loop {
            if out.len() >= o.max_steps {
                return (out, StopReason::MaxSteps);
            }
            let remaining = max_length - length;
            if remaining <= 1e-12 * max_length {
                return (out, StopReason::MaxLength);
            }
            let v0 = self.field(cur.cell, &cur.w) * sign;
            let speed = v0.length();
            if !speed.is_finite() || speed < min_speed || speed == 0.0 {
                return (out, StopReason::ZeroSpeed);
            }
            let (size, lipschitz) = self.cell_scales(cur.cell);
            let h = (o.step_fraction * size).min(remaining);
            if h <= 0.0 || !h.is_finite() {
                return (out, StopReason::ZeroSpeed);
            }
            // A fixed arc length means a huge time step near a stagnation point, where RK4 is unstable; keep
            // the time step below half the field's local time scale (1 / gradient norm).
            let mut dt = h / speed;
            if lipschitz > 0.0 {
                dt = dt.min(0.5 / lipschitz);
            }
            if let Some((x, c, w)) = self.rk4(&cur, v0, dt, sign) {
                length += (x - cur.x).length();
                if let Some((tol, min_len)) = closed
                    && length >= min_len
                {
                    // Closest point of the step's segment to the seed.
                    let d = x - cur.x;
                    let f = if d.length_squared() > 0.0 {
                        ((start.x - cur.x).dot(d) / d.length_squared()).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if (cur.x + d * f - start.x).length() <= tol {
                        out.push(Sample { t: cur.t + sign * dt * f, ..start });
                        return (out, StopReason::Closed);
                    }
                }
                cur = Sample { x, cell: c, w, t: cur.t + sign * dt };
                out.push(cur);
                continue;
            }
            // The step leaves the volume: bisect on its length to end at the boundary.
            let (mut lo, mut hi) = (0.0, dt);
            let mut best = None;
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                match self.rk4(&cur, v0, mid, sign) {
                    Some(r) => {
                        lo = mid;
                        best = Some(r);
                    }
                    None => hi = mid,
                }
            }
            if let Some((x, c, w)) = best {
                let d = (x - cur.x).length();
                if d > 1e-12 * size {
                    length += d;
                    cur = Sample { x, cell: c, w, t: cur.t + sign * lo };
                    out.push(cur);
                }
            }
            if !o.follow_walls {
                return (out, StopReason::LeftVolume);
            }
            if out.len() >= o.max_steps {
                return (out, StopReason::MaxSteps);
            }
            let remaining = max_length - length;
            if remaining <= 1e-12 * max_length {
                return (out, StopReason::MaxLength);
            }
            let v_wall = self.field(cur.cell, &cur.w) * sign;
            let (w_size, w_lip) = self.cell_scales(cur.cell);
            let remaining = max_length - length;
            let hw = (o.step_fraction * w_size).min(remaining);
            if hw <= 0.0 || !hw.is_finite() {
                return (out, StopReason::LeftVolume);
            }
            let probe_dt = hw / v_wall.length().max(min_speed);
            let Some(n1) = self.loc.blocking_boundary_normal(self.vol, cur.cell, cur.x + v_wall * probe_dt) else {
                return (out, StopReason::LeftVolume);
            };
            let v_tan1 = v_wall - n1 * v_wall.dot(n1);
            let mut wall_step = None;
            if v_tan1.length().is_finite() && v_tan1.length() >= min_speed {
                let mut dt_w = hw / v_tan1.length();
                if w_lip > 0.0 {
                    dt_w = dt_w.min(0.5 / w_lip);
                }
                wall_step = self.try_wall_step(&cur, v_tan1, -n1, dt_w, w_size);
                // If sliding on wall 1 hits an adjacent boundary face (concave two-wall crease across neighbouring
                // tetrahedra), project onto their intersection edge and slide along the crease.
                if wall_step.is_none()
                    && let Some(n2) = self.loc.blocking_boundary_normal(self.vol, cur.cell, cur.x + v_tan1 * dt_w)
                    && let Some(edge) = unit(n1.cross(n2))
                {
                    let v_crease = edge * v_wall.dot(edge);
                    let c_speed = v_crease.length();
                    if c_speed.is_finite() && c_speed >= min_speed {
                        let mut dt_c = hw / c_speed;
                        if w_lip > 0.0 {
                            dt_c = dt_c.min(0.5 / w_lip);
                        }
                        let inward2 = unit(-(n1 + n2)).unwrap_or(-n1);
                        wall_step = self.try_wall_step(&cur, v_crease, inward2, dt_c, w_size);
                    }
                }
            }
            let Some((x, c, w, dt_w)) = wall_step else {
                return (out, StopReason::LeftVolume);
            };
            length += (x - cur.x).length();
            if let Some((tol, min_len)) = closed
                && length >= min_len
            {
                let seg = x - cur.x;
                let f = if seg.length_squared() > 0.0 {
                    ((start.x - cur.x).dot(seg) / seg.length_squared()).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if (cur.x + seg * f - start.x).length() <= tol {
                    out.push(Sample { t: cur.t + sign * dt_w * f, ..start });
                    return (out, StopReason::Closed);
                }
            }
            cur = Sample { x, cell: c, w, t: cur.t + sign * dt_w };
            out.push(cur);
        }
    }
}

/// Per-seed outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamInfo {
    /// Index into the generated seed list.
    pub seed: usize,
    /// Why the forward / backward part ended (`None`: not integrated that way, or the backward part of a loop the
    /// forward part already closed).
    pub forward: Option<StopReason>,
    pub backward: Option<StopReason>,
    /// Total arc length of the curve.
    pub length: f64,
    pub points: usize,
}

#[derive(Debug, Clone)]
pub struct Streamlines {
    pub mesh: MeshData,
    /// Seeds generated.
    pub seeds: usize,
    /// Seeds outside every cell (no curve).
    pub seeds_outside: usize,
    /// One entry per curve in the mesh, in order.
    pub lines: Vec<StreamInfo>,
    /// The field was cell data and was averaged to the points before integrating ([`field_lines`] only).
    pub averaged_from_cells: bool,
}

/// Integrate streamlines of the 3-component point array `field` from `seeds`.
pub fn streamlines(vol: &VolumeMesh, field: &str, seeds: &Seeds, o: &StreamOptions) -> Result<Streamlines, String> {
    let vecs = vector_field(vol, field)?;
    integrate(vol, field, vecs, None, seeds, o, format!("{} streamlines", vol.name))
}

/// Field lines of the 3-component array `field` (point data, or cell data averaged to the points first) from
/// `seeds`. The integrator is the streamlines one; [`StreamOptions::field_lines`] gives the field-line defaults
/// (both directions, closed loops). A cell-data field is carried on the lines as the averaged point array and
/// [`Streamlines::averaged_from_cells`] is set.
pub fn field_lines(vol: &VolumeMesh, field: &str, seeds: &Seeds, o: &StreamOptions) -> Result<Streamlines, String> {
    let name = format!("{} field lines", vol.name);
    if vol.scalars.iter().any(|a| a.name == field && a.location == ScalarLocation::Point) {
        return integrate(vol, field, vector_field(vol, field)?, None, seeds, o, name);
    }
    let a = vol
        .scalars
        .iter()
        .find(|a| a.name == field && a.location == ScalarLocation::Cell)
        .ok_or_else(|| format!("volume has no point or cell array named '{field}'"))?;
    if a.components != 3 {
        return Err(format!("'{field}' has {} components; field lines need a 3-component vector", a.components));
    }
    if a.values.len() != vol.tets.len() * 3 {
        return Err(format!("cell array '{field}' does not have one tuple per tetrahedron"));
    }
    let averaged = ScalarArray {
        name: field.to_string(),
        location: ScalarLocation::Point,
        components: 3,
        values: crate::calc::volume_cells_to_points(vol, 3, &a.values),
        units: a.units.clone(),
    };
    let mut r = integrate(vol, field, &averaged.values, Some(&averaged), seeds, o, name)?;
    r.averaged_from_cells = true;
    Ok(r)
}

/// The shared integration: `vecs` holds the field's point values; `extra` is a point array to carry on the lines
/// besides the volume's own (the averaged field of [`field_lines`]).
fn integrate(
    vol: &VolumeMesh,
    field: &str,
    vecs: &[f32],
    extra: Option<&ScalarArray>,
    seeds: &Seeds,
    o: &StreamOptions,
    name: String,
) -> Result<Streamlines, String> {
    if !(o.step_fraction.is_finite() && o.step_fraction > 0.0) {
        return Err("step_fraction must be a positive number".into());
    }
    if o.max_steps == 0 {
        return Err("max_steps must be at least 1".into());
    }
    if o.max_length.is_some_and(|l| !(l.is_finite() && l > 0.0)) {
        return Err("max_length must be a positive number".into());
    }
    if o.closed_tolerance.is_some_and(|l| !(l.is_finite() && l > 0.0)) {
        return Err("closed_tolerance must be a positive number".into());
    }
    if o.min_loop_length.is_some_and(|l| !(l.is_finite() && l >= 0.0)) {
        return Err("min_loop_length must be a non-negative number".into());
    }
    if let Some(r) = o.tube_radius {
        if !(r.is_finite() && r > 0.0) {
            return Err("tube radius must be a positive number".into());
        }
        if o.tube_sides < 3 {
            return Err("tubes need at least 3 sides".into());
        }
    }
    let pts = seeds.generate_with(vol, vecs)?;
    let b = vol.bounds();
    let diag = if b.is_empty() { 0.0 } else { b.diagonal() };
    let max_length = o.max_length.unwrap_or(10.0 * diag);
    let max_mag = vecs
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max);
    let min_speed = o.min_speed.unwrap_or(1e-6 * max_mag);
    let tracer = Tracer { vol, vecs, loc: Locator::new(vol) };
    let origin = DVec3::from(vol.origin);

    let mut curves: Vec<Vec<Sample>> = Vec::new();
    let mut infos = Vec::new();
    let mut outside = 0;
    let mut hint = None;
    for (si, p) in pts.iter().enumerate() {
        let x = DVec3::from(*p) - origin;
        let Some((cell, w)) = tracer.locate(x, hint) else {
            outside += 1;
            continue;
        };
        hint = Some(cell);
        let seed = Sample { x, cell, w, t: 0.0 };
        let closed = o.closed_loops.then(|| {
            let tol = o.closed_tolerance.unwrap_or_else(|| 0.5 * tracer.cell_scales(cell).0);
            (tol, o.min_loop_length.unwrap_or(4.0 * tol))
        });
        let (mut fwd, mut bwd) = (None, None);
        let mut forward = Vec::new();
        if o.direction != StreamDirection::Backward {
            let (s, why) = tracer.trace(seed, 1.0, o, max_length, min_speed, closed);
            forward = s;
            fwd = Some(why);
        }
        let mut samples = Vec::new();
        if o.direction != StreamDirection::Forward && fwd != Some(StopReason::Closed) {
            let (s, why) = tracer.trace(seed, -1.0, o, max_length, min_speed, closed);
            samples.extend(s.into_iter().rev());
            bwd = Some(why);
        }
        samples.push(seed);
        samples.extend(forward);
        if samples.len() < 2 {
            continue;
        }
        let length = samples.windows(2).map(|w| (w[1].x - w[0].x).length()).sum();
        infos.push(StreamInfo { seed: si, forward: fwd, backward: bwd, length, points: samples.len() });
        curves.push(samples);
    }
    let mesh = build_mesh(vol, field, extra, &curves, o, name);
    Ok(Streamlines { mesh, seeds: pts.len(), seeds_outside: outside, lines: infos, averaged_from_cells: false })
}

fn build_mesh(
    vol: &VolumeMesh,
    field: &str,
    extra: Option<&ScalarArray>,
    curves: &[Vec<Sample>],
    o: &StreamOptions,
    name: String,
) -> MeshData {
    let arrays: Vec<&ScalarArray> = point_arrays(vol).into_iter().chain(extra).collect();
    let values: Vec<&[f32]> = arrays.iter().map(|a| a.values.as_slice()).collect();
    let layout = ArrayLayout::new(arrays.iter().copied(), field);
    let mut b = CurveBuilder::new(&layout, 3);
    let mut row = vec![0.0; layout.width];
    for (ci, curve) in curves.iter().enumerate() {
        // Signed arc length: negative before the seed (time 0), positive after.
        let seed_at = curve.iter().position(|s| s.t >= 0.0).unwrap_or(0);
        let mut along = vec![0.0f64; curve.len()];
        for k in (0..seed_at).rev() {
            along[k] = along[k + 1] - (curve[k + 1].x - curve[k].x).length();
        }
        for k in seed_at + 1..curve.len() {
            along[k] = along[k - 1] + (curve[k].x - curve[k - 1].x).length();
        }
        for (s, a) in curve.iter().zip(&along) {
            row.fill(0.0);
            layout.add_interpolated(&values, &vol.tets[s.cell], &s.w, 1.0, &mut row);
            b.push(s.x, &row, &[s.t as f32, *a as f32, ci as f32]);
        }
        b.end_curve();
    }
    let tube = o.tube_radius.map(|r| (r, o.tube_sides));
    b.finish(&layout, &["integration time", "arc length", "streamline"], name, vol.origin, tube)
}

/// The point arrays of `vol` with one tuple per vertex: the arrays traced curves carry.
pub(crate) fn point_arrays(vol: &VolumeMesh) -> Vec<&ScalarArray> {
    vol.scalars
        .iter()
        .filter(|a| {
            a.location == ScalarLocation::Point && a.values.len() == vol.positions.len() * a.components.max(1) as usize
        })
        .collect()
}

/// The arrays a set of curves carries, laid out as one row of `width` values per vertex: the arrays in order, all
/// components of each. It owns its names, so it outlives the volume it was read from.
pub(crate) struct ArrayLayout {
    pub(crate) names: Vec<String>,
    pub(crate) components: Vec<u32>,
    units: Vec<Option<String>>,
    offsets: Vec<usize>,
    pub(crate) width: usize,
    /// Name, units and row offset of the traced vector field, for `<field> magnitude`.
    field: (String, Option<String>, Option<usize>),
}

impl ArrayLayout {
    pub(crate) fn new<'a>(arrays: impl IntoIterator<Item = &'a ScalarArray>, field: &str) -> Self {
        let mut l = ArrayLayout {
            names: Vec::new(),
            components: Vec::new(),
            units: Vec::new(),
            offsets: Vec::new(),
            width: 0,
            field: (field.to_string(), None, None),
        };
        for a in arrays {
            if a.name == field && a.components == 3 {
                l.field = (field.to_string(), a.units.clone(), Some(l.width));
            }
            l.names.push(a.name.clone());
            l.components.push(a.components.max(1));
            l.units.push(a.units.clone());
            l.offsets.push(l.width);
            l.width += a.components.max(1) as usize;
        }
        l
    }

    /// Add `scale` times the arrays `values` (index-aligned with the layout), interpolated with corner weights `w`
    /// in tetrahedron `tet`, to `row`.
    pub(crate) fn add_interpolated(
        &self,
        values: &[&[f32]],
        tet: &[u32; 4],
        w: &[f64; 4],
        scale: f64,
        row: &mut [f64],
    ) {
        for ((v, &k), &off) in values.iter().zip(&self.components).zip(&self.offsets) {
            let k = k as usize;
            for c in 0..k {
                let x: f64 = tet.iter().zip(w).map(|(&i, w)| w * f64::from(v[i as usize * k + c])).sum();
                row[off + c] += scale * x;
            }
        }
    }
}

/// Accumulates polylines whose vertices carry a row of interpolated arrays and some extra scalar channels, and
/// turns them into one line (or tube) mesh.
pub(crate) struct CurveBuilder {
    positions: Vec<[f32; 3]>,
    rows: Vec<f32>,
    width: usize,
    extra: Vec<Vec<f32>>,
    ranges: Vec<std::ops::Range<usize>>,
    start: usize,
}

impl CurveBuilder {
    pub(crate) fn new(layout: &ArrayLayout, extra: usize) -> Self {
        CurveBuilder {
            positions: Vec::new(),
            rows: Vec::new(),
            width: layout.width,
            extra: vec![Vec::new(); extra],
            ranges: Vec::new(),
            start: 0,
        }
    }

    /// Append a vertex (local coordinates) to the current curve.
    pub(crate) fn push(&mut self, x: DVec3, row: &[f64], extra: &[f32]) {
        self.positions.push(x.to_array().map(|v| v as f32));
        self.rows.extend(row[..self.width].iter().map(|v| *v as f32));
        for (out, v) in self.extra.iter_mut().zip(extra) {
            out.push(*v);
        }
    }

    /// Close the current curve. A curve of fewer than two vertices is dropped.
    pub(crate) fn end_curve(&mut self) {
        let n = self.positions.len();
        if n - self.start >= 2 {
            self.ranges.push(self.start..n);
        } else {
            self.positions.truncate(self.start);
            self.rows.truncate(self.start * self.width);
            for e in &mut self.extra {
                e.truncate(self.start);
            }
        }
        self.start = self.positions.len();
    }

    /// Curves closed so far.
    pub(crate) fn curves(&self) -> usize {
        self.ranges.len()
    }

    /// The mesh: the arrays of `layout`, then `<field> magnitude`, then the extra channels named `extra`.
    pub(crate) fn finish(
        mut self,
        layout: &ArrayLayout,
        extra: &[&str],
        name: String,
        origin: [f64; 3],
        tube: Option<(f64, usize)>,
    ) -> MeshData {
        self.end_curve();
        let n = self.positions.len();
        let w = self.width;
        let mut scalars: Vec<ScalarArray> = Vec::new();
        for (i, aname) in layout.names.iter().enumerate() {
            let (off, k) = (layout.offsets[i], layout.components[i] as usize);
            let values = (0..n).flat_map(|v| self.rows[v * w + off..][..k].iter().copied()).collect();
            scalars.push(ScalarArray {
                name: aname.clone(),
                location: ScalarLocation::Point,
                components: layout.components[i],
                values,
                units: layout.units[i].clone(),
            });
        }
        let (field, units, off) = &layout.field;
        let magnitude = |v: usize| {
            off.map_or(0.0, |o| self.rows[v * w + o..][..3].iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt())
        };
        scalars.push(ScalarArray {
            name: format!("{field} magnitude"),
            location: ScalarLocation::Point,
            components: 1,
            values: (0..n).map(|v| magnitude(v) as f32).collect(),
            units: units.clone(),
        });
        for (ename, values) in extra.iter().zip(self.extra) {
            scalars.push(ScalarArray {
                name: ename.to_string(),
                location: ScalarLocation::Point,
                components: 1,
                values,
                units: None,
            });
        }
        let mut m = MeshData { name, origin, positions: self.positions, scalars, ..Default::default() };
        for r in &self.ranges {
            for i in r.start..r.end - 1 {
                m.lines.extend_from_slice(&[i as u32, i as u32 + 1]);
            }
        }
        match tube {
            Some((r, sides)) => tubes(m, &self.ranges, r, sides),
            None => m,
        }
    }
}

/// Replace the polylines by tubes: rings of `sides` vertices swept along each curve with a parallel-transported
/// frame, joined by triangles facing outward. Ends are open. Ring vertices repeat the centre point's data.
fn tubes(line: MeshData, ranges: &[std::ops::Range<usize>], radius: f64, sides: usize) -> MeshData {
    let p = |i: usize| DVec3::from(line.positions[i].map(f64::from));
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    let mut source = Vec::new(); // the line vertex each ring vertex copies
    let sides32 = sides as u32;
    for r in ranges {
        let n = r.len();
        let mut frame: Option<DVec3> = None;
        let base = positions.len() as u32;
        for k in 0..n {
            let i = r.start + k;
            let t = unit(p(r.start + (k + 1).min(n - 1)) - p(r.start + k.saturating_sub(1))).unwrap_or(DVec3::X);
            let nrm = match frame {
                None => basis(t).0,
                Some(f) => unit(f - t * f.dot(t)).unwrap_or_else(|| basis(t).0),
            };
            frame = Some(nrm);
            let bin = t.cross(nrm);
            for s in 0..sides {
                let th = std::f64::consts::TAU * s as f64 / sides as f64;
                let dir = nrm * th.cos() + bin * th.sin();
                positions.push((p(i) + dir * radius).to_array().map(|v| v as f32));
                normals.push(dir.to_array().map(|v| v as f32));
                source.push(i);
            }
        }
        for k in 0..(n as u32).saturating_sub(1) {
            for s in 0..sides32 {
                let (a0, a1) = (base + k * sides32 + s, base + k * sides32 + (s + 1) % sides32);
                let (b0, b1) = (a0 + sides32, a1 + sides32);
                indices.extend_from_slice(&[a0, a1, b0, a1, b1, b0]);
            }
        }
    }
    let scalars = line
        .scalars
        .iter()
        .map(|a| {
            let k = a.components.max(1) as usize;
            ScalarArray {
                values: source.iter().flat_map(|&i| a.values[i * k..(i + 1) * k].iter().copied()).collect(),
                ..a.clone()
            }
        })
        .collect();
    MeshData {
        name: line.name,
        origin: line.origin,
        positions,
        normals: Some(normals),
        indices,
        scalars,
        ..Default::default()
    }
}

#[cfg(test)]
#[path = "streamlines_tests.rs"]
pub(crate) mod tests;
