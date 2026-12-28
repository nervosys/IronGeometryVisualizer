//! Splits Gaussian splats by place into chunks, and makes coarser levels of each chunk by merging neighbours.
//!
//! A merged splat has the mean, spread and colour of the two it replaces, weighted by how much each covers, and is as
//! opaque as it takes to cover the same in total.

use glam::{Mat3, Quat, Vec3};
use igv_scene::SplatData;
use rayon::prelude::*;

/// Most splats in a chunk.
const CHUNK: usize = 512 << 10;
/// A chunk wider than this is split, unless it holds fewer than `FEW` splats. The unit is that of the scene, metres for
/// most captures.
const WIDE: f32 = 16.0;
const FEW: usize = 8 << 10;
/// Splats that follow a splat along a Morton curve and may be merged with it.
const REACH: usize = 12;
/// Thickness that every splat is given when merges are compared, as a share of the merged splat's size: thin ones need not
/// be exactly parallel to be alike.
const SOFT: f32 = 0.3;
/// What a difference in colour counts against a gain in volume.
const TINT: f32 = 30.0;

/// A box, and what it is divided into.
pub(crate) enum Node {
    Split([Vec3; 2], Box<[Node; 2]>),
    /// Place among the chunks.
    Leaf([Vec3; 2], usize),
}

/// Coefficients of view-dependent colour for one splat.
fn per(s: &SplatData) -> usize {
    3 * ((s.sh_degree + 1) * (s.sh_degree + 1) - 1) as usize
}

/// Divide the splats `order` names. Returns the tree and the splats of each chunk, neighbours in space next to
/// each other.
pub(crate) fn split(sd: &SplatData, mut order: Vec<u32>) -> (Node, Vec<Vec<u32>>) {
    let mut chunks = Vec::new();
    let tree = divide(sd, &mut order, 0);
    let tree = number(tree, &mut chunks);
    (tree, chunks)
}

enum Part {
    Split([Vec3; 2], Box<[Part; 2]>),
    Leaf([Vec3; 2], Vec<u32>),
}

fn number(p: Part, chunks: &mut Vec<Vec<u32>>) -> Node {
    match p {
        Part::Leaf(b, list) => {
            chunks.push(list);
            Node::Leaf(b, chunks.len() - 1)
        }
        Part::Split(b, two) => Node::Split(b, Box::new(two.map(|p| number(p, chunks)))),
    }
}

fn union(a: [Vec3; 2], b: [Vec3; 2]) -> [Vec3; 2] {
    [a[0].min(b[0]), a[1].max(b[1])]
}

fn divide(sd: &SplatData, order: &mut [u32], depth: u32) -> Part {
    const NONE: [Vec3; 2] = [Vec3::INFINITY, Vec3::NEG_INFINITY];
    let at = |i: u32| Vec3::from(sd.positions[i as usize]);
    let [lo, hi] = order.par_iter().map(|&i| [at(i); 2]).reduce(|| NONE, union);
    let size = hi - lo;
    let n = order.len();
    if n < 2 || depth > 60 || (n <= CHUNK && (size.max_element() <= WIDE || n <= FEW)) {
        // Morton order within the chunk.
        let scale = 65535.0 / size.max(Vec3::splat(1e-20));
        let mut keyed: Vec<(u64, u32)> = order
            .par_iter()
            .map(|&i| (crate::sog_write::morton(((at(i) - lo) * scale).to_array().map(|v| v as u16)), i))
            .collect();
        keyed.par_sort_unstable();
        // The splats reach past their centres.
        let reach = |i: u32| {
            let r = sd.scales[i as usize];
            let r = (3.0 * r[0].max(r[1]).max(r[2])).clamp(0.0, 1e12);
            [at(i) - r, at(i) + r]
        };
        let bound = order.par_iter().map(|&i| reach(i)).reduce(|| NONE, union);
        return Part::Leaf(bound, keyed.into_iter().map(|k| k.1).collect());
    }
    // Across the longest side: in the middle, or nearer the bulk of the splats when nearly all lie on one side.
    let axis = (0..3).fold(0, |a, k| if size[k] > size[a] { k } else { a });
    let middle = lo[axis] + size[axis] / 2.0;
    let below = order.par_iter().filter(|&&i| at(i)[axis] < middle).count();
    let cut = below.clamp((n / 8).max(1), n - (n / 8).max(1));
    order.select_nth_unstable_by(cut, |&a, &b| at(a)[axis].total_cmp(&at(b)[axis]));
    let (a, b) = order.split_at_mut(cut);
    let (a, b) = rayon::join(|| divide(sd, a, depth + 1), || divide(sd, b, depth + 1));
    let bound = |p: &Part| match p {
        Part::Leaf(b, _) | Part::Split(b, _) => *b,
    };
    Part::Split(union(bound(&a), bound(&b)), Box::new([a, b]))
}

/// The splats `list` names.
pub(crate) fn pick(sd: &SplatData, list: &[u32]) -> SplatData {
    let mut out = SplatData { sh_degree: sd.sh_degree, ..Default::default() };
    let per = per(sd);
    let at = || list.iter().map(|&i| i as usize);
    out.positions.extend(at().map(|i| sd.positions[i]));
    out.scales.extend(at().map(|i| sd.scales[i]));
    out.rotations.extend(at().map(|i| sd.rotations[i]));
    out.opacities.extend(at().map(|i| sd.opacities[i]));
    out.colors.extend(at().map(|i| sd.colors[i]));
    out.sh_rest.reserve_exact(list.len() * per);
    at().for_each(|i| out.sh_rest.extend_from_slice(&sd.sh_rest[i * per..(i + 1) * per]));
    out
}

pub(crate) fn append(to: &mut SplatData, from: &SplatData) {
    to.sh_degree = from.sh_degree;
    to.positions.extend_from_slice(&from.positions);
    to.scales.extend_from_slice(&from.scales);
    to.rotations.extend_from_slice(&from.rotations);
    to.opacities.extend_from_slice(&from.opacities);
    to.colors.extend_from_slice(&from.colors);
    to.sh_rest.extend_from_slice(&from.sh_rest);
}

/// What a splat of these scales covers when it is opaque, up to a constant.
fn area(s: [f32; 3]) -> f32 {
    let [a, b, c] = s;
    (a * b).max(b * c).max(a * c).max(1e-30)
}

/// About half as many splats: merges pairs of neighbours, those first whose merging shows least.
pub(crate) fn halve(sd: SplatData) -> SplatData {
    let goal = sd.len().div_ceil(2);
    let mut now = sd;
    // One pass cannot pair everything, as neighbours of a splat may be taken.
    for _ in 0..4 {
        let excess = now.len().saturating_sub(goal);
        if excess == 0 {
            break;
        }
        now = merge_pairs(&now, excess);
    }
    now
}

fn merge_pairs(sd: &SplatData, most: usize) -> SplatData {
    let n = sd.len();
    let mass: Vec<f32> = (0..n).map(|i| sd.opacities[i].clamp(1e-4, 1.0) * area(sd.scales[i])).collect();
    let spreads: Vec<Mat3> = (0..n).map(|i| spread(sd, i)).collect();
    let mut pairs: Vec<(f32, u32, u32)> = Vec::with_capacity(2 * n * REACH);
    for curve in [(0..n as u32).collect(), second_curve(sd)] {
        for (at, &a) in curve.iter().enumerate() {
            for &b in &curve[at + 1..(at + 1 + REACH).min(n)] {
                let (i, j) = (a.min(b) as usize, a.max(b) as usize);
                let t = mass[j] / (mass[i] + mass[j]);
                let both = joined(sd, &spreads, i, j, t);
                // How much volume the merged splat gains (Runnalls' measure), whatever its size: counting large splats
                // for more keeps them, and blurs all the detail between them.
                let unit = 1.0 / (both.x_axis.x + both.y_axis.y + both.z_axis.z).max(1e-36);
                let soft = Mat3::from_diagonal(Vec3::splat(SOFT * SOFT));
                let volume = |m: &Mat3| (*m * unit + soft).determinant().max(1e-30).ln();
                let growth = 0.5 * (volume(&both) - (1.0 - t) * volume(&spreads[i]) - t * volume(&spreads[j]));
                let color = Vec3::from(sd.colors[i]).distance_squared(Vec3::from(sd.colors[j]));
                pairs.push((growth.max(0.0) + t * (1.0 - t) * TINT * color, i as u32, j as u32));
            }
        }
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut with = vec![u32::MAX; n];
    let mut left = most;
    for (_, i, j) in pairs {
        if left == 0 {
            break;
        }
        if with[i as usize] == u32::MAX && with[j as usize] == u32::MAX {
            (with[i as usize], with[j as usize]) = (j, i);
            left -= 1;
        }
    }
    let per = per(sd);
    let mut out = SplatData { sh_degree: sd.sh_degree, ..Default::default() };
    for i in 0..n {
        let j = with[i] as usize;
        if with[i] == u32::MAX {
            out.positions.push(sd.positions[i]);
            out.scales.push(sd.scales[i]);
            out.rotations.push(sd.rotations[i]);
            out.opacities.push(sd.opacities[i]);
            out.colors.push(sd.colors[i]);
            out.sh_rest.extend_from_slice(&sd.sh_rest[i * per..(i + 1) * per]);
        } else if i < j {
            let t = mass[j] / (mass[i] + mass[j]);
            let (p, q) = (Vec3::from(sd.positions[i]), Vec3::from(sd.positions[j]));
            let (scale, turn) = axes(joined(sd, &spreads, i, j, t));
            let (opacity, scale) = crate::splats::flat_topped((mass[i] + mass[j]) / area(scale), scale);
            out.positions.push(p.lerp(q, t).to_array());
            out.scales.push(scale);
            out.rotations.push(turn);
            out.opacities.push(opacity);
            out.colors.push(Vec3::from(sd.colors[i]).lerp(Vec3::from(sd.colors[j]), t).to_array());
            let (a, b) = (&sd.sh_rest[i * per..(i + 1) * per], &sd.sh_rest[j * per..(j + 1) * per]);
            out.sh_rest.extend(a.iter().zip(b).map(|(a, b)| a + (b - a) * t));
        }
    }
    out
}

/// The splats along another Morton curve than the one they lie in. Neighbours that one has far apart are mostly close on
/// the other.
fn second_curve(sd: &SplatData) -> Vec<u32> {
    let at = || sd.positions.iter().map(|p| Vec3::from(*p));
    let lo = at().fold(Vec3::INFINITY, Vec3::min);
    let size = (at().fold(Vec3::NEG_INFINITY, Vec3::max) - lo).max_element().max(1e-20);
    let place = |p: Vec3| (((p - lo) / size * 0.6 + 0.37) * 65535.0).to_array().map(|v| v as u16);
    let mut keyed: Vec<(u64, u32)> = at().map(|p| crate::sog_write::morton(place(p))).zip(0..).collect();
    keyed.sort_unstable();
    keyed.into_iter().map(|k| k.1).collect()
}

/// Covariance of splats `i` and `j` as one, with `t` the share of `j`.
fn joined(sd: &SplatData, spreads: &[Mat3], i: usize, j: usize, t: f32) -> Mat3 {
    let d = Vec3::from(sd.positions[j]) - Vec3::from(sd.positions[i]);
    let between = Mat3::from_cols(d * d.x, d * d.y, d * d.z) * (t * (1.0 - t));
    spreads[i] * (1.0 - t) + spreads[j] * t + between
}

/// Covariance of splat `i`.
fn spread(sd: &SplatData, i: usize) -> Mat3 {
    let [w, x, y, z] = sd.rotations[i];
    let r = Mat3::from_quat(Quat::from_xyzw(x, y, z, w));
    let s = Vec3::from(sd.scales[i]);
    r * Mat3::from_diagonal(s * s) * r.transpose()
}

/// Scales and rotation (w, x, y, z) of a covariance: Jacobi's eigenvalue iteration.
fn axes(m: Mat3) -> ([f32; 3], [f32; 4]) {
    // In a size near one, so that tiny splats keep their precision.
    let unit = (m.x_axis.x + m.y_axis.y + m.z_axis.z).max(1e-36);
    let mut m = (m * (1.0 / unit)).as_dmat3().to_cols_array_2d();
    let mut v = glam::DMat3::IDENTITY.to_cols_array_2d();
    for _ in 0..8 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q].abs() < 1e-14 {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut m {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            let (a, b) = (m[p], m[q]);
            m[p] = std::array::from_fn(|k| c * a[k] - s * b[k]);
            m[q] = std::array::from_fn(|k| s * a[k] + c * b[k]);
            let (a, b) = (v[p], v[q]);
            v[p] = std::array::from_fn(|k| c * a[k] - s * b[k]);
            v[q] = std::array::from_fn(|k| s * a[k] + c * b[k]);
        }
    }
    let scale = std::array::from_fn(|k| (m[k][k].max(0.0) * f64::from(unit)).sqrt() as f32);
    // Rotations keep the determinant, so the axes stay right-handed.
    let q = glam::DQuat::from_mat3(&glam::DMat3::from_cols_array_2d(&v)).normalize().as_quat();
    (scale, [q.w, q.x, q.y, q.z])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_merged_pair_keeps_mean_spread_and_cover() {
        let q = Quat::from_euler(glam::EulerRot::XYZ, 0.3, -1.1, 2.0);
        let turned = [q.w, q.x, q.y, q.z];
        let two = SplatData {
            positions: vec![[1.0, 2.0, 3.0], [1.002, 2.001, 3.0]],
            scales: vec![[0.02, 0.01, 0.001], [0.01, 0.02, 0.002]],
            rotations: vec![turned; 2],
            opacities: vec![0.4, 0.2],
            colors: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            sh_degree: 1,
            sh_rest: [[0.3; 9], [0.0; 9]].concat(),
            ..Default::default()
        };
        let one = halve(two.clone());
        assert_eq!(one.len(), 1);
        let t = 1.0 / 3.0;
        assert!((Vec3::from(one.positions[0]) - Vec3::new(1.0 + 0.002 * t, 2.0 + 0.001 * t, 3.0)).length() < 1e-6);
        assert!((Vec3::from(one.colors[0]) - Vec3::new(1.0 - t, t, 0.0)).length() < 1e-5);
        assert!((one.sh_rest[4] - 0.2).abs() < 1e-5);
        let d = Vec3::new(0.002, 0.001, 0.0);
        let want = spread(&two, 0) * (1.0 - t)
            + spread(&two, 1) * t
            + Mat3::from_cols(d * d.x, d * d.y, d * d.z) * (t * (1.0 - t));
        assert!(spread(&one, 0).abs_diff_eq(want, 1e-8), "{:?} is not {want:?}", spread(&one, 0));
        let covered = |s: &SplatData| (0..s.len()).map(|i| s.opacities[i] * area(s.scales[i])).sum::<f32>();
        assert!((covered(&one) / covered(&two) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn chunks_hold_every_splat_once_inside_their_box() {
        let n = 60_000u32;
        let mut sd = SplatData::default();
        for i in 0..n {
            // Most splats close together, a few far away: a sky.
            let r = if i % 100 == 0 { 4000.0 } else { 30.0 };
            let a = i as f32 * 2.399_963;
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let s = (1.0 - z * z).sqrt();
            sd.positions.push([r * s * a.cos(), r * s * a.sin(), r * z]);
            sd.scales.push([0.1; 3]);
        }
        let (tree, chunks) = split(&sd, (0..n).collect());
        let mut seen: Vec<u32> = chunks.concat();
        seen.sort_unstable();
        assert!(seen.iter().copied().eq(0..n));
        assert!(chunks.len() > 7 && chunks.len() < 60, "{} chunks", chunks.len());
        let mut todo = vec![&tree];
        while let Some(node) = todo.pop() {
            match node {
                Node::Split(b, two) => {
                    for c in two.iter() {
                        let (Node::Split(i, _) | Node::Leaf(i, _)) = c;
                        assert!(i[0].cmpge(b[0]).all() && i[1].cmple(b[1]).all());
                        todo.push(c);
                    }
                }
                Node::Leaf(b, at) => assert!(chunks[*at].iter().all(|&i| {
                    let p = Vec3::from(sd.positions[i as usize]);
                    p.cmpgt(b[0]).all() && p.cmplt(b[1]).all()
                })),
            }
        }
        // Splats that all lie in one place cannot be divided by place, but still are by number.
        let same =
            SplatData { positions: vec![[1.0; 3]; CHUNK + 1], scales: vec![[0.1; 3]; CHUNK + 1], ..Default::default() };
        assert_eq!(split(&same, (0..=CHUNK as u32).collect()).1.len(), 2);
    }
}
