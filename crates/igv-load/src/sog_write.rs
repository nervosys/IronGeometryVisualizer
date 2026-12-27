//! Writes Gaussian splats as PlayCanvas SOG (version 2): a `.sog` archive of lossless WebP images.
//!
//! Positions keep 16 bits per axis after a log transform, rotations 26 bits, scales and base colours one byte per
//! channel through a 256-entry codebook. View-dependent colour becomes an index into a palette of up to 65536 entries.
//!
//! Building that palette is what makes other encoders slow: they compare every splat with every entry. Here the
//! entries sit in cells, and a splat is compared only with those of the cells nearest to it.

use std::path::Path;

use igv_scene::{Geometry, Scene, SplatData};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::splat_lod::{self, Node};
use crate::webp_write;

const GENERATOR: &str = concat!("igv ", env!("CARGO_PKG_VERSION"));
const C0: f32 = 0.282_094_79;
/// Nearest cells whose palette entries a splat is compared with.
const PROBES: usize = 6;
/// Splats per palette entry the palette is trained on.
const TRAIN: usize = 16;

/// Splats of one level that share a file, in a chunked scene.
const PER_FILE: usize = 512 << 10;
/// Levels of detail of a chunked scene. Each has half the splats of the one before.
const LEVELS: usize = 5;

/// Whether `path` asks for a scene split into files (`lod-meta.json`) rather than one archive.
pub fn is_chunked(path: &Path) -> bool {
    path.file_name().is_some_and(|n| n.eq_ignore_ascii_case("lod-meta.json"))
}

/// Write every splat set of `scene` to `path`: a `.sog` archive, or, when it is named `lod-meta.json`, a scene in
/// chunks and levels of detail that viewers stream, its files in folders beside it. Returns the splats and the bytes.
pub fn write_sog(scene: &Scene, path: &Path) -> Result<(usize, u64), String> {
    let write = |path: &Path, bytes: &[u8]| {
        std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok::<_, String>(bytes.len() as u64)
    };
    with_splats(scene, |sd, shift| {
        if !is_chunked(path) {
            let (n, files) = encode(sd, shift, None)?;
            return Ok((n, write(path, &zip(&files)?)?));
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        let mut bytes = 0;
        let (n, index) = chunked(sd, shift, |name, files| {
            let dir = dir.join(name);
            std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            for (name, data) in files {
                bytes += write(&dir.join(name), &data)?;
            }
            Ok(())
        })?;
        // Last, so that it never names files that are not there.
        bytes += write(path, index.to_string().as_bytes())?;
        Ok((n, bytes))
    })
}

/// Encode a scene in chunks, handing each folder's files to `put`. Returns the splats of the finest level and the index.
fn chunked(
    sd: &SplatData,
    shift: glam::DVec3,
    mut put: impl FnMut(&str, Files) -> Result<(), String>,
) -> Result<(usize, Value), String> {
    check(sd)?;
    let fine = |i: &u32| sd.positions[*i as usize].iter().chain(&sd.scales[*i as usize]).all(|v| v.is_finite());
    let order: Vec<u32> = (0..sd.len() as u32).into_par_iter().filter(fine).collect();
    if order.is_empty() {
        return Err("there are no splats to write".into());
    }
    let (tree, chunks) = splat_lod::split(sd, order);
    // Making a palette takes far longer than using it, so one serves all files. Each stores the entries it uses.
    let palette = Palette::train(sd, &chunks.concat());
    let mut lods = vec![serde_json::Map::new(); chunks.len()];
    let mut names = Vec::new();
    let mut counts = Vec::new();
    let mut level: Vec<SplatData> = Vec::new();
    for l in 0..LEVELS {
        level = if l == 0 {
            chunks.par_iter().map(|c| splat_lod::pick(sd, c)).collect()
        } else {
            level.into_par_iter().map(splat_lod::halve).collect()
        };
        counts.push(level.iter().map(SplatData::len).sum::<usize>());
        let (mut from, mut file) = (0, 0);
        while from < level.len() {
            let mut all = SplatData::default();
            let mut to = from;
            while to < level.len() && (to == from || all.len() + level[to].len() <= PER_FILE) {
                lods[to]
                    .insert(l.to_string(), json!({"file": names.len(), "offset": all.len(), "count": level[to].len()}));
                splat_lod::append(&mut all, &level[to]);
                to += 1;
            }
            let name = format!("{l}_{file}");
            put(&name, encode(&all, shift, Some(&palette))?.1)?;
            names.push(format!("{name}/meta.json"));
            (from, file) = (to, file + 1);
        }
    }
    let index = json!({
        "version": 1,
        "asset": {"generator": GENERATOR},
        "count": counts.iter().sum::<usize>(),
        "counts": counts,
        "lodLevels": LEVELS,
        "filenames": names,
        "tree": node(&tree, &mut lods, shift),
    });
    Ok((counts[0], index))
}

fn node(n: &Node, lods: &mut [serde_json::Map<String, Value>], shift: glam::DVec3) -> Value {
    let bound = |b: &[glam::Vec3; 2]| {
        let [min, max] = b.map(|v| (v.as_dvec3() + shift).as_vec3().to_array());
        json!({"min": min, "max": max})
    };
    match n {
        Node::Split(b, two) => {
            let children: Vec<Value> = two.iter().map(|c| node(c, lods, shift)).collect();
            json!({"bound": bound(b), "children": children})
        }
        Node::Leaf(b, i) => json!({"bound": bound(b), "lods": std::mem::take(&mut lods[*i])}),
    }
}

/// Call `f` with the splats of the scene as one set, and how far to move them.
fn with_splats<T>(scene: &Scene, f: impl FnOnce(&SplatData, glam::DVec3) -> Result<T, String>) -> Result<T, String> {
    let merged;
    let mut sets = Vec::new();
    for i in scene.instances.iter().filter(|i| i.visible) {
        let Geometry::Splats(s) = i.geometry else {
            return Err("SOG holds only Gaussian splats, and this scene has other geometry too".into());
        };
        let m = glam::DMat4::from_cols_array(&i.transform);
        if !glam::DMat3::from_mat4(m).abs_diff_eq(glam::DMat3::IDENTITY, 1e-9) {
            return Err(format!("splats \"{}\" are rotated or scaled in the scene, which SOG cannot hold", i.name));
        }
        sets.push((&**scene.splats.get(s).ok_or("missing splats")?, m.w_axis.truncate()));
    }
    match sets[..] {
        [] => Err("the scene has no Gaussian splats".into()),
        [(s, t)] => f(s, t + glam::DVec3::from(s.origin)),
        _ => {
            merged = merge(&sets)?;
            f(&merged, glam::DVec3::ZERO)
        }
    }
}

/// Every array has an entry for every splat.
fn check(sd: &SplatData) -> Result<(), String> {
    let all = sd.positions.len();
    let per = 3 * ((sd.sh_degree + 1) * (sd.sh_degree + 1) - 1) as usize;
    if [sd.scales.len(), sd.rotations.len(), sd.opacities.len(), sd.colors.len()].iter().any(|&l| l != all)
        || sd.sh_rest.len() < all * per
    {
        return Err("the splat arrays have different lengths".into());
    }
    Ok(())
}

fn merge(sets: &[(&SplatData, glam::DVec3)]) -> Result<SplatData, String> {
    let mut out = SplatData { sh_degree: sets[0].0.sh_degree, ..Default::default() };
    for (s, t) in sets {
        if s.sh_degree != out.sh_degree {
            return Err("the splat sets have different SH degrees".into());
        }
        let t = *t + glam::DVec3::from(s.origin);
        out.positions.extend(s.positions.iter().map(|p| (glam::Vec3::from(*p).as_dvec3() + t).as_vec3().to_array()));
        out.scales.extend_from_slice(&s.scales);
        out.rotations.extend_from_slice(&s.rotations);
        out.opacities.extend_from_slice(&s.opacities);
        out.colors.extend_from_slice(&s.colors);
        out.sh_rest.extend_from_slice(&s.sh_rest);
    }
    Ok(out)
}

type Files = Vec<(&'static str, Vec<u8>)>;
/// Makes one image of the archive.
type Job<'a> = Box<dyn Fn() -> Result<Vec<u8>, String> + Sync + 'a>;

/// The files of the archive, `meta.json` last, and the splat count. With a `palette`, made for the scene these splats are
/// a part of, they keep their order.
fn encode(sd: &SplatData, shift: glam::DVec3, palette: Option<&Palette>) -> Result<(usize, Files), String> {
    let degree = sd.sh_degree.min(3);
    let coeffs = ((degree + 1) * (degree + 1) - 1) as usize;
    let all = sd.positions.len();
    check(sd)?;
    let logs: Vec<[f32; 3]> = sd
        .positions
        .par_iter()
        .map(|p| {
            let p = (glam::Vec3::from(*p).as_dvec3() + shift).to_array();
            p.map(|v| (v.signum() * v.abs().ln_1p()) as f32)
        })
        .collect();
    let ok = |i: &u32| logs[*i as usize].iter().all(|v| v.is_finite());
    let mut order: Vec<u32> = (0..all as u32).into_par_iter().filter(ok).collect();
    if order.is_empty() {
        return Err("there are no splats to write".into());
    }
    let n = order.len();
    let (lo, hi) = order
        .par_iter()
        .map(|&i| (logs[i as usize], logs[i as usize]))
        .reduce_with(|a, b| (std::array::from_fn(|k| a.0[k].min(b.0[k])), std::array::from_fn(|k| a.1[k].max(b.1[k]))))
        .expect("not empty");
    let mean = |i: u32| -> [u16; 3] {
        let l = logs[i as usize];
        std::array::from_fn(|k| ((l[k] - lo[k]) / (hi[k] - lo[k]).max(1e-20) * 65535.0).round() as u16)
    };
    // Neighbours in space become neighbours in the images, which compress better for it.
    if palette.is_none() {
        let mut keyed: Vec<(u64, u32)> = order.par_iter().map(|&i| (morton(mean(i)), i)).collect();
        keyed.par_sort_unstable();
        order.par_iter_mut().zip(&keyed).for_each(|(o, k)| *o = k.1);
    }

    let log_scale = |i: u32| sd.scales[i as usize].map(|s| if s > 1e-30 { s.min(1e12).ln() } else { -69.0 });
    let dc = |i: u32| sd.colors[i as usize].map(|c| if c.is_finite() { (c - 0.5) / C0 } else { 0.0 });
    let ((scale_book, color_book), palette) = rayon::join(
        || rayon::join(|| Codebook::new(&order, log_scale), || Codebook::new(&order, dc)),
        || match palette {
            Some(p) => p.label(sd, &order),
            None => Palette::train(sd, &order).label(sd, &order),
        },
    );

    // Dimensions are multiples of four, as in PlayCanvas' own files.
    let w = ((n as f64).sqrt() / 4.0).ceil() as usize * 4;
    let h = n.div_ceil(w).div_ceil(4) * 4;
    let rgba = |px: &(dyn Fn(usize, u32) -> [u8; 4] + Sync)| {
        let mut v = vec![[0u8, 0, 0, 255]; w * h];
        v.par_iter_mut().zip(&order).enumerate().for_each(|(at, (o, &i))| *o = px(at, i));
        v
    };
    let opaque = |[r, g, b]: [u8; 3]| [r, g, b, 255];
    let mut jobs: Vec<(&'static str, Job<'_>)> = vec![
        ("means_l.webp", Box::new(|| webp_write::encode(rgba(&|_, i| opaque(mean(i).map(|v| v as u8))), w))),
        ("means_u.webp", Box::new(|| webp_write::encode(rgba(&|_, i| opaque(mean(i).map(|v| (v >> 8) as u8))), w))),
        ("quats.webp", Box::new(|| webp_write::encode(rgba(&|_, i| pack_rotation(sd.rotations[i as usize])), w))),
        (
            "scales.webp",
            Box::new(|| webp_write::encode(rgba(&|_, i| opaque(log_scale(i).map(|v| scale_book.index(v)))), w)),
        ),
        (
            "sh0.webp",
            Box::new(|| {
                let px = |i: u32| {
                    let [r, g, b] = dc(i).map(|v| color_book.index(v));
                    [r, g, b, (sd.opacities[i as usize].clamp(0.0, 1.0) * 255.0).round() as u8]
                };
                webp_write::encode(rgba(&|_, i| px(i)), w)
            }),
        ),
    ];
    let mut meta = json!({
        "version": 2,
        "asset": {"generator": GENERATOR},
        "count": n,
        "means": {"mins": lo, "maxs": hi, "files": ["means_l.webp", "means_u.webp"]},
        "scales": {"codebook": scale_book.values, "files": ["scales.webp"]},
        "quats": {"files": ["quats.webp"]},
        "sh0": {"codebook": color_book.values, "files": ["sh0.webp"]},
    });
    if let Some((entries, labels)) = &palette {
        let per = coeffs * 3;
        let count = entries.len() / per;
        let ids: Vec<u32> = (0..count as u32).collect();
        // The codebook covers all three channels, so feed it the values three at a time.
        let thirds: Vec<u32> = (0..(entries.len() / 3) as u32).collect();
        let book = Codebook::new(&thirds, |t| std::array::from_fn(|k| entries[t as usize * 3 + k]));
        meta["shN"] = json!({"count": count, "bands": degree, "codebook": book.values,
            "files": ["shN_centroids.webp", "shN_labels.webp"]});
        jobs.push((
            "shN_centroids.webp",
            Box::new(move || {
                let (w, h) = (64 * coeffs, ids.len().div_ceil(64));
                let mut v = vec![[0, 0, 0, 255]; w * h];
                for (o, e) in v.iter_mut().zip(entries.as_chunks::<3>().0) {
                    *o = [book.index(e[0]), book.index(e[1]), book.index(e[2]), 255];
                }
                webp_write::encode(v, w)
            }),
        ));
        jobs.push((
            "shN_labels.webp",
            Box::new(|| webp_write::encode(rgba(&|at, _| [labels[at] as u8, (labels[at] >> 8) as u8, 0, 255]), w)),
        ));
    }
    let mut files: Files = jobs.par_iter().map(|(name, job)| Ok((*name, job()?))).collect::<Result<_, String>>()?;
    drop(jobs);
    files.push(("meta.json", meta.to_string().into_bytes()));
    Ok((n, files))
}

/// Interleave the bits of three 16-bit coordinates.
pub(crate) fn morton(p: [u16; 3]) -> u64 {
    let spread = |v: u16| {
        let mut x = u64::from(v);
        x = (x | x << 16) & 0xFF00_00FF;
        x = (x | x << 8) & 0x00F0_0F00_F00F;
        x = (x | x << 4) & 0x0C30_C30C_30C3;
        (x | x << 2) & 0x2492_4924_9249
    };
    spread(p[0]) | spread(p[1]) << 1 | spread(p[2]) << 2
}

/// (w, x, y, z) without its largest component; alpha says which one that is.
fn pack_rotation(q: [f32; 4]) -> [u8; 4] {
    let len = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    let q = if len.is_finite() && len > 1e-12 { q.map(|v| v / len) } else { [1.0, 0.0, 0.0, 0.0] };
    let big = (1..4).fold(0, |b, k| if q[k].abs() > q[b].abs() { k } else { b });
    let sign = q[big].signum();
    let mut rest = (0..4)
        .filter(|&k| k != big)
        .map(|k| ((q[k] * sign * std::f32::consts::FRAC_1_SQRT_2 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8);
    let mut next = || rest.next().unwrap_or(0);
    [next(), next(), next(), 252 + big as u8]
}

/// 256 ascending values that stand in for all others with the least squared error.
struct Codebook {
    values: Vec<f32>,
    /// Midpoints between neighbouring values.
    edges: Vec<f32>,
}

impl Codebook {
    fn new(ids: &[u32], get: impl Fn(u32) -> [f32; 3] + Sync) -> Self {
        const BINS: usize = 1 << 16;
        let (lo, hi) = ids
            .par_iter()
            .flat_map_iter(|&i| get(i))
            .fold(|| (f32::MAX, f32::MIN), |r, v| (r.0.min(v), r.1.max(v)))
            .reduce(|| (f32::MAX, f32::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let width = f64::from(hi - lo).max(1e-12) / BINS as f64;
        let hist = ids
            .par_chunks(1 << 18)
            .fold(
                || vec![0u32; BINS],
                |mut h, c| {
                    for v in c.iter().flat_map(|&i| get(i)) {
                        h[(((f64::from(v - lo)) / width) as usize).min(BINS - 1)] += 1;
                    }
                    h
                },
            )
            .reduce(
                || vec![0u32; BINS],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            );
        // One-dimensional k-means on the histogram. It starts from the spacing that is best for many levels, a density
        // proportional to the cube root of the data's.
        let (mut count, mut sum, mut root) = (vec![0.0f64], vec![0.0f64], vec![0.0f64]);
        for (b, &c) in hist.iter().enumerate() {
            let c = f64::from(c);
            count.push(count[b] + c);
            sum.push(sum[b] + c * (b as f64 + 0.5));
            root.push(root[b] + c.cbrt());
        }
        let total = root[BINS];
        let mut v: Vec<f64> =
            (0..256).map(|k| root.partition_point(|&r| r < total * (k as f64 + 0.5) / 256.0) as f64 - 0.5).collect();
        for _ in 0..60 {
            let cut = |k: usize| match k {
                0 => 0,
                256 => BINS,
                _ => ((v[k - 1] + v[k]) * 0.5).round().clamp(0.0, BINS as f64) as usize,
            };
            v = (0..256)
                .map(|k| {
                    let (a, b) = (cut(k), cut(k + 1).max(cut(k)));
                    let c = count[b] - count[a];
                    if c > 0.0 { (sum[b] - sum[a]) / c } else { v[k] }
                })
                .collect();
            v.sort_unstable_by(f64::total_cmp);
        }
        let values: Vec<f32> = v.iter().map(|b| (f64::from(lo) + b * width) as f32).collect();
        let edges = values.windows(2).map(|w| (w[0] + w[1]) * 0.5).collect();
        Self { values, edges }
    }

    fn index(&self, v: f32) -> u8 {
        self.edges.partition_point(|&e| e < v) as u8
    }
}

/// Run `f` compiled for AVX2 where the processor has it. The operations and their order are the same, and so is the
/// result.
#[inline(always)]
fn fast<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        #[target_feature(enable = "avx2")]
        fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        // SAFETY: the processor was just asked.
        return unsafe { avx2(f) };
    }
    f()
}

/// Squared distance, given up once it exceeds `limit`. `D` is a multiple of 8: coefficients are padded with zeros.
#[inline(always)]
fn distance<const D: usize>(a: &[f32; D], b: &[f32; D], limit: f32) -> f32 {
    let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    let mut lanes = [0.0f32; 8];
    let mut sum = 0.0;
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        for l in 0..8 {
            let d = x[l] - y[l];
            lanes[l] += d * d;
        }
        if k % 2 == 1 || k + 1 == a.len() {
            sum = lanes.iter().sum();
            if sum > limit {
                break;
            }
        }
    }
    sum
}

#[inline(always)]
fn nearest<const D: usize>(p: &[f32; D], among: &[[f32; D]]) -> (u32, f32) {
    let mut best = (0, f32::MAX);
    for (k, c) in among.iter().enumerate() {
        let d = distance(p, c, best.1);
        if d < best.1 {
            best = (k as u32, d);
        }
    }
    best
}

/// Index of the nearest of `among` for every point.
fn nearest_all<const D: usize>(points: &[&[f32; D]], among: &[[f32; D]]) -> Vec<u32> {
    let mut out = vec![0; points.len()];
    out.par_chunks_mut(1024).zip(points.par_chunks(1024)).for_each(|(o, p)| {
        fast(|| o.iter_mut().zip(p).for_each(|(o, p)| *o = nearest(p, among).0));
    });
    out
}

/// Plain k-means of a small set, seeded with evenly spaced members.
fn small_kmeans<const D: usize>(points: &[&[f32; D]], k: usize, rounds: usize) -> Vec<[f32; D]> {
    let mut centers: Vec<[f32; D]> = (0..k).map(|c| *points[c * points.len() / k]).collect();
    for _ in 0..rounds {
        let mut sums = vec![([0.0f32; D], 0u32); k];
        for (p, c) in points.iter().zip(nearest_all(points, &centers)) {
            let s = &mut sums[c as usize];
            s.0.iter_mut().zip(*p).for_each(|(a, b)| *a += b);
            s.1 += 1;
        }
        for (c, (sum, n)) in centers.iter_mut().zip(&sums).filter(|(_, s)| s.1 > 0) {
            *c = sum.map(|v| v / *n as f32);
        }
    }
    centers
}

/// Palette entries grouped by the cell they lie in.
struct Cells<const D: usize> {
    centers: Vec<[f32; D]>,
    /// Entries `starts[c]..starts[c + 1]` belong to cell `c`.
    starts: Vec<usize>,
    entries: Vec<[f32; D]>,
}

impl<const D: usize> Cells<D> {
    fn new(centers: Vec<[f32; D]>, entries: Vec<[f32; D]>) -> Self {
        let all: Vec<&[f32; D]> = entries.iter().collect();
        let mut at: Vec<(u32, usize)> = nearest_all(&all, &centers).into_iter().zip(0..).collect();
        at.par_sort_unstable();
        let starts = (0..=centers.len()).map(|c| at.partition_point(|a| (a.0 as usize) < c)).collect();
        Self { centers, starts, entries: at.iter().map(|a| entries[a.1]).collect() }
    }

    /// The closest entry for each of `n` points. Neighbours in the list tend to share one, so each search starts from
    /// the last result, which rules most candidates out early. Runs have a fixed length, so that the result does not
    /// depend on the thread count.
    fn find_all(&self, n: usize, point: impl Fn(usize) -> [f32; D] + Sync) -> Vec<u32> {
        const RUN: usize = 1024;
        let mut out = vec![0u32; n];
        out.par_chunks_mut(RUN).enumerate().for_each(|(r, run)| {
            let mut last = 0;
            fast(|| {
                for (k, o) in run.iter_mut().enumerate() {
                    last = self.find(&point(r * RUN + k), last);
                    *o = last;
                }
            });
        });
        out
    }

    /// The closest of entry `guess` and those of the nearest cells.
    #[inline(always)]
    fn find(&self, p: &[f32; D], guess: u32) -> u32 {
        let mut near = [(f32::MAX, 0usize); PROBES];
        for (c, center) in self.centers.iter().enumerate() {
            let d = distance(p, center, near[PROBES - 1].0);
            if d < near[PROBES - 1].0 && self.starts[c] < self.starts[c + 1] {
                let at = near.partition_point(|x| x.0 <= d);
                near.copy_within(at..PROBES - 1, at + 1);
                near[at] = (d, c);
            }
        }
        let mut best = (guess, distance(p, &self.entries[guess as usize], f32::MAX));
        for &(_, c) in near.iter().filter(|x| x.0 < f32::MAX) {
            let from = self.starts[c];
            for (k, e) in self.entries[from..self.starts[c + 1]].iter().enumerate() {
                let d = distance(p, e, best.1);
                if d < best.1 {
                    best = ((from + k) as u32, d);
                }
            }
        }
        best.0
    }

    /// Move every entry to the mean of the points it stands for.
    fn refine(self, points: &[[f32; D]]) -> Self {
        let labels = self.find_all(points.len(), |i| points[i]);
        let mut by: Vec<u32> = (0..labels.len() as u32).collect();
        by.par_sort_unstable_by_key(|&i| (labels[i as usize], i));
        let mut entries = self.entries;
        entries.par_iter_mut().enumerate().for_each(|(e, out)| {
            let from = by.partition_point(|&i| labels[i as usize] < e as u32);
            let mut sum = [0.0f32; D];
            let mut n = 0u32;
            for &i in by[from..].iter().take_while(|&&i| labels[i as usize] == e as u32) {
                sum.iter_mut().zip(&points[i as usize]).for_each(|(a, b)| *a += b);
                n += 1;
            }
            if n > 0 {
                *out = sum.map(|v| v / n as f32);
            }
        });
        Self::new(self.centers, entries)
    }
}

/// Entries that stand in for the view-dependent colour of splats, by SH degree.
enum Palette {
    None,
    One(Cells<16>),
    Two(Cells<24>),
    Three(Cells<48>),
}

impl Palette {
    fn train(sd: &SplatData, order: &[u32]) -> Self {
        let sh = &sd.sh_rest;
        match sd.sh_degree {
            0 => Self::None,
            1 => Self::One(train(sh, 9, order)),
            2 => Self::Two(train(sh, 24, order)),
            _ => Self::Three(train(sh, 45, order)),
        }
    }

    /// The entries that the splats `order` names use, and the entry of each splat.
    fn label(&self, sd: &SplatData, order: &[u32]) -> Option<(Vec<f32>, Vec<u32>)> {
        let sh = &sd.sh_rest;
        match self {
            Self::None => None,
            Self::One(p) => Some(label(p, sh, 9, order)),
            Self::Two(p) => Some(label(p, sh, 24, order)),
            Self::Three(p) => Some(label(p, sh, 45, order)),
        }
    }
}

fn point<const D: usize>(sh: &[f32], per: usize, i: u32) -> [f32; D] {
    let mut p = [0.0; D];
    for (o, v) in p.iter_mut().zip(&sh[i as usize * per..][..per]) {
        *o = if v.is_finite() { *v } else { 0.0 };
    }
    p
}

/// The palette, flattened, and the entry of each splat in `order`. A splat has `per` values, at most `D`.
fn train<const D: usize>(sh: &[f32], per: usize, order: &[u32]) -> Cells<D> {
    let point = |i: u32| point::<D>(sh, per, i);
    let n = order.len();
    // As many entries as PlayCanvas uses: 1024 to 65536 by splat count.
    let size = if n < 2048 { n.min(1024) } else { 1024 << (n / 1024).ilog2().min(6) };
    let cells = (size as f64).sqrt().round().max(1.0) as usize;
    // Train on an even sample; in Morton order that covers the whole scene.
    let m = n.min(size * TRAIN);
    let sample: Vec<[f32; D]> = (0..m).into_par_iter().map(|k| point(order[k * n / m])).collect();
    let few: Vec<&[f32; D]> = sample.iter().step_by((m / (cells * 64)).max(1)).collect();
    let centers = small_kmeans(&few, cells, 8);

    let all: Vec<&[f32; D]> = sample.iter().collect();
    let mut at: Vec<(u32, u32)> = nearest_all(&all, &centers).into_iter().zip(0..).collect();
    at.par_sort_unstable();
    // Entries per cell follow its share of the squared error, so that varied regions get more.
    let entries: Vec<[f32; D]> = at
        .chunk_by(|a, b| a.0 == b.0)
        .scan(0, |seen, run| {
            let from = *seen * size / m;
            *seen += run.len();
            Some((run, (*seen * size / m - from).min(run.len())))
        })
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter(|(_, k)| *k > 0)
        .flat_map_iter(|(run, k)| {
            let points: Vec<&[f32; D]> = run.iter().map(|r| &sample[r.1 as usize]).collect();
            small_kmeans(&points, k, 5)
        })
        .collect();
    let mut found = Cells::new(centers, entries);
    for _ in 0..3 {
        found = found.refine(&sample);
    }
    found
}

/// Entries for the splats `order` names, and the entry of each.
fn label<const D: usize>(found: &Cells<D>, sh: &[f32], per: usize, order: &[u32]) -> (Vec<f32>, Vec<u32>) {
    let mut labels = found.find_all(order.len(), |k| point(sh, per, order[k]));
    // Number the entries by how often they are used, so that the high byte of the labels compresses.
    let mut uses = vec![0u32; found.entries.len()];
    labels.iter().for_each(|&l| uses[l as usize] += 1);
    let mut rank: Vec<u32> = (0..uses.len() as u32).collect();
    rank.sort_by_key(|&e| std::cmp::Reverse(uses[e as usize]));
    rank.truncate(uses.iter().filter(|&&u| u > 0).count());
    let mut number = vec![0u32; uses.len()];
    rank.iter().enumerate().for_each(|(k, &e)| number[e as usize] = k as u32);
    labels.par_iter_mut().for_each(|l| *l = number[*l as usize]);
    (rank.iter().flat_map(|&e| &found.entries[e as usize][..per]).copied().collect(), labels)
}

/// An uncompressed ZIP archive: the images are compressed already.
fn zip(files: &[(&str, Vec<u8>)]) -> Result<Vec<u8>, String> {
    let small = |v: usize| u32::try_from(v).map_err(|_| "the scene is too large for one .sog file".to_string());
    let (mut out, mut dir) = (Vec::new(), Vec::new());
    for (name, data) in files {
        let mut crc = flate2::Crc::new();
        crc.update(data);
        let (at, len) = (small(out.len())?, small(data.len())?);
        // From "version needed" to "extra length": stored, dated 1980-01-01 so that equal scenes give equal files.
        let mut head = Vec::new();
        [20u16, 0, 0, 0, 0x21].iter().for_each(|v| head.extend(v.to_le_bytes()));
        [crc.sum(), len, len].iter().for_each(|v| head.extend(v.to_le_bytes()));
        [name.len() as u16, 0].iter().for_each(|v| head.extend(v.to_le_bytes()));
        out.extend(b"PK\x03\x04");
        out.extend(&head);
        out.extend(name.as_bytes());
        out.extend(data);
        dir.extend(b"PK\x01\x02\x14\x00");
        dir.extend(&head);
        dir.extend([0u8; 10]);
        dir.extend(at.to_le_bytes());
        dir.extend(name.as_bytes());
    }
    let (at, len, n) = (small(out.len())?, small(dir.len())?, files.len() as u16);
    out.extend(dir);
    out.extend(b"PK\x05\x06\0\0\0\0");
    [n, n].iter().for_each(|v| out.extend(v.to_le_bytes()));
    [len, at].iter().for_each(|v| out.extend(v.to_le_bytes()));
    out.extend([0, 0]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(n: usize, degree: u32) -> Scene {
        let mut r = 9u32;
        let mut next = || {
            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (r >> 8) as f32 / (1u32 << 24) as f32
        };
        let per = 3 * ((degree + 1) * (degree + 1) - 1) as usize;
        let mut sd = SplatData { name: "s".into(), sh_degree: degree, origin: [10.0, 0.0, -3.0], ..Default::default() };
        for _ in 0..n {
            sd.positions.push([next() * 8.0 - 4.0, next() * 2.0, next() * 30.0]);
            sd.scales.push(std::array::from_fn(|_| 0.001 * 300f32.powf(next())));
            let q = glam::Vec4::new(next() - 0.5, next() - 0.5, next() - 0.5, next() - 0.5).normalize();
            sd.rotations.push(q.to_array());
            sd.opacities.push(next());
            sd.colors.push([next(), next(), next()]);
            // View-dependent colour that varies along two directions only, as real scans nearly do.
            let (a, b) = (next() - 0.5, next() - 0.5);
            sd.sh_rest.extend((0..per).map(|k| 0.3 * (a * (k as f32).sin() + b * (k as f32 * 1.7).cos())));
        }
        let mut s = Scene::new("s");
        s.add_splats(sd);
        s
    }

    /// What is written reads back as the same splats, within the format's precision.
    #[test]
    fn sog_round_trip() {
        let path = std::env::temp_dir().join(format!("igv-{}.sog", std::process::id()));
        for (n, degree) in [(1usize, 0u32), (3000, 1), (3000, 2), (4000, 3)] {
            let a = scene(n, degree);
            assert_eq!(write_sog(&a, &path).unwrap(), (n, std::fs::metadata(&path).unwrap().len()));
            let b = crate::splat_formats::try_load(&path, None).unwrap().unwrap();
            let (a, b) = (&a.splats[0], &b.splats[0]);
            assert_eq!((b.len(), b.sh_degree), (n, degree));
            // The order changes: match by position, which is by far the most precise field.
            let world =
                |s: &SplatData, i: usize| glam::Vec3::from(s.positions[i]) + glam::DVec3::from(s.origin).as_vec3();
            let sorted = |s: &SplatData| {
                let mut v: Vec<usize> = (0..n).collect();
                v.sort_by(|&i, &j| world(s, i).z.total_cmp(&world(s, j).z));
                v
            };
            let (ia, ib) = (sorted(a), sorted(b));
            let per = a.sh_rest.len() / n;
            let (mut sh_err, mut sh_all) = (0.0f64, 1e-12f64);
            let mut matched = 0;
            for (k, &j) in ib.iter().enumerate() {
                let near = ia[k.saturating_sub(4)..(k + 5).min(n)]
                    .iter()
                    .copied()
                    .find(|&i| (world(a, i) - world(b, j)).abs().max_element() < 0.003);
                let Some(i) = near else { continue };
                matched += 1;
                assert!((a.opacities[i] - b.opacities[j]).abs() < 0.003);
                let dot: f32 = a.rotations[i].iter().zip(&b.rotations[j]).map(|(x, y)| x * y).sum();
                assert!(dot.abs() > 0.9999, "rotation {dot}");
                for c in 0..3 {
                    assert!((a.scales[i][c] / b.scales[j][c]).ln().abs() < 0.03);
                    assert!((a.colors[i][c] - b.colors[j][c]).abs() < 0.01);
                }
                for c in 0..per {
                    let (x, y) = (a.sh_rest[i * per + c], b.sh_rest[j * per + c]);
                    sh_err += f64::from(x - y).powi(2);
                    sh_all += f64::from(x).powi(2);
                }
            }
            assert!(matched * 100 >= n * 99, "{matched} of {n} matched");
            assert!(sh_err / sh_all < 0.01, "SH error {:.4}", sh_err / sh_all);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_chunked_scene_reads_back() {
        let dir = std::env::temp_dir().join(format!("igv-chunked-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lod-meta.json");
        let mut a = scene(20_000, 1);
        // One splat that cannot be placed is left out.
        std::sync::Arc::make_mut(&mut a.splats[0]).positions[7][1] = f32::NAN;
        let n = 19_999;
        let (written, bytes) = write_sog(&a, &path).unwrap();
        assert_eq!(written, n);
        let b = crate::splat_formats::try_load(&path, None).unwrap().unwrap();
        assert_eq!((b.splats[0].len(), b.splats[0].sh_degree), (n, 1));
        let sum = |s: &Scene| {
            let s = &s.splats[0];
            let o = glam::DVec3::from(s.origin);
            let p = s.positions.iter().filter(|p| p[1].is_finite());
            p.map(|p| o + glam::Vec3::from(*p).as_dvec3()).sum::<glam::DVec3>() / n as f64
        };
        assert!((sum(&a) - sum(&b)).length() < 1e-3);

        let index: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!((&index["version"], &index["lodLevels"]), (&json!(1), &json!(LEVELS)));
        let counts: Vec<usize> =
            index["counts"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as usize).collect();
        for w in counts.windows(2) {
            assert!((w[1] as f64 / w[0] as f64 - 0.5).abs() < 0.01, "{counts:?}");
        }
        // Every leaf has every level, and the runs fill each file exactly.
        let names = index["filenames"].as_array().unwrap();
        let mut held = vec![0; names.len()];
        let (mut todo, mut leaves) = (vec![&index["tree"]], 0);
        while let Some(node) = todo.pop() {
            todo.extend(node["children"].as_array().into_iter().flatten());
            let Some(lods) = node["lods"].as_object() else { continue };
            leaves += 1;
            assert_eq!(lods.len(), LEVELS);
            lods.values().for_each(|r| held[r["file"].as_u64().unwrap() as usize] += r["count"].as_u64().unwrap());
        }
        assert!(leaves > 1);
        let mut size = std::fs::metadata(&path).unwrap().len();
        for (name, held) in names.iter().zip(held) {
            let file = dir.join(name.as_str().unwrap());
            let meta: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
            assert_eq!(meta["count"], json!(held));
            size += std::fs::read_dir(file.parent().unwrap())
                .unwrap()
                .map(|f| f.unwrap().metadata().unwrap().len())
                .sum::<u64>();
        }
        assert_eq!(size, bytes);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sog_refuses_what_it_cannot_hold() {
        let path = Path::new("never-written.sog");
        assert!(write_sog(&Scene::new("empty"), path).unwrap_err().contains("no Gaussian splats"));
        let mut s = scene(10, 0);
        s.instances[0].transform = glam::DMat4::from_rotation_x(0.3).to_cols_array();
        assert!(write_sog(&s, path).unwrap_err().contains("rotated"));
        assert!(!path.exists());
    }
}
