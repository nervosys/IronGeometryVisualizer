//! Lossless WebP (VP8L) for images that hold data rather than pictures.
//!
//! General encoders assume the colour channels resemble each other and subtract green from red and blue. For packed
//! splat data that adds noise: a two-byte index grows by half. This one measures which of the few transforms helps,
//! then Huffman-codes each channel. It leaves out back references, which find nothing in such data.

use rayon::prelude::*;

struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    /// Append the low `n` bits of `v` (at most 32).
    #[inline]
    fn put(&mut self, v: u32, n: u32) {
        self.acc |= u64::from(v) << self.n;
        self.n += n;
        if self.n >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.n -= 32;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        while self.n > 0 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n = self.n.saturating_sub(8);
        }
        self.out
    }
}

/// Huffman code lengths of at most `limit` bits; 0 for unused symbols. At least two symbols must be used.
fn code_lengths(counts: &[u64], limit: u8) -> Vec<u8> {
    let mut counts = counts.to_vec();
    loop {
        let mut heap: std::collections::BinaryHeap<_> =
            counts.iter().enumerate().filter(|c| *c.1 > 0).map(|(s, &c)| std::cmp::Reverse((c, s))).collect();
        // Leaves are numbered by symbol, inner nodes after them; parents always follow their children.
        let mut parent = vec![0usize; counts.len()];
        while let (Some(a), Some(b)) = (heap.pop(), heap.pop()) {
            let node = parent.len();
            parent.push(0);
            parent[a.0.1] = node;
            parent[b.0.1] = node;
            if heap.is_empty() {
                break;
            }
            heap.push(std::cmp::Reverse((a.0.0 + b.0.0, node)));
        }
        let mut depth = vec![0u32; parent.len()];
        for s in (0..parent.len() - 1).rev() {
            if parent[s] > 0 {
                depth[s] = depth[parent[s]] + 1;
            }
        }
        if depth.iter().all(|&d| d <= u32::from(limit)) {
            return depth[..counts.len()].iter().map(|&d| d as u8).collect();
        }
        // Too deep: flatten the distribution and try again.
        counts.iter_mut().filter(|c| **c > 0).for_each(|c| *c = *c / 2 + 1);
    }
}

/// Canonical codes for `lengths`, bit-reversed because the stream is filled from the low bit.
fn codes(lengths: &[u8]) -> Vec<(u32, u32)> {
    let mut out = vec![(0, 0); lengths.len()];
    let mut code = 0u32;
    for len in 1..=15u8 {
        for (o, _) in out.iter_mut().zip(lengths).filter(|(_, l)| **l == len) {
            *o = (code.reverse_bits() >> (32 - u32::from(len)), u32::from(len));
            code += 1;
        }
        code <<= 1;
    }
    out
}

/// Write the prefix code for one channel and return it. `alphabet` counts its symbols, used or not.
fn write_code(b: &mut Bits, counts: &[u64], alphabet: usize) -> Vec<(u32, u32)> {
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    if used.len() < 2 && used.first().is_none_or(|&s| s < 256) {
        // A lone symbol takes no bits at all.
        b.put(1, 1);
        b.put(0, 1);
        b.put(1, 1);
        b.put(used.first().map_or(0, |&s| s as u32), 8);
        return vec![(0, 0); counts.len()];
    }
    let mut counts = counts.to_vec();
    if used.len() < 2 {
        // Too high for the short form above, so give it company that is never written.
        counts[0] = 1;
    }
    let mut lengths = code_lengths(&counts, 15);
    let table = codes(&lengths);
    lengths.resize(alphabet, 0);
    // The lengths themselves are run-length and Huffman coded.
    let mut runs: Vec<(usize, u32, u32)> = Vec::new();
    for run in lengths.chunk_by(|a, b| a == b) {
        let (v, mut n) = (run[0] as usize, run.len());
        if v > 0 {
            runs.push((v, 0, 0));
            n -= 1;
        }
        while n > 0 {
            let (code, take, base, bits) = match (v, n) {
                (0, 11..) => (18, n.min(138), 11, 7),
                (0, 3..) => (17, n, 3, 3),
                (1.., 3..) => (16, n.min(6), 3, 2),
                _ => (v, 1, 1, 0),
            };
            runs.push((code, (take - base) as u32, bits));
            n -= take;
        }
    }
    let mut meta = [0u64; 19];
    runs.iter().for_each(|r| meta[r.0] += 1);
    // A code needs two symbols; the extra ones are never written.
    meta[0] = meta[0].max(1);
    meta[1] = meta[1].max(1);
    let meta_lengths = code_lengths(&meta, 7);
    let meta_codes = codes(&meta_lengths);
    b.put(0, 1);
    b.put(19 - 4, 4);
    for s in [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
        b.put(u32::from(meta_lengths[s]), 3);
    }
    b.put(0, 1);
    for (s, extra, bits) in runs {
        b.put(meta_codes[s].0, meta_codes[s].1);
        b.put(extra, bits);
    }
    table
}

type Histogram = [[u64; 256]; 4];

fn histogram(px: &[[u8; 4]]) -> Histogram {
    let add = |mut h: Histogram, o: &Histogram| {
        h.as_flattened_mut().iter_mut().zip(o.as_flattened()).for_each(|(a, b)| *a += b);
        h
    };
    px.par_chunks(1 << 18)
        .map(|c| {
            let mut h = [[0u64; 256]; 4];
            for p in c {
                (0..4).for_each(|k| h[k][usize::from(p[k])] += 1);
            }
            h
        })
        .reduce(|| [[0; 256]; 4], |a, b| add(a, &b))
}

/// Bits that Huffman coding needs at least.
fn cost(h: &Histogram) -> f64 {
    h.iter().map(|c| channel_cost(c)).sum()
}

fn channel_cost(c: &[u64]) -> f64 {
    let total = c.iter().sum::<u64>() as f64;
    c.iter().filter(|n| **n > 0).map(|&n| n as f64 * (total / n as f64).log2()).sum()
}

/// Colours seen lately, by a hash of 10 bits. A pixel found here takes one symbol instead of four.
struct Cache([[u8; 4]; 1 << Cache::BITS]);

impl Cache {
    const BITS: u32 = 10;
    /// Green symbols before the cache's: 256 values and 24 lengths of back references.
    const FIRST: usize = 280;

    fn new() -> Self {
        Self([[0; 4]; 1 << Self::BITS])
    }

    /// The slot of `p` when it holds that colour already; otherwise it does from now on.
    fn hit(&mut self, p: [u8; 4]) -> Option<usize> {
        let slot = u32::from_be_bytes([p[3], p[0], p[1], p[2]]).wrapping_mul(0x1e35_a7bd) >> (32 - Self::BITS);
        let old = std::mem::replace(&mut self.0[slot as usize], p);
        (old == p).then_some(slot as usize)
    }
}

fn less_green(px: &[[u8; 4]]) -> Vec<[u8; 4]> {
    px.par_iter().map(|p| [p[0].wrapping_sub(p[1]), p[1], p[2].wrapping_sub(p[1]), p[3]]).collect()
}

/// Every pixel minus its left neighbour (the first of a row: minus the one above).
fn less_left(px: &[[u8; 4]], w: usize) -> Vec<[u8; 4]> {
    (0..px.len())
        .into_par_iter()
        .with_min_len(1 << 14)
        .map(|i| {
            let from = match i {
                0 => [0, 0, 0, 255],
                _ if i % w == 0 => px[i - w],
                _ => px[i - 1],
            };
            std::array::from_fn(|k| px[i][k].wrapping_sub(from[k]))
        })
        .collect()
}

/// Encode RGBA pixels, `w` to a row.
pub(crate) fn encode(px: Vec<[u8; 4]>, w: usize) -> Result<Vec<u8>, String> {
    let h = px.len() / w.max(1);
    if w == 0 || h == 0 || w * h != px.len() || w > 1 << 14 || h > 1 << 14 {
        return Err(format!("{} pixels in rows of {w} do not make a WebP image", px.len()));
    }
    // (left predictor, green subtracted), cheapest first.
    let alpha = px.par_iter().any(|p| p[3] != 255);
    let left = less_left(&px, w);
    let mut best = (f64::MAX, false, false, px, [[0; 256]; 4]);
    let green = less_green(&best.3);
    let left_green = less_green(&left);
    for (l, g, v) in [(false, true, green), (true, false, left), (true, true, left_green)] {
        if best.0 == f64::MAX {
            best.4 = histogram(&best.3);
            best.0 = cost(&best.4);
        }
        let hist = histogram(&v);
        let bits = cost(&hist);
        if bits < best.0 {
            best = (bits, l, g, v, hist);
        }
    }
    let (bits, use_left, use_green, px, mut hist) = best;
    let mut greens = hist[1].to_vec();
    greens.resize(Cache::FIRST, 0);
    let mut cache = Some(Cache::new());
    if let Some(c) = &mut cache {
        let mut with = [[0u64; 256]; 4];
        let mut slots = vec![0u64; 1 << Cache::BITS];
        for p in &px {
            match c.hit(*p) {
                Some(slot) => slots[slot] += 1,
                None => (0..4).for_each(|k| with[k][usize::from(p[k])] += 1),
            }
        }
        let mut all = with[1].to_vec();
        all.resize(Cache::FIRST, 0);
        all.extend(slots);
        // Each slot in use needs about four bits in the code table.
        let table = all[Cache::FIRST..].iter().filter(|n| **n > 0).count() as f64 * 4.0;
        if channel_cost(&all) + [0, 2, 3].map(|k| channel_cost(&with[k])).iter().sum::<f64>() + table < bits {
            (hist, greens) = (with, all);
        } else {
            cache = None;
        }
    }

    let mut b = Bits { out: Vec::with_capacity(px.len() * 4), acc: 0, n: 0 };
    b.put(0x2f, 8);
    b.put(w as u32 - 1, 14);
    b.put(h as u32 - 1, 14);
    b.put(u32::from(alpha), 1);
    b.put(0, 3);
    if use_left {
        // Predictor transform in blocks of 512 pixels, whose map says mode 1 (left) everywhere.
        b.put(1, 1);
        b.put(0, 2);
        b.put(7, 3);
        b.put(0, 1);
        let only = |s: usize| std::array::from_fn::<u64, 256, _>(|k| u64::from(k == s));
        write_code(&mut b, &only(1), 280);
        (0..4).for_each(|_| drop(write_code(&mut b, &only(0), 256)));
    }
    if use_green {
        b.put(1, 1);
        b.put(2, 2);
    }
    // No more transforms; the colour cache; one set of codes: green, red, blue, alpha, and distance, which is unused.
    b.put(0, 1);
    b.put(u32::from(cache.is_some()), 1);
    if cache.is_some() {
        b.put(Cache::BITS, 4);
        cache = Some(Cache::new());
    }
    b.put(0, 1);
    let green = write_code(&mut b, &greens, greens.len());
    let red = write_code(&mut b, &hist[0], 256);
    let blue = write_code(&mut b, &hist[2], 256);
    let opacity = write_code(&mut b, &hist[3], 256);
    write_code(&mut b, &[0; 256], 40);
    for p in &px {
        if let Some(slot) = cache.as_mut().and_then(|c| c.hit(*p)) {
            let g = green[Cache::FIRST + slot];
            b.put(g.0, g.1);
            continue;
        }
        let (g, r) = (green[usize::from(p[1])], red[usize::from(p[0])]);
        b.put(g.0 | r.0 << g.1, g.1 + r.1);
        let (u, a) = (blue[usize::from(p[2])], opacity[usize::from(p[3])]);
        b.put(u.0 | a.0 << u.1, u.1 + a.1);
    }
    let data = b.finish();
    let pad = data.len() % 2;
    let size = u32::try_from(data.len() + pad + 12).map_err(|_| "image too large for WebP".to_string())?;
    let mut out = Vec::with_capacity(data.len() + 21);
    out.extend(b"RIFF");
    out.extend(size.to_le_bytes());
    out.extend(b"WEBPVP8L");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    out.resize(out.len() + pad, 0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Another decoder reads back exactly what went in, whichever transform wins and however skewed the codes are.
    #[test]
    fn webp_round_trip() {
        let mut r = 5u32;
        let mut rnd = || {
            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            r >> 8
        };
        let mut images: Vec<(usize, Vec<[u8; 4]>)> = vec![
            (1, vec![[7, 8, 9, 10]]),
            (4, vec![[0, 0, 0, 255]; 16]),
            (64, (0..4096u32).map(|i| [i as u8, (i / 64) as u8, 0, 255]).collect()),
            (64, (0..4096u32).map(|i| [(i / 40) as u8, 0, (i / 40) as u8, 252 + (i % 4) as u8]).collect()),
        ];
        images.push((100, (0..10_000).map(|_| [rnd() as u8, rnd() as u8, 0, 255]).collect()));
        images.push((100, (0..10_000).map(|_| rnd()).map(|v| [v as u8, v as u8, v as u8, (v >> 9) as u8]).collect()));
        // Fibonacci-like frequencies give codes deeper than the 15 bits allowed.
        let (mut skewed, mut run, mut before) = (Vec::new(), 1usize, 1usize);
        for s in 0..24u8 {
            skewed.extend(std::iter::repeat_n([s, 0, s ^ 1, 255], run));
            (run, before) = (run + before, run);
        }
        skewed.resize(skewed.len().next_multiple_of(500), [0, 0, 0, 255]);
        images.push((500, skewed));
        // Colours that come back soon, which the cache is for.
        images.push((100, (0..10_000).map(|i| [(i / 7 % 50) as u8, (i / 7 * 31) as u8, 9, (i / 70) as u8]).collect()));
        for (w, px) in images {
            let bytes = encode(px.clone(), w).unwrap();
            let img = image::load_from_memory(&bytes).unwrap_or_else(|e| panic!("{w} wide: {e}")).into_rgba8();
            assert_eq!(img.width() as usize, w);
            assert!(img.as_raw() == px.as_flattened(), "{w} wide image differs");
        }
        assert!(encode(vec![[0; 4]; 5], 2).is_err());
    }
}
