//! Parallel vertex welding and crease-angle normals.
//!
//! STL (and some other formats) store a triangle soup: every corner is its own vertex, so a closed solid carries
//! about six copies of each position. [`weld_blocks`] merges vertices with bit-identical positions in two stages
//! that keep memory traffic low (this is a bandwidth problem, not a compute problem): stage A deduplicates each
//! block of ~200K corners while it is hot in cache, stage B deduplicates the much smaller set of block-unique
//! positions with a radix-partitioned hash (buckets sized for L2, results flowing back to corner order through the
//! same sequential bucket streams). Survivors are numbered in first-occurrence order, so the output keeps the
//! locality of the source triangle order. The source streams through a callback, so a file never needs to exist as
//! one soup array.
//!
//! Welding alone would smooth a cube's edges (one vertex, one normal), so [`crease_normals`] follows it: per vertex
//! it groups the incident faces into smoothing groups (faces sharing an edge whose normals differ by no more than
//! the crease angle) and splits the vertex once per extra group. That keeps CAD edges sharp and curved surfaces
//! smooth, which is what VTK's `vtkPolyDataNormals` (feature angle 30) gives F3D.

use rayon::prelude::*;

/// Below this many items everything runs on the calling thread.
pub(crate) const PAR_MIN: usize = 1 << 17;

/// Default crease angle in degrees (VTK's default feature angle).
pub(crate) const CREASE_DEGREES: f32 = 30.0;

/// Raw pointer that may be shared across threads; every use writes disjoint elements.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

fn each_chunk_mut<T: Send, F: Fn(usize, &mut [T]) + Sync + Send>(data: &mut [T], chunk: usize, parallel: bool, f: F) {
    if parallel {
        data.par_chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
    } else {
        data.chunks_mut(chunk).enumerate().for_each(|(i, c)| f(i, c));
    }
}

#[inline(always)]
fn fold_mul(a: u64, b: u64) -> u64 {
    let r = u128::from(a) * u128::from(b);
    (r as u64) ^ ((r >> 64) as u64)
}

#[inline(always)]
fn hash3(k: [u32; 3]) -> u64 {
    let a = u64::from(k[0]) | (u64::from(k[1]) << 32);
    let h = fold_mul(a ^ 0x243f_6a88_85a3_08d3, u64::from(k[2]) ^ 0x1319_8a2e_0370_7344);
    fold_mul(h ^ 0xa409_3822_299f_31d0, 0x9e37_79b9_7f4a_7c15)
}

/// Equality key of a position: its bit pattern, with `-0.0` folded onto `+0.0`.
#[inline(always)]
pub(crate) fn key_of(p: [f32; 3]) -> [u32; 3] {
    p.map(|x| if x == 0.0 { 0 } else { x.to_bits() })
}

/// Corners grouped by unique vertex (the adjacency that normal generation needs).
pub(crate) struct Groups {
    /// Corner ids, contiguous per vertex and ascending within a vertex.
    pub list: Vec<u32>,
    /// Per vertex: offset of its corners in `list`.
    pub start: Vec<u32>,
    /// Per vertex: number of corners.
    pub len: Vec<u32>,
}

/// Result of [`weld_blocks`].
pub(crate) struct Welded {
    /// One entry per input corner: the id of its unique vertex.
    pub indices: Vec<u32>,
    /// Unique vertices in order of first occurrence, exactly as the source produced them.
    pub positions: Vec<[f32; 3]>,
}

#[derive(Clone, Copy)]
struct Slot {
    key: [u32; 3],
    local: u32,
}
const EMPTY: u32 = u32::MAX;

/// Corners per stage-A block: a multiple of 3 (whole triangles), small enough to stay in L2 while it is deduplicated.
const BLOCK: usize = 3 * (1 << 16);
const BLOCK_TABLE: usize = 1 << 17;

fn empty_table(cap: usize) -> Vec<Slot> {
    vec![Slot { key: [0; 3], local: EMPTY }; cap]
}

/// Insert-or-find in an open-addressing table that doubles when half full. Returns `(value, inserted)`.
#[inline(always)]
fn table_get_or_insert(
    table: &mut Vec<Slot>,
    mask: &mut usize,
    count: &mut usize,
    k: [u32; 3],
    value: u32,
) -> (u32, bool) {
    let mut s = (hash3(k) as usize) & *mask;
    loop {
        let t = table[s];
        if t.local == EMPTY {
            table[s] = Slot { key: k, local: value };
            *count += 1;
            if *count * 2 > table.len() {
                let cap = table.len() * 2;
                *mask = cap - 1;
                let old = std::mem::replace(table, empty_table(cap));
                for sl in old.into_iter().filter(|sl| sl.local != EMPTY) {
                    let mut j = (hash3(sl.key) as usize) & *mask;
                    while table[j].local != EMPTY {
                        j = (j + 1) & *mask;
                    }
                    table[j] = sl;
                }
            }
            return (value, true);
        }
        if t.key == k {
            return (t.local, false);
        }
        s = (s + 1) & *mask;
    }
}

/// Deduplicate one block in cache. Writes block-local ids to `out`, returns the local unique positions in order.
///
/// The table holds only `u32` indices into the unique list (keys are compared through it), so for a typical block
/// (tens of thousands of uniques) table + uniques stay well inside L2.
fn dedupe_block(buf: &[[f32; 3]], table: &mut Vec<u32>, out: &mut [u32]) -> Vec<[f32; 3]> {
    if table.len() != BLOCK_TABLE {
        *table = vec![EMPTY; BLOCK_TABLE];
    } else {
        table.fill(EMPTY);
    }
    let mut mask = table.len() - 1;
    let mut uniq: Vec<[f32; 3]> = Vec::with_capacity(buf.len() / 4 + 16);
    for (i, p) in buf.iter().enumerate() {
        let k = key_of(*p);
        let mut s = (hash3(k) as usize) & mask;
        let local = loop {
            let t = table[s];
            if t == EMPTY {
                let l = uniq.len() as u32;
                table[s] = l;
                uniq.push(*p);
                if uniq.len() * 2 > table.len() {
                    let cap = table.len() * 2;
                    mask = cap - 1;
                    table.clear();
                    table.resize(cap, EMPTY);
                    for (j, u) in uniq.iter().enumerate() {
                        let mut h = (hash3(key_of(*u)) as usize) & mask;
                        while table[h] != EMPTY {
                            h = (h + 1) & mask;
                        }
                        table[h] = j as u32;
                    }
                }
                break l;
            }
            if key_of(uniq[t as usize]) == k {
                break t;
            }
            s = (s + 1) & mask;
        };
        out[i] = local;
    }
    uniq
}

/// Global deduplication of `items` (the stage-B input): returns, per item, its unique id (first-occurrence order)
/// and the unique positions.
///
/// Items are radix-partitioned by hash together with their keys, so each bucket is deduplicated from contiguous
/// memory with a table that fits in L2, and results flow back to item order through the same bucket streams:
/// nothing in the hot loops is a random access to a large array.
fn dedupe_items(items: &[[f32; 3]]) -> (Vec<u32>, Vec<[f32; 3]>) {
    let n = items.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let parallel = n >= PAR_MIN;
    // Buckets of roughly 8-16K items: the (2x oversized, 16 B per slot) table then fits in L2.
    let kbits: u32 = if parallel { (usize::BITS - 1 - n.leading_zeros()).saturating_sub(13).clamp(1, 10) } else { 0 };
    let nb = 1usize << kbits;
    let bucket_of = |h: u64| -> usize { if kbits == 0 { 0 } else { (h >> (64 - kbits)) as usize } };
    const CH: usize = 1 << 16;
    let nchunks = n.div_ceil(CH);

    // 1. Histogram of items per (chunk, bucket).
    let mut offs = vec![0u32; nchunks * nb];
    each_chunk_mut(&mut offs, nb, parallel, |ch, row| {
        for c in ch * CH..((ch + 1) * CH).min(n) {
            row[bucket_of(hash3(key_of(items[c])))] += 1;
        }
    });
    // 2. Bucket-major exclusive prefix sums, so each bucket is contiguous and each chunk's slice within it ordered.
    let mut starts = vec![0usize; nb + 1];
    let mut run = 0u32;
    for b in 0..nb {
        starts[b] = run as usize;
        for ch in 0..nchunks {
            let slot = &mut offs[ch * nb + b];
            let cnt = *slot;
            *slot = run;
            run += cnt;
        }
    }
    starts[nb] = n;
    let offs0 = offs.clone();
    // 3. Scatter (item id, key) into bucket order (ascending item id within a bucket).
    let mut ord = vec![[0u32; 4]; n];
    {
        let op = SendPtr(ord.as_mut_ptr());
        each_chunk_mut(&mut offs, nb, parallel, |ch, row| {
            #[allow(clippy::needless_range_loop)] // index also addresses raw-pointer outputs
            for c in ch * CH..((ch + 1) * CH).min(n) {
                let k = key_of(items[c]);
                let b = bucket_of(hash3(k));
                // SAFETY: `row[b]` ranges are disjoint across chunks and buckets by construction of the prefix sums.
                unsafe { *op.get().add(row[b] as usize) = [c as u32, k[0], k[1], k[2]] };
                row[b] += 1;
            }
        });
    }
    drop(offs);
    crate::tmark("  B: scatter");
    // 4. Deduplicate every bucket independently; `res[i]` is the first item id with the key of `ord[i]`.
    let mut res = vec![0u32; n];
    {
        let rp = SendPtr(res.as_mut_ptr());
        let (ord, starts) = (&ord, &starts);
        let process = |b: usize| {
            let (s0, s1) = (starts[b], starts[b + 1]);
            if s0 == s1 {
                return;
            }
            let cap = ((s1 - s0) * 2).next_power_of_two().clamp(16, 1 << 20);
            let mut mask = cap - 1;
            let mut table = empty_table(cap);
            let mut count = 0usize;
            for (i, e) in ord[s0..s1].iter().enumerate() {
                let (r, _) = table_get_or_insert(&mut table, &mut mask, &mut count, [e[1], e[2], e[3]], e[0]);
                // SAFETY: each bucket writes its own range of `res`.
                unsafe { *rp.get().add(s0 + i) = r };
            }
        };
        if parallel {
            (0..nb).into_par_iter().for_each(process);
        } else {
            (0..nb).for_each(process);
        }
    }
    drop(ord);
    crate::tmark("  B: buckets");
    // 5. Back to item order through the bucket streams: `rep[c]` = first item with the same position.
    let mut rep = vec![0u32; n];
    {
        let (res, offs0) = (&res, &offs0);
        each_chunk_mut(&mut rep, CH, parallel, |ch, out| {
            let mut cur = offs0[ch * nb..(ch + 1) * nb].to_vec();
            for (i, slot) in out.iter_mut().enumerate() {
                let b = bucket_of(hash3(key_of(items[ch * CH + i])));
                *slot = res[cur[b] as usize];
                cur[b] += 1;
            }
        });
    }
    drop(res);
    // 6. Rank structure over "is first occurrence" bits: id(first item) = number of first items before it.
    let nw = n.div_ceil(64);
    let mut words = vec![0u64; nw];
    {
        let idx = &rep;
        each_chunk_mut(&mut words, 4096, parallel, |ch, ws| {
            for (wi, w) in ws.iter_mut().enumerate() {
                let base = (ch * 4096 + wi) * 64;
                let mut bits = 0u64;
                for i in 0..64.min(n - base) {
                    if idx[base + i] as usize == base + i {
                        bits |= 1 << i;
                    }
                }
                *w = bits;
            }
        });
    }
    let mut pref = vec![0u32; nw];
    let mut run = 0u32;
    for (p, w) in pref.iter_mut().zip(&words) {
        *p = run;
        run += w.count_ones();
    }
    let unique = run as usize;
    // 7. Renumber in place and emit the unique positions.
    let mut positions = vec![[0.0f32; 3]; unique];
    {
        let pp = SendPtr(positions.as_mut_ptr());
        let (words, pref) = (&words, &pref);
        each_chunk_mut(&mut rep, CH, parallel, |ch, idx| {
            for (i, slot) in idx.iter_mut().enumerate() {
                let c = ch * CH + i;
                let r = *slot as usize;
                let id = pref[r >> 6] + (words[r >> 6] & ((1u64 << (r & 63)) - 1)).count_ones();
                *slot = id;
                if r == c {
                    // SAFETY: ids of first occurrences are unique.
                    unsafe { *pp.get().add(id as usize) = items[c] };
                }
            }
        });
    }
    (rep, positions)
}

/// Weld a corner stream of length `n` (bit-identical positions merge; `-0.0` equals `0.0`).
///
/// `fill(first, out)` must write corners `first..first + out.len()` and may be called concurrently, so sources
/// (files, slices) never need to exist as one big array. Two stages keep memory traffic low:
/// A) each block of corners is deduplicated while it is hot in cache; B) the (much smaller) set of block-unique
/// positions is deduplicated globally with a radix-partitioned hash. Vertex ids follow first occurrence.
pub(crate) fn weld_blocks<F>(n: usize, fill: F) -> std::io::Result<Welded>
where
    F: Fn(usize, &mut [[f32; 3]]) -> std::io::Result<()> + Sync,
{
    assert!(n <= u32::MAX as usize, "too many vertices to weld");
    let parallel = n >= PAR_MIN;
    let mut indices = vec![0u32; n];
    // Stage A.
    struct Scratch {
        buf: Vec<[f32; 3]>,
        table: Vec<u32>,
    }
    let new_scratch = || Scratch { buf: vec![[0.0; 3]; BLOCK.min(n.max(1))], table: vec![EMPTY; BLOCK_TABLE] };
    let stage_a = |sc: &mut Scratch, (bi, out): (usize, &mut [u32])| -> std::io::Result<Vec<[f32; 3]>> {
        let buf = &mut sc.buf[..out.len()];
        fill(bi * BLOCK, buf)?;
        Ok(dedupe_block(buf, &mut sc.table, out))
    };
    let blocks: Vec<Vec<[f32; 3]>> = if parallel {
        indices.par_chunks_mut(BLOCK).enumerate().map_init(new_scratch, stage_a).collect::<std::io::Result<_>>()?
    } else {
        let mut sc = new_scratch();
        indices.chunks_mut(BLOCK).enumerate().map(|c| stage_a(&mut sc, c)).collect::<std::io::Result<_>>()?
    };
    crate::tmark("weld: block-local dedupe");
    // Stage B.
    let mut ubase = Vec::with_capacity(blocks.len());
    let mut total = 0usize;
    for b in &blocks {
        ubase.push(total as u32);
        total += b.len();
    }
    let mut items = vec![[0.0f32; 3]; total];
    {
        let ip = SendPtr(items.as_mut_ptr());
        let ubase = &ubase;
        let copy = |(bi, b): (usize, &Vec<[f32; 3]>)| {
            // SAFETY: blocks own disjoint ranges of `items`.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), ip.get().add(ubase[bi] as usize), b.len()) };
        };
        if parallel {
            blocks.par_iter().enumerate().for_each(copy);
        } else {
            blocks.iter().enumerate().for_each(copy);
        }
    }
    if parallel {
        blocks.into_par_iter().for_each(drop);
    } else {
        drop(blocks);
    }
    crate::tmark(&format!("weld: stage B items {}", items.len()));
    let (gid, positions) = dedupe_items(&items);
    drop(items);
    crate::tmark("weld: global dedupe");
    // Map block-local ids to global ids (block-local ids are contiguous in `gid`, so this stays cache friendly).
    let gid = &gid;
    let ubase = &ubase;
    each_chunk_mut(&mut indices, BLOCK, parallel, |bi, out| {
        let base = ubase[bi] as usize;
        for v in out.iter_mut() {
            *v = gid[base + *v as usize];
        }
    });
    crate::tmark("weld: remap");
    Ok(Welded { indices, positions })
}

/// Weld an in-memory soup.
pub(crate) fn weld(soup: &[[f32; 3]]) -> Welded {
    weld_blocks(soup.len(), |first, out| {
        out.copy_from_slice(&soup[first..first + out.len()]);
        Ok(())
    })
    .expect("in-memory fill cannot fail")
}

/// Group corners by vertex: partition by vertex-id range (so each range's counting sort stays in cache), then
/// count and sort within each range. The scatter carries each corner's in-range vertex number alongside the
/// corner id, so nothing in the sort phase is a random access. Ids follow first occurrence, so corners of nearby
/// triangles hit few ranges.
pub(crate) fn group_corners(indices: &[u32], nverts: usize) -> Groups {
    let nc = indices.len();
    let parallel = nc >= PAR_MIN;
    const SHIFT: u32 = 13; // 8192 vertices (~50K corners) per range
    let nr = (nverts >> SHIFT) + 1;
    const CH: usize = 1 << 16;
    let nchunks = nc.div_ceil(CH).max(1);
    let mut offs = vec![0u32; nchunks * nr];
    each_chunk_mut(&mut offs, nr, parallel, |ch, row| {
        for &v in &indices[ch * CH..((ch + 1) * CH).min(nc)] {
            row[(v >> SHIFT) as usize] += 1;
        }
    });
    let mut starts = vec![0usize; nr + 1];
    let mut run = 0u32;
    for r in 0..nr {
        starts[r] = run as usize;
        for ch in 0..nchunks {
            let slot = &mut offs[ch * nr + r];
            let cnt = *slot;
            *slot = run;
            run += cnt;
        }
    }
    starts[nr] = nc;
    let mut list = vec![0u32; nc];
    let mut local = vec![0u16; nc];
    {
        let (lp, vp) = (SendPtr(list.as_mut_ptr()), SendPtr(local.as_mut_ptr()));
        each_chunk_mut(&mut offs, nr, parallel, |ch, row| {
            #[allow(clippy::needless_range_loop)] // index also addresses raw-pointer outputs
            for c in ch * CH..((ch + 1) * CH).min(nc) {
                let v = indices[c];
                let r = (v >> SHIFT) as usize;
                // SAFETY: disjoint ranges by construction of the prefix sums.
                unsafe {
                    *lp.get().add(row[r] as usize) = c as u32;
                    *vp.get().add(row[r] as usize) = (v & ((1 << SHIFT) - 1)) as u16;
                }
                row[r] += 1;
            }
        });
    }
    drop(offs);
    let mut vstart = vec![0u32; nverts];
    let mut vlen = vec![0u32; nverts];
    {
        let (lp, sp, np) = (SendPtr(list.as_mut_ptr()), SendPtr(vstart.as_mut_ptr()), SendPtr(vlen.as_mut_ptr()));
        let (starts, local) = (&starts, &local);
        let process = |r: usize| {
            let (s0, s1) = (starts[r], starts[r + 1]);
            let v0 = r << SHIFT;
            let nv = (nverts - v0).min(1 << SHIFT);
            let lv = &local[s0..s1];
            let mut counts = vec![0u32; 1 << SHIFT];
            for &v in lv {
                counts[v as usize] += 1;
            }
            let mut cur = vec![0u32; 1 << SHIFT];
            let mut acc = s0 as u32;
            for v in 0..nv {
                cur[v] = acc;
                // SAFETY: ranges of the per-vertex arrays are disjoint between tasks.
                unsafe {
                    *sp.get().add(v0 + v) = acc;
                    *np.get().add(v0 + v) = counts[v];
                }
                acc += counts[v];
            }
            // SAFETY: ranges of `list` are disjoint between tasks.
            let cs: &mut [u32] = unsafe { std::slice::from_raw_parts_mut(lp.get().add(s0), s1 - s0) };
            let tmp: Vec<u32> = cs.to_vec();
            for (i, c) in tmp.into_iter().enumerate() {
                let v = lv[i] as usize;
                cs[cur[v] as usize - s0] = c;
                cur[v] += 1;
            }
        };
        if parallel {
            (0..nr).into_par_iter().for_each(process);
        } else {
            (0..nr).for_each(process);
        }
    }
    Groups { list, start: vstart, len: vlen }
}

/// Extra vertices produced by splitting one chunk of vertices at creases.
#[derive(Default)]
struct Splits {
    /// Source vertex of each split.
    vertex: Vec<u32>,
    normal: Vec<[f32; 3]>,
    /// `corner_off[i]..corner_off[i+1]` indexes `corners` for split `i` (starts with a leading 0).
    corner_off: Vec<u32>,
    corners: Vec<u32>,
}

#[inline(always)]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn normalized(n: [f32; 3]) -> [f32; 3] {
    let l = dot(n, n).sqrt();
    if l > 0.0 && l.is_finite() { [n[0] / l, n[1] / l, n[2] / l] } else { [0.0, 0.0, 1.0] }
}

fn find(parent: &mut [u8; 64], mut x: usize) -> usize {
    while parent[x] as usize != x {
        parent[x] = parent[parent[x] as usize];
        x = parent[x] as usize;
    }
    x
}

/// Vertex normals with sharp edges: faces around a vertex that are connected through edges whose adjacent face
/// normals differ by at most `crease_deg` share one (area-weighted) normal; other groups get a duplicated vertex.
///
/// `indices` is rewritten for split corners and
/// `positions` is extended with the duplicates. Returns one normal per (final) vertex. Indices must be in range and
/// a multiple of three long.
pub(crate) fn crease_normals(positions: &mut Vec<[f32; 3]>, indices: &mut [u32], crease_deg: f32) -> Vec<[f32; 3]> {
    let v = positions.len();
    let nc = indices.len() / 3 * 3;
    let nf = nc / 3;
    let parallel = nc >= PAR_MIN;
    let thr = crease_deg.to_radians().cos() - 1e-4;
    if v == 0 || nf == 0 {
        return vec![[0.0, 0.0, 1.0]; v];
    }
    // Raw (area-weighted) face normal, recomputed per use: cheaper than a 12 B/face array at 20M faces.
    let pos_ro = &positions[..];
    let idx_ro = &indices[..nc];
    let face_normal = |f: usize| -> [f32; 3] {
        let (a, b, c) =
            (pos_ro[idx_ro[3 * f] as usize], pos_ro[idx_ro[3 * f + 1] as usize], pos_ro[idx_ro[3 * f + 2] as usize]);
        let (e1, e2) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        if n.iter().all(|x| x.is_finite()) { n } else { [0.0; 3] }
    };
    let groups = group_corners(&indices[..nc], v);
    crate::tmark("normals: adjacency");

    // Per-vertex smoothing groups.
    let mut normals = vec![[0.0f32, 0.0, 1.0]; v];
    let np = SendPtr(normals.as_mut_ptr());
    const VCH: usize = 2048;
    let nvchunks = v.div_ceil(VCH);
    let (gstart, glen, glist) = (&groups.start, &groups.len, &groups.list);
    let process = |ch: usize| -> Splits {
        let mut sp = Splits::default();
        for vtx in ch * VCH..((ch + 1) * VCH).min(v) {
            let s = gstart[vtx] as usize;
            let l: &[u32] = &glist[s..s + glen[vtx] as usize];
            let d = l.len();
            if d == 0 {
                continue; // unreferenced vertex keeps the default normal
            }
            if d > 64 {
                // Pathological fan (cone apex, pinched pole): smooth everything.
                let mut sum = [0.0f32; 3];
                for &c in l {
                    let n = face_normal(c as usize / 3);
                    sum = [sum[0] + n[0], sum[1] + n[1], sum[2] + n[2]];
                }
                // SAFETY: each vertex is written by exactly one chunk.
                unsafe { *np.get().add(vtx) = normalized(sum) };
                continue;
            }
            let mut nraw = [[0.0f32; 3]; 64];
            let mut unit = [[0.0f32; 3]; 64];
            let mut ok = [false; 64];
            let mut other = [[0u32; 2]; 64];
            for (j, &c) in l.iter().enumerate() {
                let f = c as usize / 3;
                let n = face_normal(f);
                nraw[j] = n;
                let len = dot(n, n).sqrt();
                if len > 0.0 {
                    unit[j] = [n[0] / len, n[1] / len, n[2] / len];
                    ok[j] = true;
                }
                let k = c as usize % 3;
                other[j] = [idx_ro[3 * f + (k + 1) % 3], idx_ro[3 * f + (k + 2) % 3]];
            }
            let mut parent = [0u8; 64];
            for (i, p) in parent.iter_mut().enumerate() {
                *p = i as u8;
            }
            for i in 0..d {
                if !ok[i] {
                    continue;
                }
                for j in i + 1..d {
                    if !ok[j] {
                        continue;
                    }
                    let shares = other[i][0] == other[j][0]
                        || other[i][0] == other[j][1]
                        || other[i][1] == other[j][0]
                        || other[i][1] == other[j][1];
                    if shares && dot(unit[i], unit[j]) >= thr {
                        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                        if a != b {
                            parent[a.max(b)] = a.min(b) as u8;
                        }
                    }
                }
            }
            // Group ids in order of first corner; degenerate faces join group 0.
            let mut gid = [0u8; 64];
            let mut root_gid = [255u8; 64];
            let mut ng = 0usize;
            for i in 0..d {
                if !ok[i] {
                    continue;
                }
                let r = find(&mut parent, i);
                if root_gid[r] == 255 {
                    root_gid[r] = ng as u8;
                    ng += 1;
                }
                gid[i] = root_gid[r];
            }
            let ng = ng.max(1);
            let mut sums = [[0.0f32; 3]; 64];
            for i in 0..d {
                let g = gid[i] as usize;
                sums[g] = [sums[g][0] + nraw[i][0], sums[g][1] + nraw[i][1], sums[g][2] + nraw[i][2]];
            }
            // SAFETY: each vertex is written by exactly one chunk.
            unsafe { *np.get().add(vtx) = normalized(sums[0]) };
            #[allow(clippy::needless_range_loop)] // index also addresses raw-pointer outputs
            for g in 1..ng {
                sp.vertex.push(vtx as u32);
                sp.normal.push(normalized(sums[g]));
                if sp.corner_off.is_empty() {
                    sp.corner_off.push(0);
                }
                for i in 0..d {
                    if gid[i] as usize == g {
                        sp.corners.push(l[i]);
                    }
                }
                sp.corner_off.push(sp.corners.len() as u32);
            }
        }
        sp
    };
    let splits: Vec<Splits> = if parallel {
        (0..nvchunks).into_par_iter().map(process).collect()
    } else {
        (0..nvchunks).map(process).collect()
    };
    drop(groups);
    crate::tmark("normals: groups");

    // Apply the splits: duplicate vertices and repoint their corners.
    let extra: usize = splits.iter().map(|s| s.vertex.len()).sum();
    if extra > 0 {
        positions.reserve_exact(extra);
        normals.reserve_exact(extra);
        for sp in &splits {
            for (i, &src) in sp.vertex.iter().enumerate() {
                let new = positions.len() as u32;
                positions.push(positions[src as usize]);
                normals.push(sp.normal[i]);
                for &c in &sp.corners[sp.corner_off[i] as usize..sp.corner_off[i + 1] as usize] {
                    indices[c as usize] = new;
                }
            }
        }
    }
    normals
}
