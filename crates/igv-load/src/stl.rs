//! Fast path for binary STL: the file is read in blocks through short-lived memory maps and parsed in parallel
//! straight into the block-wise weld of [`crate::weld`], followed by crease-angle normals. This skips the
//! converter's single-threaded `f64` expansion (three `Vec3<f64>` per triangle plus validation) and any whole-file
//! copy, which dominate the load of big STLs.
//!
//! The converter semantics are kept: stored facet normals are ignored (the winding is authoritative), the frame is
//! unitless Z-up, and only files whose length matches their own triangle count exactly take this path. Anything
//! else (ASCII, truncated, odd headers, files that cannot be mapped) goes through the converter, which also
//! reports the errors.
//!
//! Mapping caveat: if another process truncates the file while it is being read, the read can fault. That is the
//! usual trade-off of `mmap` and acceptable for a viewer opening model files. Mapping beats `read` here (about 2x
//! on a warm cache: the page cache is not copied and 24 threads do not serialise on the kernel), and mapping each
//! block separately keeps the whole file out of the process working set.

use crate::weld;
use igv_scene::MeshData;
use rayon::prelude::*;
use std::io;
use std::path::Path;

const HEADER: usize = 80;
const RECORD: usize = 50;

/// A loaded binary STL.
pub(crate) struct StlMesh {
    pub mesh: MeshData,
    pub triangles: usize,
    pub unique_vertices: usize,
}

#[inline(always)]
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// `Ok(None)` when the file is not a binary-sized STL (the caller falls back to the converter).
pub(crate) fn load_binary(path: &Path, name: &str) -> io::Result<Option<StlMesh>> {
    let is_stl = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("stl"));
    if !is_stl {
        return Ok(None);
    }
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len < (HEADER + 4) as u64 {
        return Ok(None);
    }
    let mut head = [0u8; HEADER + 4];
    io::Read::read_exact(&mut &file, &mut head)?;
    let count = u64::from(u32::from_le_bytes([head[HEADER], head[HEADER + 1], head[HEADER + 2], head[HEADER + 3]]));
    if count == 0 || len != (HEADER + 4) as u64 + count * RECORD as u64 || count * 3 > u64::from(u32::MAX) {
        return Ok(None);
    }
    let tris = count as usize;
    let corners = tris * 3;
    // Probe that mapping works at all before committing to this path.
    // SAFETY: read-only mapping; see the module comment for the truncation caveat.
    if unsafe { memmap2::MmapOptions::new().offset(0).len(HEADER + 4).map(&file) }.is_err() {
        return Ok(None);
    }

    // Parallel parse + weld, block by block: the soup never exists as one array, and each block of the file is
    // mapped, parsed and unmapped on its own so the whole file never counts towards the working set.
    crate::tmark("stl: header ok");
    let welded = weld::weld_blocks(corners, |first, out| {
        let t0 = first / 3;
        let (off, nbytes) = (HEADER + 4 + t0 * RECORD, out.len() / 3 * RECORD);
        // SAFETY: read-only mapping; see the module comment for the truncation caveat.
        let map = unsafe { memmap2::MmapOptions::new().offset(off as u64).len(nbytes).map(&file)? };
        for (t, rec) in map.as_chunks::<RECORD>().0.iter().enumerate() {
            for k in 0..3 {
                let o = 12 + k * 12;
                out[3 * t + k] = [f32_at(rec, o), f32_at(rec, o + 4), f32_at(rec, o + 8)];
            }
        }
        drop(map);
        Ok(())
    })?;
    drop(file);
    crate::tmark("stl: read+weld");
    let weld::Welded { mut positions, mut indices } = welded;
    let unique = positions.len();

    // Geometry origin: f64 centre of the finite bounding box (every distinct position is in `positions`).
    let identity = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let (lo, hi) = positions
        .par_chunks(1 << 16)
        .map(|c| {
            c.iter().fold(identity, |(mut lo, mut hi), p| {
                for i in 0..3 {
                    if p[i].is_finite() {
                        lo[i] = lo[i].min(p[i]);
                        hi[i] = hi[i].max(p[i]);
                    }
                }
                (lo, hi)
            })
        })
        .reduce(
            || identity,
            |a, b| {
                let (mut lo, mut hi) = a;
                for i in 0..3 {
                    lo[i] = lo[i].min(b.0[i]);
                    hi[i] = hi[i].max(b.1[i]);
                }
                (lo, hi)
            },
        );
    let mut origin = [0.0f64; 3];
    for i in 0..3 {
        if lo[i] <= hi[i] {
            origin[i] = 0.5 * (f64::from(lo[i]) + f64::from(hi[i]));
        }
    }
    positions.par_iter_mut().for_each(|p| {
        let r = [
            (f64::from(p[0]) - origin[0]) as f32,
            (f64::from(p[1]) - origin[1]) as f32,
            (f64::from(p[2]) - origin[2]) as f32,
        ];
        *p = if r.iter().all(|x| x.is_finite()) { r } else { [0.0; 3] };
    });
    crate::tmark("stl: origin");

    // Sharp edges stay sharp, curved surfaces smooth.
    let normals = weld::crease_normals(&mut positions, &mut indices, weld::CREASE_DEGREES);
    crate::tmark("stl: normals");
    Ok(Some(StlMesh {
        mesh: MeshData {
            name: name.to_string(),
            origin,
            positions,
            normals: Some(normals),
            indices,
            ..Default::default()
        },
        triangles: tris,
        unique_vertices: unique,
    }))
}
