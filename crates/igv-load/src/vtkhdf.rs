//! Pure-Rust HDF5 + VTKHDF (`.vtkhdf`) reader.
//!
//! Implements a bounded HDF5 reader (Superblock v0/v2/v3, Object Header v1 & v2 `OHDR`/`OCHK`,
//! v1 Symbol Table `TREE`/`SNOD`/`HEAP`, v2 Compact Links, compact/contiguous/chunked v1 B-tree
//! datasets, and deflate/shuffle/fletcher32 filter pipelines) and maps all VTKHDF dataset types into
//! [`igv_scene::Scene`]:
//! - `PolyData` (polygons, triangle strips, lines, vertices, `PointData`/`CellData`, plus `Steps`
//!   multi-timestep morph animations)
//! - `UnstructuredGrid` (3D hex/tet/wedge/pyramid boundary shell + `VolumeMesh`, 2D cells, fields)
//! - `ImageData` (regular 3D `ImageVolume` + outer shell)
//! - `OverlappingAMR` (multi-level AMR boxes with `PointData` & `CellData`)
//! - `PartitionedDataSetCollection` / `MultiBlockDataSet` (multi-block recursive merge)

use crate::vol_common::{MAX_RAW_BYTES, MAX_VOXELS, build_volume_scene};
use flate2::read::ZlibDecoder;
use glam::DMat4;
use igv_scene::{
    Aabb, AnimationChannel, AnimationClip, ChannelPath, Geometry, Instance, Interpolation, LoadError, MeshData,
    MorphBinding, MorphTarget, PbrMaterial, PointData, ScalarArray, ScalarLocation, Scene, SceneNode, VolumeMesh,
};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
const UNDEF_ADDR: u64 = u64::MAX;
const MAX_TREE_DEPTH: usize = 64;
const MAX_CHUNKS: usize = 200_000;
const MAX_MORPH_STEPS: usize = 120;

/// True when `path` has the `.vtkhdf` extension.
pub(crate) fn is_vtkhdf_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vtkhdf"))
}

/// True when `hint` names the VTKHDF format (`vtkhdf`, `hdf`).
pub(crate) fn is_vtkhdf_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("vtkhdf") || h.eq_ignore_ascii_case("hdf")
}

/// True when `bytes` begins with the 8-byte HDF5 signature.
pub(crate) fn looks_like_hdf5(bytes: &[u8]) -> bool {
    bytes.len() >= 48 && &bytes[0..8] == HDF5_MAGIC
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust HDF5 reader
// ---------------------------------------------------------------------------

struct Hdf5<'a> {
    buf: &'a [u8],
    off_sz: usize,
    len_sz: usize,
    root_obj: u64,
}

#[derive(Debug, Clone)]
enum H5Type {
    Int { size: usize, signed: bool, big_endian: bool },
    Float { size: usize, big_endian: bool },
    FixedStr { size: usize },
    Other { size: usize },
}

impl H5Type {
    fn elem_size(&self) -> usize {
        match *self {
            Self::Int { size, .. } | Self::Float { size, .. } | Self::FixedStr { size } | Self::Other { size } => size,
        }
    }
}

#[derive(Debug, Clone)]
enum H5Layout {
    Compact(Vec<u8>),
    Contiguous { addr: u64, size: u64 },
    ChunkedV1 { btree_addr: u64, chunk_dims: Vec<u32> },
    SingleChunk { addr: u64, size: u64, filter_mask: u32, chunk_dims: Vec<u32> },
}

#[derive(Debug, Clone)]
struct H5Filter {
    id: u16,
    client_data: Vec<u32>,
}

#[derive(Debug, Clone)]
struct H5Attr {
    name: String,
    dtype: H5Type,
    raw: Vec<u8>,
}

impl H5Attr {
    fn as_string(&self) -> Option<String> {
        match self.dtype {
            H5Type::FixedStr { .. } => {
                let trimmed = self.raw.split(|&b| b == 0).next().unwrap_or(&self.raw);
                Some(String::from_utf8_lossy(trimmed).trim().to_string())
            }
            _ => None,
        }
    }

    fn as_f64_vec(&self) -> Vec<f64> {
        decode_numeric_f64(&self.raw, &self.dtype)
    }

    fn as_i64_vec(&self) -> Vec<i64> {
        decode_numeric_i64(&self.raw, &self.dtype)
    }
}

#[derive(Debug, Clone)]
struct H5Dataset {
    dtype: H5Type,
    dims: Vec<u64>,
    layout: H5Layout,
    filters: Vec<H5Filter>,
}

impl<'a> Hdf5<'a> {
    fn open(buf: &'a [u8]) -> Result<Self, LoadError> {
        if !looks_like_hdf5(buf) {
            return Err(LoadError::Parse("not an HDF5 file (missing HDF5 signature)".into()));
        }
        let sb_ver = buf[8];
        match sb_ver {
            0 | 1 => {
                let off_sz = buf[13] as usize;
                let len_sz = buf[14] as usize;
                if off_sz != 8 && off_sz != 4 {
                    return Err(LoadError::Parse(format!("unsupported HDF5 offset size {off_sz}")));
                }
                // Superblock v0: base(24), free(32), eof(40), driver(48), root sym entry at 56 (for 8-byte offsets).
                let sym_off = if sb_ver == 0 { 24 + 4 * off_sz } else { 28 + 4 * off_sz };
                let root_obj = read_uint(buf, sym_off + off_sz, off_sz)?;
                Ok(Self { buf, off_sz, len_sz, root_obj })
            }
            2 | 3 => {
                let off_sz = buf[9] as usize;
                let len_sz = buf[10] as usize;
                if off_sz != 8 && off_sz != 4 {
                    return Err(LoadError::Parse(format!("unsupported HDF5 offset size {off_sz}")));
                }
                // v2/v3: flags(11), base(12), ext(12+off), eof(12+2*off), root_ohdr(12+3*off)
                let root_obj = read_uint(buf, 12 + 3 * off_sz, off_sz)?;
                Ok(Self { buf, off_sz, len_sz, root_obj })
            }
            v => Err(LoadError::Parse(format!("unsupported HDF5 superblock version {v}"))),
        }
    }

    fn read_off(&self, pos: usize) -> Result<u64, LoadError> {
        let v = read_uint(self.buf, pos, self.off_sz)?;
        if (self.off_sz == 4 && v == u32::MAX as u64) || v == u64::MAX { Ok(UNDEF_ADDR) } else { Ok(v) }
    }

    fn read_len(&self, pos: usize) -> Result<u64, LoadError> {
        read_uint(self.buf, pos, self.len_sz)
    }

    fn read_cstr(&self, pos: usize) -> Result<String, LoadError> {
        if pos >= self.buf.len() {
            return Err(LoadError::Parse("HDF5 string offset out of bounds".into()));
        }
        let max_end = (pos + 4096).min(self.buf.len());
        let rel = self.buf[pos..max_end].iter().position(|&b| b == 0).unwrap_or(max_end - pos);
        Ok(String::from_utf8_lossy(&self.buf[pos..pos + rel]).into_owned())
    }

    fn read_messages(&self, addr: u64) -> Result<Vec<(u16, &'a [u8])>, LoadError> {
        if addr == UNDEF_ADDR {
            return Err(LoadError::Parse("HDF5 undefined object address".into()));
        }
        let a = usize::try_from(addr).map_err(|_| LoadError::Parse("HDF5 object address overflow".into()))?;
        if a.checked_add(16).is_none_or(|e| e > self.buf.len()) {
            return Err(LoadError::Parse("HDF5 object header out of bounds".into()));
        }
        let mut msgs = Vec::new();
        if &self.buf[a..a + 4] == b"OHDR" {
            self.read_ohdr_v2(a, &mut msgs, 0)?;
        } else if self.buf[a] == 1 {
            let hdr_sz = read_u32(self.buf, a + 8)? as usize;
            let start = a + 16;
            let end = start
                .checked_add(hdr_sz)
                .filter(|&e| e <= self.buf.len())
                .ok_or_else(|| LoadError::Parse("HDF5 v1 object header out of bounds".into()))?;
            self.read_v1_chunk(start, end, &mut msgs, 0)?;
        } else {
            return Err(LoadError::Parse(format!("unknown HDF5 object header at {addr}")));
        }
        Ok(msgs)
    }

    fn read_v1_chunk(
        &self,
        mut p: usize,
        end: usize,
        msgs: &mut Vec<(u16, &'a [u8])>,
        depth: usize,
    ) -> Result<(), LoadError> {
        if depth > MAX_TREE_DEPTH {
            return Err(LoadError::Parse("HDF5 continuation depth exceeded".into()));
        }
        while p + 8 <= end {
            let mtype = read_u16(self.buf, p)?;
            let msz = read_u16(self.buf, p + 2)? as usize;
            let data_start = p + 8;
            let data_end = data_start
                .checked_add(msz)
                .filter(|&e| e <= end)
                .ok_or_else(|| LoadError::Parse("HDF5 v1 message truncated".into()))?;
            let data = &self.buf[data_start..data_end];
            p = data_end;
            if mtype == 0x0010 && data.len() >= self.off_sz + self.len_sz {
                let coff = read_uint(data, 0, self.off_sz)? as usize;
                let clen = read_uint(data, self.off_sz, self.len_sz)? as usize;
                if let Some(cend) = coff.checked_add(clen).filter(|&e| e <= self.buf.len()) {
                    self.read_v1_chunk(coff, cend, msgs, depth + 1)?;
                }
            } else if mtype != 0 {
                msgs.push((mtype, data));
            }
        }
        Ok(())
    }

    fn read_ohdr_v2(&self, addr: usize, msgs: &mut Vec<(u16, &'a [u8])>, depth: usize) -> Result<(), LoadError> {
        if depth > MAX_TREE_DEPTH || addr + 6 > self.buf.len() {
            return Err(LoadError::Parse("HDF5 v2 object header truncated".into()));
        }
        let flags = self.buf[addr + 5];
        let mut p = addr + 6;
        if (flags & 0x20) != 0 {
            p += 16; // access/mod/change/birth timestamps
        }
        if (flags & 0x10) != 0 {
            p += 4; // max compact / min dense
        }
        let csz_len = 1usize << (flags & 0x3);
        let chunk0_sz = read_uint(self.buf, p, csz_len)? as usize;
        p += csz_len;
        let end = p
            .checked_add(chunk0_sz)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| LoadError::Parse("HDF5 v2 object header chunk0 out of bounds".into()))?;
        let has_order = (flags & 0x04) != 0;
        self.read_v2_chunk(p, end, has_order, msgs, depth)
    }

    fn read_v2_chunk(
        &self,
        mut p: usize,
        end: usize,
        has_order: bool,
        msgs: &mut Vec<(u16, &'a [u8])>,
        depth: usize,
    ) -> Result<(), LoadError> {
        if depth > MAX_TREE_DEPTH {
            return Err(LoadError::Parse("HDF5 v2 continuation depth exceeded".into()));
        }
        let limit = end.saturating_sub(4); // trailing Jenkins checksum
        while p + 4 <= limit {
            let mtype = self.buf[p] as u16;
            let msz = read_u16(self.buf, p + 1)? as usize;
            p += 4;
            if has_order {
                p += 2;
            }
            let data_end = p
                .checked_add(msz)
                .filter(|&e| e <= limit)
                .ok_or_else(|| LoadError::Parse("HDF5 v2 message truncated".into()))?;
            let data = &self.buf[p..data_end];
            p = data_end;
            if mtype == 0x0010 && data.len() >= self.off_sz + self.len_sz {
                let coff = read_uint(data, 0, self.off_sz)? as usize;
                let clen = read_uint(data, self.off_sz, self.len_sz)? as usize;
                if let Some(cend) = coff.checked_add(clen).filter(|&e| e <= self.buf.len())
                    && coff + 4 <= cend
                    && &self.buf[coff..coff + 4] == b"OCHK"
                {
                    self.read_v2_chunk(coff + 4, cend, has_order, msgs, depth + 1)?;
                }
            } else if mtype != 0 {
                msgs.push((mtype, data));
            }
        }
        Ok(())
    }

    fn group_children(&self, obj_addr: u64) -> Result<BTreeMap<String, u64>, LoadError> {
        let msgs = self.read_messages(obj_addr)?;
        let mut out = BTreeMap::new();
        for (mtype, data) in msgs {
            if mtype == 0x0011 && data.len() >= 2 * self.off_sz {
                // v1 Symbol Table Message
                let btree = read_uint(data, 0, self.off_sz)?;
                let heap = read_uint(data, self.off_sz, self.off_sz)?;
                let h = usize::try_from(heap).map_err(|_| LoadError::Parse("HDF5 heap addr overflow".into()))?;
                if h.checked_add(8 + 2 * self.len_sz + self.off_sz).is_some_and(|e| e <= self.buf.len())
                    && &self.buf[h..h + 4] == b"HEAP"
                {
                    let heap_data = self.read_off(h + 8 + 2 * self.len_sz)? as usize;
                    self.walk_group_btree(btree, heap_data, &mut out, 0)?;
                }
            } else if mtype == 0x0006 && data.len() >= 4 {
                // v2 Link Message (hard links only; skip soft/external links to avoid duplicating Assembly entries)
                if let Some((name, target)) = self.parse_hard_link(data)? {
                    out.insert(name, target);
                }
            }
        }
        Ok(out)
    }

    fn parse_hard_link(&self, d: &[u8]) -> Result<Option<(String, u64)>, LoadError> {
        let flags = d[1];
        let mut p = 2usize;
        let link_type = if (flags & 0x08) != 0 {
            let t = *d.get(p).ok_or_else(|| LoadError::Parse("truncated HDF5 link type".into()))?;
            p += 1;
            t
        } else {
            0
        };
        if (flags & 0x04) != 0 {
            p += 8; // creation order
        }
        if (flags & 0x10) != 0 {
            p += 1; // charset
        }
        let nlen_bytes = 1usize << (flags & 0x03);
        let nlen = read_uint(d, p, nlen_bytes)? as usize;
        p += nlen_bytes;
        let name_end = p
            .checked_add(nlen)
            .filter(|&e| e <= d.len())
            .ok_or_else(|| LoadError::Parse("truncated HDF5 link name".into()))?;
        let name = String::from_utf8_lossy(&d[p..name_end]).into_owned();
        p = name_end;
        if link_type == 0 && p + self.off_sz <= d.len() {
            let addr = read_uint(d, p, self.off_sz)?;
            Ok(Some((name, addr)))
        } else {
            Ok(None)
        }
    }

    fn walk_group_btree(
        &self,
        addr: u64,
        heap_data: usize,
        out: &mut BTreeMap<String, u64>,
        depth: usize,
    ) -> Result<(), LoadError> {
        if depth > MAX_TREE_DEPTH || addr == UNDEF_ADDR {
            return Err(LoadError::Parse("HDF5 group B-tree depth exceeded".into()));
        }
        let a = usize::try_from(addr).map_err(|_| LoadError::Parse("HDF5 B-tree addr overflow".into()))?;
        if a.checked_add(8 + 2 * self.off_sz).is_none_or(|e| e > self.buf.len()) || &self.buf[a..a + 4] != b"TREE" {
            return Err(LoadError::Parse("invalid HDF5 group B-tree node".into()));
        }
        let nlevel = self.buf[a + 5];
        let nused = read_u16(self.buf, a + 6)? as usize;
        let mut p = a + 8 + 2 * self.off_sz;
        for _ in 0..nused {
            let _key = self.read_len(p)?;
            p += self.len_sz;
            let child = self.read_off(p)?;
            p += self.off_sz;
            if nlevel > 0 {
                self.walk_group_btree(child, heap_data, out, depth + 1)?;
            } else {
                let s = usize::try_from(child).map_err(|_| LoadError::Parse("SNOD addr overflow".into()))?;
                if s.checked_add(8).is_none_or(|e| e > self.buf.len()) || &self.buf[s..s + 4] != b"SNOD" {
                    return Err(LoadError::Parse("invalid HDF5 SNOD".into()));
                }
                let nsym = read_u16(self.buf, s + 6)? as usize;
                let mut sp = s + 8;
                let entry_stride = 2 * self.off_sz + 8 + 16;
                for _ in 0..nsym {
                    if sp + entry_stride > self.buf.len() {
                        break;
                    }
                    let link_off = self.read_off(sp)? as usize;
                    let obj_a = self.read_off(sp + self.off_sz)?;
                    sp += entry_stride;
                    if let Some(name_pos) = heap_data.checked_add(link_off) {
                        let name = self.read_cstr(name_pos)?;
                        out.insert(name, obj_a);
                    }
                }
            }
        }
        Ok(())
    }

    fn attributes(&self, obj_addr: u64) -> Result<HashMap<String, H5Attr>, LoadError> {
        let msgs = self.read_messages(obj_addr)?;
        let mut out = HashMap::new();
        for (mtype, data) in msgs {
            if mtype == 0x000C
                && let Some(attr) = parse_attr(data)?
            {
                out.insert(attr.name.clone(), attr);
            }
        }
        Ok(out)
    }

    fn dataset_meta(&self, obj_addr: u64) -> Result<Option<H5Dataset>, LoadError> {
        let msgs = self.read_messages(obj_addr)?;
        let mut dtype = None;
        let mut dims = None;
        let mut layout = None;
        let mut filters = Vec::new();
        for (mtype, data) in msgs {
            match mtype {
                0x0001 => dims = Some(parse_dataspace(data, self.len_sz)?),
                0x0003 => dtype = Some(parse_datatype(data)?),
                0x0008 => layout = self.parse_layout(data)?,
                0x000B => filters = parse_filters(data)?,
                _ => {}
            }
        }
        let (Some(dtype), Some(dims), Some(layout)) = (dtype, dims, layout) else {
            return Ok(None);
        };
        Ok(Some(H5Dataset { dtype, dims, layout, filters }))
    }

    fn parse_layout(&self, d: &[u8]) -> Result<Option<H5Layout>, LoadError> {
        if d.len() < 2 {
            return Ok(None);
        }
        let ver = d[0];
        let lcls = d[1];
        match (ver, lcls) {
            (3, 0) | (4, 0) => {
                if d.len() < 4 {
                    return Ok(None);
                }
                let sz = read_u16(d, 2)? as usize;
                let end = (4 + sz).min(d.len());
                Ok(Some(H5Layout::Compact(d[4..end].to_vec())))
            }
            (3, 1) | (4, 1) => {
                if d.len() < 2 + self.off_sz + self.len_sz {
                    return Ok(None);
                }
                let addr = read_uint(d, 2, self.off_sz)?;
                let size = read_uint(d, 2 + self.off_sz, self.len_sz)?;
                Ok(Some(H5Layout::Contiguous { addr, size }))
            }
            (3, 2) => {
                if d.len() < 3 + self.off_sz {
                    return Ok(None);
                }
                let nd = d[2] as usize;
                let btree_addr = read_uint(d, 3, self.off_sz)?;
                let mut chunk_dims = Vec::with_capacity(nd);
                let mut p = 3 + self.off_sz;
                for _ in 0..nd {
                    if p + 4 > d.len() {
                        break;
                    }
                    chunk_dims.push(read_u32(d, p)?);
                    p += 4;
                }
                Ok(Some(H5Layout::ChunkedV1 { btree_addr, chunk_dims }))
            }
            (4, 2) => {
                // Layout v4 chunked (handles Single Chunk index type 1).
                if d.len() < 6 {
                    return Ok(None);
                }
                let flags = d[2];
                let nd = d[3] as usize;
                let dim_sz = d[4] as usize;
                let mut p = 5usize;
                let mut chunk_dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    chunk_dims.push(read_uint(d, p, dim_sz)? as u32);
                    p += dim_sz;
                }
                let idx_type = *d.get(p).unwrap_or(&0);
                p += 1;
                if idx_type == 1 {
                    let (size, filter_mask) = if (flags & 0x02) != 0 {
                        let s = read_uint(d, p, self.len_sz)?;
                        p += self.len_sz;
                        let fm = read_u32(d, p)?;
                        p += 4;
                        (s, fm)
                    } else {
                        (0, 0)
                    };
                    let addr = read_uint(d, p, self.off_sz)?;
                    return Ok(Some(H5Layout::SingleChunk { addr, size, filter_mask, chunk_dims }));
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn read_dataset_bytes(&self, ds: &H5Dataset) -> Result<Vec<u8>, LoadError> {
        let elem_sz = ds.dtype.elem_size();
        let total_elems = ds.dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d as usize)).unwrap_or(0);
        if total_elems == 0 || elem_sz == 0 {
            return Ok(Vec::new());
        }
        let total_bytes = total_elems
            .checked_mul(elem_sz)
            .filter(|&b| b <= MAX_RAW_BYTES)
            .ok_or_else(|| LoadError::Parse("HDF5 dataset byte size exceeds limit".into()))?;

        match &ds.layout {
            H5Layout::Compact(v) => Ok(v[..v.len().min(total_bytes)].to_vec()),
            H5Layout::Contiguous { addr, size } => {
                if *addr == UNDEF_ADDR || *size == 0 {
                    return Ok(vec![0u8; total_bytes]);
                }
                let a = usize::try_from(*addr).map_err(|_| LoadError::Parse("HDF5 contig addr overflow".into()))?;
                let sz = (*size as usize).min(total_bytes);
                let end = a
                    .checked_add(sz)
                    .filter(|&e| e <= self.buf.len())
                    .ok_or_else(|| LoadError::Parse("HDF5 contiguous dataset out of bounds".into()))?;
                let mut out = vec![0u8; total_bytes];
                out[..sz].copy_from_slice(&self.buf[a..end]);
                Ok(out)
            }
            H5Layout::SingleChunk { addr, size, filter_mask, chunk_dims } => {
                let mut out = vec![0u8; total_bytes];
                if *addr == UNDEF_ADDR {
                    return Ok(out);
                }
                let a = usize::try_from(*addr).map_err(|_| LoadError::Parse("HDF5 chunk addr overflow".into()))?;
                let raw_sz = if *size > 0 { *size as usize } else { total_bytes };
                let end = a
                    .checked_add(raw_sz)
                    .filter(|&e| e <= self.buf.len())
                    .ok_or_else(|| LoadError::Parse("HDF5 single chunk out of bounds".into()))?;
                let chunk_bytes = apply_filters(&self.buf[a..end], &ds.filters, *filter_mask, elem_sz)?;
                let cdims: Vec<usize> = chunk_dims.iter().take(ds.dims.len()).map(|&x| x as usize).collect();
                let origin = vec![0usize; ds.dims.len()];
                copy_chunk(&chunk_bytes, &cdims, &origin, &ds.dims, elem_sz, &mut out);
                Ok(out)
            }
            H5Layout::ChunkedV1 { btree_addr, chunk_dims } => {
                let mut out = vec![0u8; total_bytes];
                if *btree_addr == UNDEF_ADDR {
                    return Ok(out);
                }
                let rank = ds.dims.len();
                let cdims: Vec<usize> = chunk_dims.iter().take(rank).map(|&x| x as usize).collect();
                let mut chunks = Vec::new();
                self.collect_chunk_btree(*btree_addr, rank, &mut chunks, 0)?;
                for (coords, chunk_sz, filt_mask, chunk_addr) in chunks {
                    if chunk_addr == UNDEF_ADDR || chunk_sz == 0 {
                        continue;
                    }
                    let a = usize::try_from(chunk_addr).map_err(|_| LoadError::Parse("chunk addr overflow".into()))?;
                    let end = a
                        .checked_add(chunk_sz as usize)
                        .filter(|&e| e <= self.buf.len())
                        .ok_or_else(|| LoadError::Parse("HDF5 chunk out of bounds".into()))?;
                    let decoded = apply_filters(&self.buf[a..end], &ds.filters, filt_mask, elem_sz)?;
                    copy_chunk(&decoded, &cdims, &coords, &ds.dims, elem_sz, &mut out);
                }
                Ok(out)
            }
        }
    }

    fn collect_chunk_btree(
        &self,
        addr: u64,
        rank: usize,
        out: &mut Vec<(Vec<usize>, u32, u32, u64)>,
        depth: usize,
    ) -> Result<(), LoadError> {
        if depth > MAX_TREE_DEPTH || out.len() >= MAX_CHUNKS {
            return Err(LoadError::Parse("HDF5 chunk B-tree limit exceeded".into()));
        }
        let a = usize::try_from(addr).map_err(|_| LoadError::Parse("HDF5 chunk B-tree addr overflow".into()))?;
        if a.checked_add(8 + 2 * self.off_sz).is_none_or(|e| e > self.buf.len()) || &self.buf[a..a + 4] != b"TREE" {
            return Err(LoadError::Parse("invalid HDF5 chunk B-tree node".into()));
        }
        let nlevel = self.buf[a + 5];
        let nused = read_u16(self.buf, a + 6)? as usize;
        let mut p = a + 8 + 2 * self.off_sz;
        for _ in 0..nused {
            let chunk_sz = read_u32(self.buf, p)?;
            let filt_mask = read_u32(self.buf, p + 4)?;
            p += 8;
            let mut coords = Vec::with_capacity(rank);
            for d in 0..=rank {
                let c = read_u64(self.buf, p)? as usize;
                p += 8;
                if d < rank {
                    coords.push(c);
                }
            }
            let child = self.read_off(p)?;
            p += self.off_sz;
            if nlevel > 0 {
                self.collect_chunk_btree(child, rank, out, depth + 1)?;
            } else {
                if out.len() >= MAX_CHUNKS {
                    return Err(LoadError::Parse("HDF5 chunk count exceeds limit".into()));
                }
                out.push((coords, chunk_sz, filt_mask, child));
            }
        }
        Ok(())
    }

    fn read_f64_dataset(&self, obj_addr: u64) -> Result<(Vec<u64>, Vec<f64>), LoadError> {
        let ds = self.dataset_meta(obj_addr)?.ok_or_else(|| LoadError::Parse("not an HDF5 dataset".into()))?;
        let raw = self.read_dataset_bytes(&ds)?;
        Ok((ds.dims, decode_numeric_f64(&raw, &ds.dtype)))
    }

    fn read_f32_dataset(&self, obj_addr: u64) -> Result<(Vec<u64>, Vec<f32>), LoadError> {
        let ds = self.dataset_meta(obj_addr)?.ok_or_else(|| LoadError::Parse("not an HDF5 dataset".into()))?;
        let raw = self.read_dataset_bytes(&ds)?;
        Ok((ds.dims, decode_numeric_f32(&raw, &ds.dtype)))
    }

    fn read_i64_dataset(&self, obj_addr: u64) -> Result<(Vec<u64>, Vec<i64>), LoadError> {
        let ds = self.dataset_meta(obj_addr)?.ok_or_else(|| LoadError::Parse("not an HDF5 dataset".into()))?;
        let raw = self.read_dataset_bytes(&ds)?;
        Ok((ds.dims, decode_numeric_i64(&raw, &ds.dtype)))
    }
}

fn read_u16(b: &[u8], off: usize) -> Result<u16, LoadError> {
    let s = b.get(off..off + 2).ok_or_else(|| LoadError::Parse("truncated HDF5 u16".into()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, LoadError> {
    let s = b.get(off..off + 4).ok_or_else(|| LoadError::Parse("truncated HDF5 u32".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64, LoadError> {
    let s = b.get(off..off + 8).ok_or_else(|| LoadError::Parse("truncated HDF5 u64".into()))?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn read_uint(b: &[u8], off: usize, size: usize) -> Result<u64, LoadError> {
    let s = b.get(off..off + size).ok_or_else(|| LoadError::Parse("truncated HDF5 int".into()))?;
    let mut v = 0u64;
    for (i, &byte) in s.iter().enumerate() {
        v |= (byte as u64) << (i * 8);
    }
    Ok(v)
}

fn parse_datatype(d: &[u8]) -> Result<H5Type, LoadError> {
    if d.len() < 8 {
        return Err(LoadError::Parse("truncated HDF5 datatype".into()));
    }
    let class = d[0] & 0x0F;
    let size = read_u32(d, 4)? as usize;
    let big_endian = (d[1] & 0x01) != 0;
    match class {
        0 => Ok(H5Type::Int { size, signed: (d[1] & 0x08) != 0, big_endian }),
        1 => Ok(H5Type::Float { size, big_endian }),
        3 => Ok(H5Type::FixedStr { size }),
        _ => Ok(H5Type::Other { size }),
    }
}

fn parse_dataspace(d: &[u8], len_sz: usize) -> Result<Vec<u64>, LoadError> {
    if d.len() < 4 {
        return Err(LoadError::Parse("truncated HDF5 dataspace".into()));
    }
    let ver = d[0];
    let rank = d[1] as usize;
    let start = if ver == 1 { 8 } else { 4 };
    let mut dims = Vec::with_capacity(rank);
    for i in 0..rank {
        dims.push(read_uint(d, start + i * len_sz, len_sz)?);
    }
    Ok(dims)
}

fn parse_filters(d: &[u8]) -> Result<Vec<H5Filter>, LoadError> {
    if d.len() < 2 {
        return Ok(Vec::new());
    }
    let ver = d[0];
    let nfilt = d[1] as usize;
    let mut p = if ver == 1 { 8 } else { 2 };
    let mut out = Vec::with_capacity(nfilt);
    for _ in 0..nfilt {
        if p + 6 > d.len() {
            break;
        }
        let id = read_u16(d, p)?;
        p += 2;
        let name_len = if ver == 1 || id >= 256 {
            let nl = read_u16(d, p)? as usize;
            p += 2;
            nl
        } else {
            0
        };
        let _flags = read_u16(d, p)?;
        let ncd = read_u16(d, p + 2)? as usize;
        p += 4;
        if ver == 1 {
            p += (name_len + 7) & !7;
        } else {
            p += name_len;
        }
        let mut cd = Vec::with_capacity(ncd);
        for _ in 0..ncd {
            if p + 4 > d.len() {
                break;
            }
            cd.push(read_u32(d, p)?);
            p += 4;
        }
        if ver == 1 && (ncd & 1) == 1 {
            p += 4; // v1 pads odd client_data count to 8-byte boundary
        }
        out.push(H5Filter { id, client_data: cd });
    }
    Ok(out)
}

fn parse_attr(d: &[u8]) -> Result<Option<H5Attr>, LoadError> {
    if d.len() < 8 {
        return Ok(None);
    }
    let ver = d[0];
    let nlen = read_u16(d, 2)? as usize;
    let dtlen = read_u16(d, 4)? as usize;
    let dslen = read_u16(d, 6)? as usize;
    let (name_s, dt_s, ds_s, raw_s) = match ver {
        1 => {
            let p0 = 8;
            let p1 = p0 + ((nlen + 7) & !7);
            let p2 = p1 + ((dtlen + 7) & !7);
            let p3 = p2 + ((dslen + 7) & !7);
            (p0, p1, p2, p3)
        }
        2 => {
            let p0 = 8;
            let p1 = p0 + nlen;
            let p2 = p1 + dtlen;
            let p3 = p2 + dslen;
            (p0, p1, p2, p3)
        }
        3 => {
            let p0 = 9; // extra 1-byte name encoding
            let p1 = p0 + nlen;
            let p2 = p1 + dtlen;
            let p3 = p2 + dslen;
            (p0, p1, p2, p3)
        }
        _ => return Ok(None),
    };
    if raw_s > d.len() || name_s + nlen > d.len() || dt_s + dtlen > d.len() || ds_s + dslen > d.len() {
        return Ok(None);
    }
    let name_bytes = &d[name_s..name_s + nlen];
    let name = String::from_utf8_lossy(name_bytes.split(|&b| b == 0).next().unwrap_or(name_bytes)).into_owned();
    let dtype = parse_datatype(&d[dt_s..dt_s + dtlen])?;
    let _dims = parse_dataspace(&d[ds_s..ds_s + dslen], 8)?;
    Ok(Some(H5Attr { name, dtype, raw: d[raw_s..].to_vec() }))
}

fn apply_filters(raw: &[u8], filters: &[H5Filter], filter_mask: u32, elem_sz: usize) -> Result<Vec<u8>, LoadError> {
    let mut data = raw.to_vec();
    // Apply reverse filter pipeline when decoding.
    for (idx, filt) in filters.iter().enumerate().rev() {
        if (filter_mask & (1u32 << idx.min(31))) != 0 {
            continue;
        }
        match filt.id {
            1 => {
                // Deflate (zlib)
                let dec = ZlibDecoder::new(data.as_slice());
                let mut out = Vec::new();
                dec.take(MAX_RAW_BYTES as u64 + 1)
                    .read_to_end(&mut out)
                    .map_err(|e| LoadError::Parse(format!("HDF5 deflate error: {e}")))?;
                if out.len() > MAX_RAW_BYTES {
                    return Err(LoadError::Parse("HDF5 inflated chunk exceeds size limit".into()));
                }
                data = out;
            }
            2 => {
                // Byte shuffle (unshuffle)
                let w = filt.client_data.first().copied().map_or(elem_sz, |x| x as usize).max(1);
                if w > 1 && data.len() >= w {
                    let count = data.len() / w;
                    let mut out = vec![0u8; data.len()];
                    for i in 0..count {
                        for b in 0..w {
                            out[i * w + b] = data[b * count + i];
                        }
                    }
                    let rem = count * w;
                    out[rem..].copy_from_slice(&data[rem..]);
                    data = out;
                }
            }
            3 => {
                // Fletcher32 trailing 4-byte checksum
                if data.len() >= 4 {
                    data.truncate(data.len() - 4);
                }
            }
            _ => {}
        }
    }
    Ok(data)
}

fn copy_chunk(chunk: &[u8], cdims: &[usize], origin: &[usize], dims: &[u64], elem_sz: usize, out: &mut [u8]) {
    let rank = dims.len();
    if rank == 0 || cdims.len() < rank || origin.len() < rank {
        let n = chunk.len().min(out.len());
        out[..n].copy_from_slice(&chunk[..n]);
        return;
    }
    if rank == 1 {
        let d0 = dims[0] as usize;
        let o0 = origin[0];
        if o0 >= d0 {
            return;
        }
        let copy_elems = cdims[0].min(d0 - o0);
        let src_bytes = (copy_elems * elem_sz).min(chunk.len());
        let dst_off = o0 * elem_sz;
        if dst_off + src_bytes <= out.len() {
            out[dst_off..dst_off + src_bytes].copy_from_slice(&chunk[..src_bytes]);
        }
        return;
    }
    if rank == 2 {
        let (d0, d1) = (dims[0] as usize, dims[1] as usize);
        let (c0, c1) = (cdims[0], cdims[1]);
        let (o0, o1) = (origin[0], origin[1]);
        if o0 >= d0 || o1 >= d1 {
            return;
        }
        let rows = c0.min(d0 - o0);
        let cols = c1.min(d1 - o1);
        let row_bytes = cols * elem_sz;
        for r in 0..rows {
            let src = r * c1 * elem_sz;
            let dst = ((o0 + r) * d1 + o1) * elem_sz;
            if src + row_bytes <= chunk.len() && dst + row_bytes <= out.len() {
                out[dst..dst + row_bytes].copy_from_slice(&chunk[src..src + row_bytes]);
            }
        }
        return;
    }
    // Generic N-D C-order copy (handles 3D ImageData/AMR chunks).
    let d_usize: Vec<usize> = dims.iter().map(|&x| x as usize).collect();
    let total_chunk: usize = cdims[..rank].iter().product();
    let mut dst_strides = vec![1usize; rank];
    for i in (0..rank - 1).rev() {
        dst_strides[i] = dst_strides[i + 1] * d_usize[i + 1];
    }
    let mut idx = vec![0usize; rank];
    for ci in 0..total_chunk {
        let mut inside = true;
        let mut dst_el = 0usize;
        for d in 0..rank {
            let g = origin[d] + idx[d];
            if g >= d_usize[d] {
                inside = false;
                break;
            }
            dst_el += g * dst_strides[d];
        }
        if inside {
            let s = ci * elem_sz;
            let t = dst_el * elem_sz;
            if s + elem_sz <= chunk.len() && t + elem_sz <= out.len() {
                out[t..t + elem_sz].copy_from_slice(&chunk[s..s + elem_sz]);
            }
        }
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < cdims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

fn decode_numeric_f64(raw: &[u8], ty: &H5Type) -> Vec<f64> {
    match *ty {
        H5Type::Float { size: 4, big_endian } => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3]];
                f64::from(if big_endian { f32::from_be_bytes(a) } else { f32::from_le_bytes(a) })
            })
            .collect(),
        H5Type::Float { size: 8, big_endian } => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                if big_endian { f64::from_be_bytes(a) } else { f64::from_le_bytes(a) }
            })
            .collect(),
        H5Type::Int { size: 1, signed, .. } => {
            raw.iter().map(|&b| if signed { f64::from(b as i8) } else { f64::from(b) }).collect()
        }
        H5Type::Int { size: 2, signed, big_endian } => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1]];
                if signed {
                    f64::from(if big_endian { i16::from_be_bytes(a) } else { i16::from_le_bytes(a) })
                } else {
                    f64::from(if big_endian { u16::from_be_bytes(a) } else { u16::from_le_bytes(a) })
                }
            })
            .collect(),
        H5Type::Int { size: 4, signed, big_endian } => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3]];
                if signed {
                    f64::from(if big_endian { i32::from_be_bytes(a) } else { i32::from_le_bytes(a) })
                } else {
                    f64::from(if big_endian { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) })
                }
            })
            .collect(),
        H5Type::Int { size: 8, signed, big_endian } => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                if signed {
                    (if big_endian { i64::from_be_bytes(a) } else { i64::from_le_bytes(a) }) as f64
                } else {
                    (if big_endian { u64::from_be_bytes(a) } else { u64::from_le_bytes(a) }) as f64
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn decode_numeric_f32(raw: &[u8], ty: &H5Type) -> Vec<f32> {
    if let H5Type::Float { size: 4, big_endian } = *ty {
        return raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3]];
                if big_endian { f32::from_be_bytes(a) } else { f32::from_le_bytes(a) }
            })
            .collect();
    }
    decode_numeric_f64(raw, ty).into_iter().map(|v| v as f32).collect()
}

fn decode_numeric_i64(raw: &[u8], ty: &H5Type) -> Vec<i64> {
    match *ty {
        H5Type::Int { size: 8, signed: true, big_endian } => raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                if big_endian { i64::from_be_bytes(a) } else { i64::from_le_bytes(a) }
            })
            .collect(),
        H5Type::Int { size: 4, signed: true, big_endian } => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3]];
                i64::from(if big_endian { i32::from_be_bytes(a) } else { i32::from_le_bytes(a) })
            })
            .collect(),
        _ => decode_numeric_f64(raw, ty).into_iter().map(|v| v as i64).collect(),
    }
}

// ---------------------------------------------------------------------------
// VTKHDF scene builders
// ---------------------------------------------------------------------------

/// Load a `.vtkhdf` file from pre-read bytes.
pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let h5 = Hdf5::open(bytes)?;
    let root_children = h5.group_children(h5.root_obj)?;
    let vtkhdf_addr = root_children
        .get("VTKHDF")
        .copied()
        .ok_or_else(|| LoadError::Parse(format!("{}: HDF5 file missing /VTKHDF group", path.display())))?;

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vtkhdf").to_string();
    let attrs = h5.attributes(vtkhdf_addr)?;
    let vtk_type = attrs.get("Type").and_then(H5Attr::as_string).unwrap_or_else(|| "PolyData".into());

    let mut scene = Scene::new(&stem);
    scene.metadata.insert("format".into(), format!("VTKHDF ({vtk_type})"));
    scene.materials.push(PbrMaterial { name: "default".into(), ..PbrMaterial::unassigned() });
    let mut anim_channels = Vec::new();
    let mut max_time = 0.0f64;

    load_vtkhdf_group(&h5, vtkhdf_addr, &stem, &vtk_type, &mut scene, &mut anim_channels, &mut max_time, 0)?;

    if !anim_channels.is_empty() {
        let duration = anim_channels.iter().filter_map(|c| c.times.last().copied()).fold(max_time, f64::max).max(0.0);
        scene.animations.push(AnimationClip { name: "VTKHDF".into(), duration, channels: anim_channels });
    }

    if scene.meshes.is_empty() && scene.points.is_empty() && scene.image_volumes.is_empty() {
        return Err(LoadError::Parse(format!("{}: VTKHDF produced no displayable geometry", path.display())));
    }
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as VTKHDF {vtk_type} (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as VTKHDF {vtk_type} ({} meshes, {} volumes, {} animations)",
            path.display(),
            scene.meshes.len(),
            scene.volumes.len() + scene.image_volumes.len(),
            scene.animations.len()
        ),
    });
    scene.touch();
    Ok(scene)
}

#[allow(clippy::too_many_arguments)]
fn load_vtkhdf_group(
    h5: &Hdf5<'_>,
    grp_addr: u64,
    name: &str,
    vtk_type: &str,
    scene: &mut Scene,
    anim_channels: &mut Vec<AnimationChannel>,
    max_time: &mut f64,
    depth: usize,
) -> Result<(), LoadError> {
    if depth > 16 {
        return Ok(());
    }
    match vtk_type {
        "PolyData" => load_polydata(h5, grp_addr, name, scene, anim_channels, max_time),
        "UnstructuredGrid" => load_unstructured(h5, grp_addr, name, scene),
        "ImageData" => load_imagedata(h5, grp_addr, name, scene),
        "OverlappingAMR" => load_amr(h5, grp_addr, name, scene),
        "PartitionedDataSetCollection" | "MultiBlockDataSet" => {
            let children = h5.group_children(grp_addr)?;
            for (cname, &caddr) in &children {
                if cname == "Assembly" || cname == "Steps" {
                    continue;
                }
                let cattrs = h5.attributes(caddr)?;
                if let Some(ctype) = cattrs.get("Type").and_then(H5Attr::as_string) {
                    load_vtkhdf_group(h5, caddr, cname, &ctype, scene, anim_channels, max_time, depth + 1)?;
                }
            }
            Ok(())
        }
        other => Err(LoadError::Parse(format!("unsupported VTKHDF dataset type '{other}'"))),
    }
}

fn read_point_scalars(
    h5: &Hdf5<'_>,
    parent_children: &BTreeMap<String, u64>,
    sub_name: &str,
    loc: ScalarLocation,
    offset: usize,
    count: usize,
) -> Result<Vec<ScalarArray>, LoadError> {
    let Some(&pd_addr) = parent_children.get(sub_name) else {
        return Ok(Vec::new());
    };
    let arrays = h5.group_children(pd_addr)?;
    let mut out = Vec::new();
    for (aname, &aaddr) in &arrays {
        let Ok((dims, vals)) = h5.read_f32_dataset(aaddr) else {
            continue;
        };
        let comps = if dims.len() >= 2 { dims[1].max(1) as usize } else { 1 };
        let start = offset.saturating_mul(comps);
        let len = count.saturating_mul(comps);
        if start + len <= vals.len() && len > 0 {
            out.push(ScalarArray {
                name: aname.clone(),
                location: loc,
                components: comps as u32,
                values: vals[start..start + len].to_vec(),
                units: None,
            });
        }
    }
    // Keep non-ghost arrays first so ghost masks never become the default active field.
    out.sort_by_key(|a| a.name.eq_ignore_ascii_case("vtkGhostType"));
    Ok(out)
}

fn read_poly_topology(
    h5: &Hdf5<'_>,
    children: &BTreeMap<String, u64>,
    group_name: &str,
    cell_offset: usize,
    conn_offset: usize,
) -> Result<(Vec<i64>, Vec<i64>, usize), LoadError> {
    let Some(&gaddr) = children.get(group_name) else {
        return Ok((Vec::new(), Vec::new(), 0));
    };
    let sub = h5.group_children(gaddr)?;
    let ncells = sub
        .get("NumberOfCells")
        .and_then(|&a| h5.read_i64_dataset(a).ok())
        .and_then(|(_, v)| v.first().copied())
        .unwrap_or(0)
        .max(0) as usize;
    if ncells == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let offsets = sub.get("Offsets").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();
    let conn = sub.get("Connectivity").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();

    let o_start = cell_offset.min(offsets.len());
    let o_end = (o_start + ncells + 1).min(offsets.len());
    let slice_offs = offsets[o_start..o_end].to_vec();
    let c_start = conn_offset.min(conn.len());
    let slice_conn = conn[c_start..].to_vec();
    Ok((slice_offs, slice_conn, ncells))
}

fn load_polydata(
    h5: &Hdf5<'_>,
    grp_addr: u64,
    name: &str,
    scene: &mut Scene,
    anim_channels: &mut Vec<AnimationChannel>,
    max_time: &mut f64,
) -> Result<(), LoadError> {
    let children = h5.group_children(grp_addr)?;
    let Some(&pts_addr) = children.get("Points") else {
        return Ok(());
    };
    let (_, all_pts_flat) = h5.read_f32_dataset(pts_addr)?;
    let all_pts: Vec<[f32; 3]> = all_pts_flat.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect();
    if all_pts.is_empty() {
        return Ok(());
    }

    let npts_per_part =
        children.get("NumberOfPoints").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();

    // Check optional `Steps` group for temporal PolyData animations (e.g. `blob.vtkhdf`).
    let (nsteps, step_times, step_pt_offs) = if let Some(&saddr) = children.get("Steps") {
        let sattrs = h5.attributes(saddr)?;
        let nsteps =
            sattrs.get("NSteps").map(H5Attr::as_i64_vec).and_then(|v| v.first().copied()).unwrap_or(1).max(1) as usize;
        let sch = h5.group_children(saddr)?;
        let times = sch
            .get("Values")
            .and_then(|&a| h5.read_f64_dataset(a).ok())
            .map(|(_, v)| v)
            .unwrap_or_else(|| (0..nsteps).map(|i| i as f64).collect());
        let pt_offs =
            sch.get("PointOffsets").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();
        (nsteps, times, pt_offs)
    } else {
        (1, Vec::new(), Vec::new())
    };

    let npts0 = npts_per_part
        .first()
        .copied()
        .filter(|&n| n > 0 && (n as usize) <= all_pts.len())
        .map_or(all_pts.len(), |n| n as usize);
    let base_pts = all_pts[..npts0].to_vec();

    // Read Polygons, Strips, Lines, and Vertices for step 0.
    let (poly_offs, poly_conn, _) = read_poly_topology(h5, &children, "Polygons", 0, 0)?;
    let (strip_offs, strip_conn, _) = read_poly_topology(h5, &children, "Strips", 0, 0)?;
    let (line_offs, line_conn, _) = read_poly_topology(h5, &children, "Lines", 0, 0)?;

    let mut indices = Vec::new();
    for w in poly_offs.windows(2) {
        let (a, b) = (w[0].max(0) as usize, w[1].max(0) as usize);
        if b <= a || b > poly_conn.len() || b - a < 3 {
            continue;
        }
        let v0 = poly_conn[a] as u32;
        for k in 1..(b - a - 1) {
            let v1 = poly_conn[a + k] as u32;
            let v2 = poly_conn[a + k + 1] as u32;
            if (v0 as usize) < npts0 && (v1 as usize) < npts0 && (v2 as usize) < npts0 {
                indices.extend_from_slice(&[v0, v1, v2]);
            }
        }
    }
    for w in strip_offs.windows(2) {
        let (a, b) = (w[0].max(0) as usize, w[1].max(0) as usize);
        if b <= a || b > strip_conn.len() || b - a < 3 {
            continue;
        }
        for k in 0..(b - a - 2) {
            let (i0, i1, i2) = if (k & 1) == 0 {
                (strip_conn[a + k] as u32, strip_conn[a + k + 1] as u32, strip_conn[a + k + 2] as u32)
            } else {
                (strip_conn[a + k] as u32, strip_conn[a + k + 2] as u32, strip_conn[a + k + 1] as u32)
            };
            if (i0 as usize) < npts0 && (i1 as usize) < npts0 && (i2 as usize) < npts0 {
                indices.extend_from_slice(&[i0, i1, i2]);
            }
        }
    }

    let mut lines = Vec::new();
    for w in line_offs.windows(2) {
        let (a, b) = (w[0].max(0) as usize, w[1].max(0) as usize);
        if b <= a || b > line_conn.len() || b - a < 2 {
            continue;
        }
        for k in 0..(b - a - 1) {
            let (u, v) = (line_conn[a + k] as u32, line_conn[a + k + 1] as u32);
            if (u as usize) < npts0 && (v as usize) < npts0 {
                lines.push(u);
                lines.push(v);
            }
        }
    }

    let mut scalars = read_point_scalars(h5, &children, "PointData", ScalarLocation::Point, 0, npts0)?;
    // Use 3-component authored `Normals` as mesh vertex normals (consistent with VTP/VTU) so unit-length
    // normal vectors don't amplify 1e-8 floating-point rounding noise under magnitude scalar coloring.
    let mut authored_normals: Option<Vec<[f32; 3]>> = None;
    if let Some(ni) = scalars.iter().position(|a| a.name.eq_ignore_ascii_case("Normals") && a.components == 3) {
        let arr = scalars.remove(ni);
        authored_normals = Some(arr.values.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect());
    }

    if indices.is_empty() && lines.is_empty() {
        let pt_idx = scene.points.len();
        scene.points.push(PointData {
            name: name.to_string(),
            origin: [0.0; 3],
            positions: base_pts,
            normals: authored_normals,
            colors: None,
            scalars,
            sweeps: Vec::new(),
        });
        let inst_idx = scene.instances.len();
        scene.instances.push(Instance {
            name: name.to_string(),
            geometry: Geometry::Points(pt_idx),
            material: None,
            transform: DMat4::IDENTITY.to_cols_array(),
            visible: true,
            source_id: inst_idx as u64 + 1,
        });
        return Ok(());
    }

    let mut mesh = MeshData {
        name: name.to_string(),
        origin: [0.0; 3],
        positions: base_pts.clone(),
        normals: authored_normals,
        uvs: None,
        colors: None,
        tangents: None,
        indices,
        lines,
        line_color: None,
        scalars,
    };
    if mesh.normals.is_none() && !mesh.indices.is_empty() {
        mesh.compute_normals();
    }
    let base_normals = mesh.normals.clone();
    let mesh_idx = scene.meshes.len();
    scene.meshes.push(Arc::new(mesh));
    let inst_idx = scene.instances.len();
    scene.instances.push(Instance {
        name: name.to_string(),
        geometry: Geometry::Mesh(mesh_idx),
        material: Some(0),
        transform: DMat4::IDENTITY.to_cols_array(),
        visible: true,
        source_id: inst_idx as u64 + 1,
    });

    // Attach morph animation when multiple time steps deform the same vertex count.
    if nsteps > 1 && step_pt_offs.len() >= nsteps && npts_per_part.len() >= nsteps {
        let step_stride = if nsteps > MAX_MORPH_STEPS { nsteps.div_ceil(MAX_MORPH_STEPS) } else { 1 };
        let mut s_indices: Vec<usize> = (0..nsteps).step_by(step_stride).collect();
        if *s_indices.last().unwrap_or(&0) != nsteps - 1 {
            s_indices.push(nsteps - 1);
        }
        let mut targets = Vec::new();
        let mut times = Vec::new();
        times.push(step_times.first().copied().unwrap_or(0.0));
        for &si in &s_indices[1..] {
            let np = npts_per_part[si].max(0) as usize;
            let po = step_pt_offs[si].max(0) as usize;
            if np != npts0 || po + npts0 > all_pts.len() {
                break;
            }
            let t = step_times.get(si).copied().unwrap_or(si as f64);
            *max_time = max_time.max(t);
            times.push(t);
            let dp: Vec<[f32; 3]> = all_pts[po..po + npts0]
                .iter()
                .zip(base_pts.iter())
                .map(|(p, b)| [p[0] - b[0], p[1] - b[1], p[2] - b[2]])
                .collect();
            targets.push(MorphTarget { positions: dp, normals: None });
        }
        if !targets.is_empty() {
            let node_idx = scene.nodes.len();
            scene.nodes.push(SceneNode {
                name: name.to_string(),
                instances: vec![inst_idx],
                world_transform: Some(DMat4::IDENTITY.to_cols_array()),
                ..Default::default()
            });
            let k = targets.len();
            let mut weights = vec![0.0f64; (k + 1) * k];
            for f in 1..=k {
                weights[f * k + (f - 1)] = 1.0;
            }
            scene.morphs.push(MorphBinding {
                mesh: mesh_idx,
                node: node_idx,
                base_positions: base_pts,
                base_normals,
                targets,
                default_weights: vec![0.0f32; k],
            });
            anim_channels.push(AnimationChannel {
                node: node_idx,
                path: ChannelPath::Weights,
                interpolation: Interpolation::Linear,
                times,
                values: weights,
            });
        }
    }
    Ok(())
}

fn load_unstructured(h5: &Hdf5<'_>, grp_addr: u64, name: &str, scene: &mut Scene) -> Result<(), LoadError> {
    let children = h5.group_children(grp_addr)?;
    let Some(&pts_addr) = children.get("Points") else {
        return Ok(());
    };
    let (_, pts_flat) = h5.read_f32_dataset(pts_addr)?;
    let pts: Vec<[f32; 3]> = pts_flat.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2]]).collect();
    if pts.is_empty() {
        return Ok(());
    }
    let conn =
        children.get("Connectivity").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();
    let offs = children.get("Offsets").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();
    let types = children.get("Types").and_then(|&a| h5.read_i64_dataset(a).ok()).map(|(_, v)| v).unwrap_or_default();

    let mut face_counts: HashMap<Vec<u32>, (usize, Vec<u32>)> = HashMap::new();
    let mut surface_tris: Vec<u32> = Vec::new();
    let mut tets: Vec<[u32; 4]> = Vec::new();
    let npts = pts.len();

    for (ci, w) in offs.windows(2).enumerate() {
        let (a, b) = (w[0].max(0) as usize, w[1].max(0) as usize);
        if b <= a || b > conn.len() {
            continue;
        }
        let cell: Vec<u32> = conn[a..b].iter().map(|&x| x.max(0) as u32).collect();
        if cell.iter().any(|&v| v as usize >= npts) {
            continue;
        }
        let ctype = types.get(ci).copied().unwrap_or(0);
        match ctype {
            // VTK_TRIANGLE (5), VTK_QUAD (9), VTK_POLYGON (7)
            5 | 7 | 9 if cell.len() >= 3 => {
                for k in 1..cell.len() - 1 {
                    surface_tris.extend_from_slice(&[cell[0], cell[k], cell[k + 1]]);
                }
            }
            // VTK_TETRA (10)
            10 if cell.len() >= 4 => {
                tets.push([cell[0], cell[1], cell[2], cell[3]]);
                for f in [
                    vec![cell[0], cell[2], cell[1]],
                    vec![cell[0], cell[1], cell[3]],
                    vec![cell[1], cell[2], cell[3]],
                    vec![cell[2], cell[0], cell[3]],
                ] {
                    let mut key = f.clone();
                    key.sort_unstable();
                    face_counts.entry(key).and_modify(|e| e.0 += 1).or_insert((1, f));
                }
            }
            // VTK_HEXAHEDRON (12) / VTK_VOXEL (11)
            12 if cell.len() >= 8 => {
                let c = &cell;
                for t in [
                    [c[0], c[1], c[3], c[4]],
                    [c[1], c[2], c[3], c[6]],
                    [c[1], c[4], c[5], c[6]],
                    [c[3], c[4], c[6], c[7]],
                    [c[1], c[3], c[4], c[6]],
                ] {
                    tets.push(t);
                }
                for f in [
                    vec![c[0], c[3], c[2], c[1]],
                    vec![c[4], c[5], c[6], c[7]],
                    vec![c[0], c[1], c[5], c[4]],
                    vec![c[2], c[3], c[7], c[6]],
                    vec![c[0], c[4], c[7], c[3]],
                    vec![c[1], c[2], c[6], c[5]],
                ] {
                    let mut key = f.clone();
                    key.sort_unstable();
                    face_counts.entry(key).and_modify(|e| e.0 += 1).or_insert((1, f));
                }
            }
            _ => {}
        }
    }

    for (_, (cnt, face)) in face_counts {
        if cnt == 1 && face.len() >= 3 {
            for k in 1..face.len() - 1 {
                surface_tris.extend_from_slice(&[face[0], face[k], face[k + 1]]);
            }
        }
    }

    let scalars = read_point_scalars(h5, &children, "PointData", ScalarLocation::Point, 0, npts)?;
    if !surface_tris.is_empty() {
        let mut mesh = MeshData {
            name: name.to_string(),
            origin: [0.0; 3],
            positions: pts.clone(),
            normals: None,
            indices: surface_tris,
            scalars: scalars.clone(),
            ..Default::default()
        };
        mesh.compute_normals();
        let mesh_idx = scene.meshes.len();
        scene.meshes.push(Arc::new(mesh));
        let inst_idx = scene.instances.len();
        scene.instances.push(Instance {
            name: name.to_string(),
            geometry: Geometry::Mesh(mesh_idx),
            material: Some(0),
            transform: DMat4::IDENTITY.to_cols_array(),
            visible: true,
            source_id: inst_idx as u64 + 1,
        });
    }
    if !tets.is_empty() {
        scene.add_volume(VolumeMesh {
            name: name.to_string(),
            origin: [0.0; 3],
            positions: pts,
            tets,
            source_cell: Vec::new(),
            scalars,
        });
    }
    Ok(())
}

fn load_imagedata(h5: &Hdf5<'_>, grp_addr: u64, name: &str, scene: &mut Scene) -> Result<(), LoadError> {
    let attrs = h5.attributes(grp_addr)?;
    let children = h5.group_children(grp_addr)?;
    let ext = attrs.get("WholeExtent").map(H5Attr::as_i64_vec).unwrap_or_default();
    if ext.len() < 6 {
        return Ok(());
    }
    let nx = (ext[1] - ext[0] + 1).max(1) as usize;
    let ny = (ext[3] - ext[2] + 1).max(1) as usize;
    let nz = (ext[5] - ext[4] + 1).max(1) as usize;
    let nvox = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)).unwrap_or(0);
    if nvox == 0 || nvox > MAX_VOXELS {
        return Err(LoadError::Parse("VTKHDF ImageData voxel count out of range".into()));
    }
    let orig_v = attrs.get("Origin").map(H5Attr::as_f64_vec).unwrap_or_default();
    let spac_v = attrs.get("Spacing").map(H5Attr::as_f64_vec).unwrap_or_default();
    let origin = [
        orig_v.first().copied().unwrap_or(0.0) + ext[0] as f64 * spac_v.first().copied().unwrap_or(1.0),
        orig_v.get(1).copied().unwrap_or(0.0) + ext[2] as f64 * spac_v.get(1).copied().unwrap_or(1.0),
        orig_v.get(2).copied().unwrap_or(0.0) + ext[4] as f64 * spac_v.get(2).copied().unwrap_or(1.0),
    ];
    let spacing = [
        spac_v.first().copied().unwrap_or(1.0),
        spac_v.get(1).copied().unwrap_or(1.0),
        spac_v.get(2).copied().unwrap_or(1.0),
    ];
    let mut scalars = read_point_scalars(h5, &children, "PointData", ScalarLocation::Point, 0, nvox)?;
    let ncells = nx.saturating_sub(1).max(1) * ny.saturating_sub(1).max(1) * nz.saturating_sub(1).max(1);
    scalars.extend(read_point_scalars(h5, &children, "CellData", ScalarLocation::Cell, 0, ncells)?);
    if scalars.is_empty() {
        return Ok(());
    }
    let vol_scene = build_volume_scene(
        name,
        "VTKHDF ImageData",
        [nx as u32, ny as u32, nz as u32],
        origin,
        spacing,
        scalars,
        String::new(),
    )?;
    for v in vol_scene.image_volumes {
        scene.image_volumes.push(v);
    }
    for m in vol_scene.meshes {
        let mi = scene.meshes.len();
        scene.meshes.push(m);
        let ii = scene.instances.len();
        scene.instances.push(Instance {
            name: name.to_string(),
            geometry: Geometry::Mesh(mi),
            material: Some(0),
            transform: DMat4::IDENTITY.to_cols_array(),
            visible: true,
            source_id: ii as u64 + 1,
        });
    }
    Ok(())
}

fn load_amr(h5: &Hdf5<'_>, grp_addr: u64, name: &str, scene: &mut Scene) -> Result<(), LoadError> {
    let attrs = h5.attributes(grp_addr)?;
    let children = h5.group_children(grp_addr)?;
    let orig_v = attrs.get("Origin").map(H5Attr::as_f64_vec).unwrap_or_default();
    let origin = [
        orig_v.first().copied().unwrap_or(0.0),
        orig_v.get(1).copied().unwrap_or(0.0),
        orig_v.get(2).copied().unwrap_or(0.0),
    ];

    for (lname, &laddr) in &children {
        if !lname.starts_with("Level") {
            continue;
        }
        let lattrs = h5.attributes(laddr)?;
        let spac_v = lattrs.get("Spacing").map(H5Attr::as_f64_vec).unwrap_or_default();
        let sp = [
            spac_v.first().copied().unwrap_or(1.0),
            spac_v.get(1).copied().unwrap_or(1.0),
            spac_v.get(2).copied().unwrap_or(1.0),
        ];
        let lch = h5.group_children(laddr)?;
        let Some(&box_addr) = lch.get("AMRBox") else {
            continue;
        };
        let (_, boxes_flat) = h5.read_i64_dataset(box_addr)?;

        // Pre-read level PointData & CellData arrays once; each box consumes a contiguous slice.
        let pd_arrays: Vec<(String, usize, Vec<f32>)> = lch
            .get("PointData")
            .and_then(|&a| h5.group_children(a).ok())
            .map(|ch| {
                ch.into_iter()
                    .filter_map(|(n, a)| {
                        let (dims, v) = h5.read_f32_dataset(a).ok()?;
                        let c = if dims.len() >= 2 { dims[1].max(1) as usize } else { 1 };
                        Some((n, c, v))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let cd_arrays: Vec<(String, usize, Vec<f32>)> = lch
            .get("CellData")
            .and_then(|&a| h5.group_children(a).ok())
            .map(|ch| {
                let mut list: Vec<_> = ch
                    .into_iter()
                    .filter_map(|(n, a)| {
                        if n.eq_ignore_ascii_case("vtkGhostType") {
                            return None;
                        }
                        let (dims, v) = h5.read_f32_dataset(a).ok()?;
                        let c = if dims.len() >= 2 { dims[1].max(1) as usize } else { 1 };
                        Some((n, c, v))
                    })
                    .collect();
                list.sort_by(|a, b| a.0.cmp(&b.0));
                list
            })
            .unwrap_or_default();

        let mut pt_cursor = 0usize;
        let mut cell_cursor = 0usize;
        for (bi, b) in boxes_flat.as_chunks::<6>().0.iter().enumerate() {
            let (lx, hx, ly, hy, lz, hz) = (b[0], b[1], b[2], b[3], b[4], b[5]);
            let (cx, cy, cz) =
                ((hx - lx + 1).max(1) as usize, (hy - ly + 1).max(1) as usize, (hz - lz + 1).max(1) as usize);
            let (px, py, pz) = (cx + 1, cy + 1, cz + 1);
            let box_pts = px * py * pz;
            let box_cells = cx * cy * cz;

            let mut positions = Vec::with_capacity(box_pts);
            let mut bounds = Aabb::EMPTY;
            for k in 0..pz {
                for j in 0..py {
                    for i in 0..px {
                        let p = [
                            origin[0] + (lx + i as i64) as f64 * sp[0],
                            origin[1] + (ly + j as i64) as f64 * sp[1],
                            origin[2] + (lz + k as i64) as f64 * sp[2],
                        ];
                        bounds.grow(p);
                    }
                }
            }
            let b_orig = bounds.center().to_array();
            for k in 0..pz {
                for j in 0..py {
                    for i in 0..px {
                        positions.push([
                            (origin[0] + (lx + i as i64) as f64 * sp[0] - b_orig[0]) as f32,
                            (origin[1] + (ly + j as i64) as f64 * sp[1] - b_orig[1]) as f32,
                            (origin[2] + (lz + k as i64) as f64 * sp[2] - b_orig[2]) as f32,
                        ]);
                    }
                }
            }

            // Build the 6 outer faces of this AMR grid box (carrying aligned cell indices for CellData).
            let vid = |i: usize, j: usize, k: usize| -> u32 { (i + px * (j + py * k)) as u32 };
            let cid = |i: usize, j: usize, k: usize| -> usize { i + cx * (j + cy * k) };
            let mut indices = Vec::new();
            let mut tri_cells = Vec::new();
            let mut push_quad = |a: u32, b: u32, c: u32, d: u32, cell: usize| {
                indices.extend_from_slice(&[a, b, c, a, c, d]);
                tri_cells.push(cell);
                tri_cells.push(cell);
            };
            for j in 0..cy {
                for i in 0..cx {
                    push_quad(vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0), cid(i, j, 0));
                    push_quad(
                        vid(i, j, cz),
                        vid(i + 1, j, cz),
                        vid(i + 1, j + 1, cz),
                        vid(i, j + 1, cz),
                        cid(i, j, cz - 1),
                    );
                }
            }
            for k in 0..cz {
                for i in 0..cx {
                    push_quad(vid(i, 0, k), vid(i + 1, 0, k), vid(i + 1, 0, k + 1), vid(i, 0, k + 1), cid(i, 0, k));
                    push_quad(
                        vid(i, cy, k),
                        vid(i, cy, k + 1),
                        vid(i + 1, cy, k + 1),
                        vid(i + 1, cy, k),
                        cid(i, cy - 1, k),
                    );
                }
            }
            for k in 0..cz {
                for j in 0..cy {
                    push_quad(vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k), cid(0, j, k));
                    push_quad(
                        vid(cx, j, k),
                        vid(cx, j + 1, k),
                        vid(cx, j + 1, k + 1),
                        vid(cx, j, k + 1),
                        cid(cx - 1, j, k),
                    );
                }
            }

            let mut scalars = Vec::new();
            for (aname, comps, vals) in &pd_arrays {
                let s = pt_cursor * comps;
                let n = box_pts * comps;
                if s + n <= vals.len() {
                    scalars.push(ScalarArray {
                        name: aname.clone(),
                        location: ScalarLocation::Point,
                        components: *comps as u32,
                        values: vals[s..s + n].to_vec(),
                        units: None,
                    });
                }
            }
            for (aname, comps, vals) in &cd_arrays {
                let s = cell_cursor * comps;
                let n = box_cells * comps;
                if s + n <= vals.len() {
                    let mut tri_vals = Vec::with_capacity(tri_cells.len() * comps);
                    for &c in &tri_cells {
                        let base = s + c * comps;
                        tri_vals.extend_from_slice(&vals[base..base + comps]);
                    }
                    scalars.push(ScalarArray {
                        name: aname.clone(),
                        location: ScalarLocation::Cell,
                        components: *comps as u32,
                        values: tri_vals,
                        units: None,
                    });
                }
            }

            let mut mesh = MeshData {
                name: format!("{name}_{lname}_box{bi}"),
                origin: b_orig,
                positions,
                normals: None,
                indices,
                scalars,
                ..Default::default()
            };
            mesh.compute_normals();
            let mi = scene.meshes.len();
            scene.meshes.push(Arc::new(mesh));
            let ii = scene.instances.len();
            scene.instances.push(Instance {
                name: format!("{lname}_box{bi}"),
                geometry: Geometry::Mesh(mi),
                material: Some(0),
                transform: DMat4::IDENTITY.to_cols_array(),
                visible: true,
                source_id: ii as u64 + 1,
            });

            pt_cursor += box_pts;
            cell_cursor += box_cells;
        }
    }
    Ok(())
}
