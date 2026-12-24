//! Native pure-Rust OpenCASCADE XBF (`.xbf`) reader.
//!
//! Parses OCCT's `BINFILE\x01\x02\x03\x04` binary OCAF/XCAF container
//! (`BinXCAFDrivers`) together with inline `BinTools_ShapeWriter` v4 streams
//! (`TNaming_NamedShape`), extracts `XCAFDoc_Color` (`ColorGen` / `ColorSurf` /
//! `ColorCurv`), `XCAFDoc_LengthUnit`, `XCAFDoc_Location`, and `TDataStd_Name`,
//! converts the exact B-rep topology into [`igc_geom::Brep`], and feeds it
//! through IGV's standard CAD tessellation pipeline (so `OCCT.linear_deflection`,
//! `OCCT.angular_deflection`, `OCCT.relative_deflection`, and `OCCT.read_wire`
//! work identically to STEP/IGES/BREP).

use crate::{LoadError, LoadParams, convert_document_with_images_and_params, edge_polyline, mesh};
use igc_core::{CoordinateFrame, EntityId, LengthUnit as Unit, Vec3};
use igc_geom::brep::{Brep, BrepEdge, Curve as BrepCurve, EdgeUse, Face, Loop, Shell, Solid, Surface};
use igc_geom::nurbs::{KnotVector, NurbsCurve, NurbsSurface};
use igc_geom::{Document, Material, Node as SceneNode, TessellationOptions};
use igv_scene::{Geometry, Instance, Scene};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};
use std::path::Path;

/// Triangulation-only face data: nodes, triangles, per-node normals and an optional palette material.
type FallbackTris = (Vec<P3>, Vec<[u32; 3]>, Vec<[f32; 3]>, Option<u32>);
/// Per-edge XCAF curve colour (linear RGB), `None` for the default.
type EdgeColors = Vec<Option<[f32; 3]>>;
type Polyline = Vec<Vec3<f64>>;

const BINFILE_MAGIC: &[u8; 11] = b"BINFILE\x01\x02\x03\x04";
const MAX_LABEL_DEPTH: usize = 128;
const MAX_OCCURRENCES: usize = 2_000_000;
const MAX_WIRE_STEPS: usize = 1 << 16;
const MAX_POLES: usize = 100_000;

/// OCCT `XCAFDoc` tree-node GUIDs (little-endian binary layout stored in `TDataStd_TreeNode`).
const GUID_COLOR_GEN: [u8; 16] =
    [0xe4, 0x12, 0xd2, 0xef, 0xfd, 0x6d, 0xd4, 0x11, 0xb9, 0xc8, 0x00, 0x60, 0xb0, 0xee, 0x28, 0x1b];
const GUID_COLOR_SURF: [u8; 16] =
    [0xe5, 0x12, 0xd2, 0xef, 0xfd, 0x6d, 0xd4, 0x11, 0xb9, 0xc8, 0x00, 0x60, 0xb0, 0xee, 0x28, 0x1b];
const GUID_COLOR_CURV: [u8; 16] =
    [0xe6, 0x12, 0xd2, 0xef, 0xfd, 0x6d, 0xd4, 0x11, 0xb9, 0xc8, 0x00, 0x60, 0xb0, 0xee, 0x28, 0x1b];
const GUID_SHAPE_REF: [u8; 16] =
    [0xe1, 0x12, 0xd2, 0xef, 0xfd, 0x6d, 0xd4, 0x11, 0xb9, 0xc8, 0x00, 0x60, 0xb0, 0xee, 0x28, 0x1b];

/// True when `path` has an `.xbf` extension.
pub(crate) fn is_xbf_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(is_xbf_hint)
}

/// True when `hint` identifies OCCT XBF.
pub(crate) fn is_xbf_hint(hint: &str) -> bool {
    hint.eq_ignore_ascii_case("xbf")
}

/// Magic-byte sniffing for OCCT binary OCAF (`BINFILE\x01\x02\x03\x04`).
pub(crate) fn looks_like_xbf(bytes: &[u8]) -> bool {
    bytes.len() >= BINFILE_MAGIC.len() && &bytes[..BINFILE_MAGIC.len()] == BINFILE_MAGIC
}

fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

// =============================================================================
// Small 3-D algebra & affine transforms
// =============================================================================

type P3 = [f64; 3];

#[inline]
fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn scl(a: P3, s: f64) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: P3, b: P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn len(a: P3) -> f64 {
    dot(a, a).sqrt()
}
#[inline]
fn dist(a: P3, b: P3) -> f64 {
    len(sub(a, b))
}
#[inline]
fn unit(a: P3) -> Option<P3> {
    let l = len(a);
    if l.is_finite() && l > 1e-300 { Some(scl(a, 1.0 / l)) } else { None }
}
#[inline]
fn finite(a: P3) -> bool {
    a.iter().all(|v| v.is_finite())
}
#[inline]
fn perp(n: P3) -> P3 {
    let axis = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    unit(cross(n, axis)).unwrap_or([0.0, 0.0, 1.0])
}
#[inline]
fn vec3(a: P3) -> Vec3<f64> {
    Vec3::new(a[0], a[1], a[2])
}
#[inline]
fn p3(v: Vec3<f64>) -> P3 {
    [v.c[0], v.c[1], v.c[2]]
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Xf {
    r: [P3; 3],
    t: P3,
}

impl Xf {
    const IDENTITY: Xf = Xf { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t: [0.0; 3] };

    fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    fn vector(&self, v: P3) -> P3 {
        [dot(self.r[0], v), dot(self.r[1], v), dot(self.r[2], v)]
    }

    fn point(&self, p: P3) -> P3 {
        add(self.vector(p), self.t)
    }

    /// Compose `self(other(x))`.
    fn after(&self, other: &Xf) -> Xf {
        if self.is_identity() {
            return *other;
        }
        if other.is_identity() {
            return *self;
        }
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.r[i][0] * other.r[0][j] + self.r[i][1] * other.r[1][j] + self.r[i][2] * other.r[2][j];
            }
        }
        Xf { r, t: self.point(other.t) }
    }

    fn det(&self) -> f64 {
        dot(self.r[0], cross(self.r[1], self.r[2]))
    }

    fn scale(&self) -> f64 {
        let d = self.det().abs();
        if d.is_finite() && d > 1e-300 { d.cbrt() } else { 1.0 }
    }

    fn inverse(&self) -> Option<Xf> {
        let c0 = cross(self.r[1], self.r[2]);
        let c1 = cross(self.r[2], self.r[0]);
        let c2 = cross(self.r[0], self.r[1]);
        let d = dot(self.r[0], c0);
        if !d.is_finite() || d.abs() < 1e-300 {
            return None;
        }
        let inv = 1.0 / d;
        let r = [
            [c0[0] * inv, c1[0] * inv, c2[0] * inv],
            [c0[1] * inv, c1[1] * inv, c2[1] * inv],
            [c0[2] * inv, c1[2] * inv, c2[2] * inv],
        ];
        let mut out = Xf { r, t: [0.0; 3] };
        let neg_t = scl(self.t, -1.0);
        out.t = out.vector(neg_t);
        Some(out)
    }

    fn pow(&self, power: i32) -> Xf {
        if power == 0 || self.is_identity() {
            return Self::IDENTITY;
        }
        if power == 1 {
            return *self;
        }
        let (mut base, mut exp) = if power < 0 {
            let Some(inv) = self.inverse() else { return Self::IDENTITY };
            (inv, power.unsigned_abs().min(1024))
        } else {
            (*self, (power as u32).min(1024))
        };
        let mut acc = Self::IDENTITY;
        while exp > 0 {
            if exp & 1 != 0 {
                acc = acc.after(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.after(&base);
            }
        }
        acc
    }
}

// =============================================================================
// OCAF BINFILE container parser
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColorKind {
    Gen,
    Surf,
    Curv,
}

#[derive(Debug, Clone)]
struct TreeNodeAttr {
    oid: i32,
    father: i32,
    guid: [u8; 16],
}

#[derive(Debug, Clone)]
struct OcafLabel {
    path: Vec<i32>,
    name: Option<String>,
    color: Option<[f32; 4]>,
    length_unit: Option<(String, f64)>,
    tree_nodes: Vec<TreeNodeAttr>,
    shape_stream: Option<(usize, usize)>,
    location: Option<Xf>,
}

struct BinFile {
    labels: Vec<OcafLabel>,
}

fn parse_err(msg: impl Into<String>) -> LoadError {
    LoadError::Parse(format!("xbf: {}", msg.into()))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rd_u8(b: &[u8], p: &mut usize) -> Result<u8, LoadError> {
    let v = *b.get(*p).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p += 1;
    Ok(v)
}

fn rd_u16(b: &[u8], p: &mut usize) -> Result<u16, LoadError> {
    let end = p.checked_add(2).ok_or_else(|| parse_err("offset overflow"))?;
    let s = b.get(*p..end).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p = end;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_i32(b: &[u8], p: &mut usize) -> Result<i32, LoadError> {
    let end = p.checked_add(4).ok_or_else(|| parse_err("offset overflow"))?;
    let s = b.get(*p..end).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p = end;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u32(b: &[u8], p: &mut usize) -> Result<u32, LoadError> {
    let end = p.checked_add(4).ok_or_else(|| parse_err("offset overflow"))?;
    let s = b.get(*p..end).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], p: &mut usize) -> Result<u64, LoadError> {
    let end = p.checked_add(8).ok_or_else(|| parse_err("offset overflow"))?;
    let s = b.get(*p..end).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p = end;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn rd_f32(b: &[u8], p: &mut usize) -> Result<f32, LoadError> {
    let end = p.checked_add(4).ok_or_else(|| parse_err("offset overflow"))?;
    let s = b.get(*p..end).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p = end;
    Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_f64(b: &[u8], p: &mut usize) -> Result<f64, LoadError> {
    let end = p.checked_add(8).ok_or_else(|| parse_err("offset overflow"))?;
    let s = b.get(*p..end).ok_or_else(|| parse_err("unexpected end of file"))?;
    *p = end;
    Ok(f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

fn rd_p3(b: &[u8], p: &mut usize) -> Result<P3, LoadError> {
    Ok([rd_f64(b, p)?, rd_f64(b, p)?, rd_f64(b, p)?])
}

fn skip_bytes(b: &[u8], p: &mut usize, n: usize) -> Result<(), LoadError> {
    let end = p.checked_add(n).ok_or_else(|| parse_err("offset overflow"))?;
    if end > b.len() {
        return Err(parse_err("unexpected end of file"));
    }
    *p = end;
    Ok(())
}

fn decode_utf16le_name(payload: &[u8]) -> Option<String> {
    if payload.len() < 2 {
        return None;
    }
    let mut units = Vec::with_capacity(payload.len() / 2);
    for chunk in payload.as_chunks::<2>().0 {
        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    if units.is_empty() {
        return None;
    }
    let s = String::from_utf16_lossy(&units);
    let trimmed = s.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn parse_binfile(bytes: &[u8]) -> Result<BinFile, LoadError> {
    if !looks_like_xbf(bytes) {
        return Err(parse_err("missing BINFILE header"));
    }
    let st = find_subslice(bytes, b"START_TYPES").ok_or_else(|| parse_err("missing START_TYPES section"))?;
    let et = find_subslice(&bytes[st..], b"END_TYPES")
        .map(|off| st + off)
        .ok_or_else(|| parse_err("missing END_TYPES section"))?;
    if st < 4 || et <= st {
        return Err(parse_err("corrupt type table offsets"));
    }

    let mut p = st - 4;
    let mut types: Vec<String> = Vec::new();
    while p < et {
        let n = rd_u32(bytes, &mut p)? as usize;
        let end = p.checked_add(n).ok_or_else(|| parse_err("type name overflow"))?;
        let slice = bytes.get(p..end).ok_or_else(|| parse_err("truncated type table"))?;
        p = end;
        let name = std::str::from_utf8(slice).unwrap_or("").to_string();
        if name == "START_TYPES" {
            continue;
        }
        if name == "END_TYPES" {
            break;
        }
        types.push(name);
    }
    if types.is_empty() {
        return Err(parse_err("empty OCAF type table"));
    }

    // Root label size (u64) begins 40 bytes after "END_TYPES".
    let root_hdr = et.checked_add(9 + 40).ok_or_else(|| parse_err("root offset overflow"))?;
    let mut pos = root_hdr;
    let root_sz = rd_u64(bytes, &mut pos)?;
    if root_sz < 8 {
        return Err(parse_err("invalid root label size"));
    }
    let root_end = usize::try_from(root_sz)
        .ok()
        .and_then(|s| root_hdr.checked_add(s))
        .ok_or_else(|| parse_err("root label size overflow"))?;
    if root_end > bytes.len() {
        return Err(parse_err(format!("truncated BINFILE root ({root_end} > {} bytes)", bytes.len())));
    }

    let mut labels = Vec::new();
    let mut path_buf = vec![0i32];
    walk_label(bytes, &mut pos, root_end, &types, &mut path_buf, 0, &mut labels)?;
    Ok(BinFile { labels })
}

fn walk_label(
    bytes: &[u8],
    pos: &mut usize,
    limit: usize,
    types: &[String],
    path_buf: &mut Vec<i32>,
    depth: usize,
    out: &mut Vec<OcafLabel>,
) -> Result<(), LoadError> {
    if depth > MAX_LABEL_DEPTH {
        return Err(parse_err("OCAF label hierarchy exceeds maximum depth"));
    }
    let mut label = OcafLabel {
        path: path_buf.clone(),
        name: None,
        color: None,
        length_unit: None,
        tree_nodes: Vec::new(),
        shape_stream: None,
        location: None,
    };

    // Attributes loop (-1 terminates attributes on this label).
    loop {
        if *pos + 4 > limit {
            return Err(parse_err("truncated OCAF attribute list"));
        }
        let tid = rd_i32(bytes, pos)?;
        if tid == -1 {
            break;
        }
        let oid = rd_i32(bytes, pos)?;
        let alen = rd_u32(bytes, pos)? as usize;
        let payload_end = pos.checked_add(alen).ok_or_else(|| parse_err("attribute length overflow"))?;
        if payload_end > limit {
            return Err(parse_err("truncated OCAF attribute payload"));
        }
        let payload = &bytes[*pos..payload_end];
        *pos = payload_end;

        let tname = if tid >= 1 && (tid as usize) <= types.len() { types[tid as usize - 1].as_str() } else { "" };

        // Format 12 direct-streamed attributes have a negative oid and store an
        // inline stream immediately after the attribute header prefixed by its
        // u64 byte length (including the 8-byte length field itself).
        if oid < 0 {
            if *pos + 8 > limit {
                return Err(parse_err("truncated direct-streamed attribute header"));
            }
            let stream_start_hdr = *pos;
            let slen = rd_u64(bytes, pos)?;
            if slen < 8 {
                return Err(parse_err("invalid direct-streamed attribute length"));
            }
            let stream_end = usize::try_from(slen)
                .ok()
                .and_then(|s| stream_start_hdr.checked_add(s))
                .ok_or_else(|| parse_err("direct-streamed attribute overflow"))?;
            if stream_end > limit {
                return Err(parse_err("truncated direct-streamed attribute payload"));
            }
            if tname == "TNaming_NamedShape" {
                label.shape_stream = Some((*pos, stream_end));
            }
            *pos = stream_end;
        }

        match tname {
            "TDataStd_Name" => {
                if label.name.is_none() {
                    label.name = decode_utf16le_name(payload);
                }
            }
            "XCAFDoc_Color" if payload.len() >= 24 => {
                let mut cp = 0usize;
                let r = rd_f64(payload, &mut cp)? as f32;
                let g = rd_f64(payload, &mut cp)? as f32;
                let b = rd_f64(payload, &mut cp)? as f32;
                let a = if payload.len() >= 28 { rd_f32(payload, &mut cp)? } else { 1.0 };
                if r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite() {
                    label.color = Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a.clamp(0.0, 1.0)]);
                }
            }
            "XCAFDoc_LengthUnit" if payload.len() >= 8 => {
                let scale_off = payload.len() - 8;
                let mut sp = scale_off;
                let scale = rd_f64(payload, &mut sp)?;
                let ustr =
                    std::str::from_utf8(&payload[..scale_off]).unwrap_or("").trim_matches('\0').trim().to_string();
                if scale.is_finite() && scale > 0.0 {
                    label.length_unit = Some((ustr, scale));
                }
            }
            "TDataStd_TreeNode" if payload.len() >= 32 => {
                let mut tp = 0usize;
                let father = rd_i32(payload, &mut tp)?;
                let mut guid = [0u8; 16];
                guid.copy_from_slice(&payload[16..32]);
                label.tree_nodes.push(TreeNodeAttr { oid, father, guid });
            }
            "XCAFDoc_Location" if payload.len() >= 96 => {
                let mut lp = payload.len() - 96;
                if let Ok(xf) = read_trsf_12(payload, &mut lp) {
                    label.location = Some(xf);
                }
            }
            _ => {}
        }
    }

    out.push(label);

    // Child labels loop (-2 terminates children on this label).
    loop {
        if *pos + 4 > limit {
            return Err(parse_err("truncated OCAF child label list"));
        }
        let tag = rd_i32(bytes, pos)?;
        if tag == -2 {
            break;
        }
        let child_hdr = *pos;
        let lsz = rd_u64(bytes, pos)?;
        if lsz < 8 {
            return Err(parse_err("invalid child label size"));
        }
        let child_end = usize::try_from(lsz)
            .ok()
            .and_then(|s| child_hdr.checked_add(s))
            .ok_or_else(|| parse_err("child label size overflow"))?;
        if child_end > limit {
            return Err(parse_err("truncated OCAF child label"));
        }
        path_buf.push(tag);
        walk_label(bytes, pos, child_end, types, path_buf, depth + 1, out)?;
        path_buf.pop();
    }
    Ok(())
}

// =============================================================================
// BinTools_ShapeReader v4 parser
// =============================================================================

#[derive(Debug, Clone)]
enum BtCurve {
    Line { o: P3, d: P3 },
    Circle { c: P3, z: P3, x: P3, r: f64 },
    Ellipse { c: P3, z: P3, x: P3, a: f64, b: f64 },
    Parabola { v: P3, z: P3, x: P3, f: f64 },
    Hyperbola { c: P3, z: P3, x: P3, a: f64, b: f64 },
    Nurbs { curve: NurbsCurve<f64>, periodic: bool },
    Trimmed { range: (f64, f64), basis: Box<BtCurve> },
    Offset { dist: f64, dir: P3, basis: Box<BtCurve> },
}

#[derive(Debug, Clone)]
enum BtSurf {
    Plane { o: P3, z: P3, x: P3, left: bool },
    Cylinder { o: P3, z: P3, x: P3, r: f64, left: bool },
    Cone { o: P3, z: P3, x: P3, r: f64, angle: f64, left: bool },
    Sphere { c: P3, z: P3, x: P3, r: f64, left: bool },
    Torus { c: P3, z: P3, x: P3, big: f64, small: f64, left: bool },
    Extrusion { dir: P3, basis: BtCurve },
    Revolution { o: P3, axis: P3, basis: BtCurve },
    Nurbs { surface: NurbsSurface<f64> },
    Trimmed { basis: Box<BtSurf> },
    Offset { dist: f64, basis: Box<BtSurf> },
}

#[derive(Debug, Clone)]
struct BtTri {
    nodes: Vec<P3>,
    tris: Vec<[u32; 3]>,
    normals: Vec<[f32; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShapeKind {
    Compound,
    CompSolid,
    Solid,
    Shell,
    Face,
    Wire,
    Edge,
    Vertex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Orient {
    Forward,
    Reversed,
    Internal,
    External,
}

impl Orient {
    fn from_u8(v: u8) -> Self {
        match v & 3 {
            0 => Self::Forward,
            1 => Self::Reversed,
            2 => Self::Internal,
            _ => Self::External,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ShapeUse {
    tshape: usize,
    loc: Xf,
    orient: Orient,
}

#[derive(Debug, Clone, Copy)]
struct CurveRep {
    curve: usize,
    loc: Xf,
    range: [f64; 2],
}

#[derive(Debug, Clone)]
enum ShapeGeom {
    None,
    Vertex { p: P3 },
    Edge { degenerated: bool, curves: Vec<CurveRep> },
    Face { surface: Option<usize>, loc: Xf, tri: Option<usize> },
}

#[derive(Debug, Clone)]
struct TShape {
    kind: ShapeKind,
    geom: ShapeGeom,
    children: Vec<ShapeUse>,
}

struct BinToolsStore<'a> {
    bytes: &'a [u8],
    locs: Vec<Xf>,
    loc_by_pos: HashMap<usize, usize>,
    curves: Vec<BtCurve>,
    curve_by_pos: HashMap<usize, usize>,
    surfs: Vec<BtSurf>,
    surf_by_pos: HashMap<usize, usize>,
    tris: Vec<BtTri>,
    tri_by_pos: HashMap<usize, usize>,
    tshapes: Vec<TShape>,
    tshape_by_pos: HashMap<usize, usize>,
}

fn read_trsf_12(b: &[u8], p: &mut usize) -> Result<Xf, LoadError> {
    let r00 = rd_f64(b, p)?;
    let r01 = rd_f64(b, p)?;
    let r02 = rd_f64(b, p)?;
    let tx = rd_f64(b, p)?;
    let r10 = rd_f64(b, p)?;
    let r11 = rd_f64(b, p)?;
    let r12 = rd_f64(b, p)?;
    let ty = rd_f64(b, p)?;
    let r20 = rd_f64(b, p)?;
    let r21 = rd_f64(b, p)?;
    let r22 = rd_f64(b, p)?;
    let tz = rd_f64(b, p)?;
    let xf = Xf { r: [[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]], t: [tx, ty, tz] };
    if !xf.r.iter().flatten().chain(xf.t.iter()).all(|v| v.is_finite()) {
        return Err(parse_err("non-finite transform matrix"));
    }
    Ok(xf)
}

impl<'a> BinToolsStore<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            locs: Vec::new(),
            loc_by_pos: HashMap::new(),
            curves: Vec::new(),
            curve_by_pos: HashMap::new(),
            surfs: Vec::new(),
            surf_by_pos: HashMap::new(),
            tris: Vec::new(),
            tri_by_pos: HashMap::new(),
            tshapes: Vec::new(),
            tshape_by_pos: HashMap::new(),
        }
    }

    fn rd_ref(&self, tag: u8, tag_pos: usize, p: &mut usize) -> Result<usize, LoadError> {
        let delta: u64 = match tag {
            1 => rd_u8(self.bytes, p)? as u64,
            2 => rd_u16(self.bytes, p)? as u64,
            3 => rd_u32(self.bytes, p)? as u64,
            4 => rd_u64(self.bytes, p)?,
            _ => return Err(parse_err(format!("invalid BinTools ref tag {tag}"))),
        };
        let d = usize::try_from(delta).map_err(|_| parse_err("BinTools ref delta overflow"))?;
        tag_pos.checked_sub(d).ok_or_else(|| parse_err("BinTools ref target out of bounds"))
    }

    fn rd_loc(&mut self, p: &mut usize, depth: usize) -> Result<Xf, LoadError> {
        if depth > 64 {
            return Err(parse_err("location nesting too deep"));
        }
        let tp = *p;
        let tag = rd_u8(self.bytes, p)?;
        match tag {
            1..=4 => {
                let tgt = self.rd_ref(tag, tp, p)?;
                let idx = *self.loc_by_pos.get(&tgt).ok_or_else(|| parse_err("dangling location reference"))?;
                Ok(self.locs[idx])
            }
            7 => Ok(Xf::IDENTITY),
            6 => {
                let xf = read_trsf_12(self.bytes, p)?;
                let idx = self.locs.len();
                self.locs.push(xf);
                self.loc_by_pos.insert(tp, idx);
                Ok(xf)
            }
            5 => {
                let mut acc = Xf::IDENTITY;
                let mut guard = 0usize;
                loop {
                    guard += 1;
                    if guard > 1024 {
                        return Err(parse_err("unterminated compound location"));
                    }
                    let next = *self.bytes.get(*p).ok_or_else(|| parse_err("truncated compound location"))?;
                    if next == 8 {
                        *p += 1;
                        break;
                    }
                    let item = self.rd_loc(p, depth + 1)?;
                    let power = rd_i32(self.bytes, p)?;
                    acc = acc.after(&item.pow(power));
                }
                let idx = self.locs.len();
                self.locs.push(acc);
                self.loc_by_pos.insert(tp, idx);
                Ok(acc)
            }
            _ => Err(parse_err(format!("unknown location tag {tag} at {tp}"))),
        }
    }

    fn rd_curve3d_body(&mut self, p: &mut usize, depth: usize) -> Result<BtCurve, LoadError> {
        if depth > 32 {
            return Err(parse_err("curve nesting too deep"));
        }
        let ct = rd_u8(self.bytes, p)?;
        match ct {
            1 => {
                let o = rd_p3(self.bytes, p)?;
                let d = rd_p3(self.bytes, p)?;
                Ok(BtCurve::Line { o, d })
            }
            2 => {
                let c = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let _y = rd_p3(self.bytes, p)?;
                let r = rd_f64(self.bytes, p)?;
                Ok(BtCurve::Circle { c, z, x, r })
            }
            3 => {
                let c = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let _y = rd_p3(self.bytes, p)?;
                let a = rd_f64(self.bytes, p)?;
                let b = rd_f64(self.bytes, p)?;
                Ok(BtCurve::Ellipse { c, z, x, a, b })
            }
            4 => {
                let v = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let _y = rd_p3(self.bytes, p)?;
                let f = rd_f64(self.bytes, p)?;
                Ok(BtCurve::Parabola { v, z, x, f })
            }
            5 => {
                let c = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let _y = rd_p3(self.bytes, p)?;
                let a = rd_f64(self.bytes, p)?;
                let b = rd_f64(self.bytes, p)?;
                Ok(BtCurve::Hyperbola { c, z, x, a, b })
            }
            6 => {
                let rat = rd_u8(self.bytes, p)? != 0;
                let np = rd_u16(self.bytes, p)? as usize;
                if np == 0 || np > MAX_POLES {
                    return Err(parse_err("invalid Bezier curve pole count"));
                }
                let mut pts = Vec::with_capacity(np);
                let mut wts = Vec::with_capacity(np);
                for _ in 0..np {
                    pts.push(vec3(rd_p3(self.bytes, p)?));
                    wts.push(if rat { rd_f64(self.bytes, p)? } else { 1.0 });
                }
                let deg = np - 1;
                let knots = KnotVector::clamped_uniform(np, deg);
                let curve = NurbsCurve { degree: deg, control_points: pts, weights: wts, knots };
                Ok(BtCurve::Nurbs { curve, periodic: false })
            }
            7 => {
                let rat = rd_u8(self.bytes, p)? != 0;
                let per = rd_u8(self.bytes, p)? != 0;
                let deg = rd_u16(self.bytes, p)? as usize;
                let np = rd_u32(self.bytes, p)? as usize;
                let nk = rd_u32(self.bytes, p)? as usize;
                if np == 0 || np > MAX_POLES || nk == 0 || nk > MAX_POLES || deg == 0 {
                    return Err(parse_err("invalid BSpline curve dimensions"));
                }
                let mut pts = Vec::with_capacity(np);
                let mut wts = Vec::with_capacity(np);
                for _ in 0..np {
                    pts.push(vec3(rd_p3(self.bytes, p)?));
                    wts.push(if rat { rd_f64(self.bytes, p)? } else { 1.0 });
                }
                let mut raw_knots = Vec::with_capacity(nk);
                for _ in 0..nk {
                    let k = rd_f64(self.bytes, p)?;
                    let m = rd_i32(self.bytes, p)?;
                    if !(0..=1000).contains(&m) {
                        return Err(parse_err("invalid BSpline knot multiplicity"));
                    }
                    raw_knots.push((k, m as usize));
                }
                let curve = build_nurbs_curve(deg, pts, wts, &raw_knots, per)?;
                Ok(BtCurve::Nurbs { curve, periodic: per })
            }
            8 => {
                let t0 = rd_f64(self.bytes, p)?;
                let t1 = rd_f64(self.bytes, p)?;
                let basis = self.rd_curve3d_body(p, depth + 1)?;
                Ok(BtCurve::Trimmed { range: (t0, t1), basis: Box::new(basis) })
            }
            9 => {
                let dist = rd_f64(self.bytes, p)?;
                let dir = rd_p3(self.bytes, p)?;
                let basis = self.rd_curve3d_body(p, depth + 1)?;
                Ok(BtCurve::Offset { dist, dir, basis: Box::new(basis) })
            }
            _ => Err(parse_err(format!("unknown Curve3d type {ct}"))),
        }
    }

    fn rd_curve3d(&mut self, p: &mut usize) -> Result<Option<usize>, LoadError> {
        let tp = *p;
        let tag = rd_u8(self.bytes, p)?;
        match tag {
            1..=4 => {
                let tgt = self.rd_ref(tag, tp, p)?;
                let idx = *self.curve_by_pos.get(&tgt).ok_or_else(|| parse_err("dangling Curve3d reference"))?;
                Ok(Some(idx))
            }
            10 => Ok(None),
            9 => {
                let c = self.rd_curve3d_body(p, 0)?;
                let idx = self.curves.len();
                self.curves.push(c);
                self.curve_by_pos.insert(tp, idx);
                Ok(Some(idx))
            }
            _ => Err(parse_err(format!("unknown Curve3d tag {tag} at {tp}"))),
        }
    }

    fn skip_curve2d_body(&self, p: &mut usize, depth: usize) -> Result<(), LoadError> {
        if depth > 32 {
            return Err(parse_err("Curve2d nesting too deep"));
        }
        let ct = rd_u8(self.bytes, p)?;
        match ct {
            1 => skip_bytes(self.bytes, p, 4 * 8),
            2 | 4 => skip_bytes(self.bytes, p, 7 * 8),
            3 | 5 => skip_bytes(self.bytes, p, 8 * 8),
            6 => {
                let rat = rd_u8(self.bytes, p)? != 0;
                let np = rd_u16(self.bytes, p)? as usize;
                let stride = if rat { 3 * 8 } else { 2 * 8 };
                skip_bytes(self.bytes, p, np.checked_mul(stride).ok_or_else(|| parse_err("Curve2d overflow"))?)
            }
            7 => {
                let rat = rd_u8(self.bytes, p)? != 0;
                let _per = rd_u8(self.bytes, p)?;
                let _deg = rd_u16(self.bytes, p)?;
                let np = rd_u32(self.bytes, p)? as usize;
                let nk = rd_u32(self.bytes, p)? as usize;
                let pbytes = np
                    .checked_mul(if rat { 3 * 8 } else { 2 * 8 })
                    .ok_or_else(|| parse_err("Curve2d pole overflow"))?;
                let kbytes = nk.checked_mul(12).ok_or_else(|| parse_err("Curve2d knot overflow"))?;
                skip_bytes(self.bytes, p, pbytes.checked_add(kbytes).ok_or_else(|| parse_err("Curve2d overflow"))?)
            }
            8 => {
                skip_bytes(self.bytes, p, 16)?;
                self.skip_curve2d_body(p, depth + 1)
            }
            9 => {
                skip_bytes(self.bytes, p, 8)?;
                self.skip_curve2d_body(p, depth + 1)
            }
            _ => Err(parse_err(format!("unknown Curve2d type {ct}"))),
        }
    }

    fn skip_curve2d(&self, p: &mut usize) -> Result<(), LoadError> {
        let tp = *p;
        let tag = rd_u8(self.bytes, p)?;
        match tag {
            1..=4 => {
                let _ = self.rd_ref(tag, tp, p)?;
                Ok(())
            }
            12 => Ok(()),
            11 => self.skip_curve2d_body(p, 0),
            _ => Err(parse_err(format!("unknown Curve2d tag {tag} at {tp}"))),
        }
    }

    fn rd_surface_body(&mut self, p: &mut usize, depth: usize) -> Result<BtSurf, LoadError> {
        if depth > 32 {
            return Err(parse_err("surface nesting too deep"));
        }
        let st = rd_u8(self.bytes, p)?;
        match st {
            1 => {
                let o = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let y = rd_p3(self.bytes, p)?;
                let left = dot(cross(x, y), z) < 0.0;
                Ok(BtSurf::Plane { o, z, x, left })
            }
            2 => {
                let o = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let y = rd_p3(self.bytes, p)?;
                let r = rd_f64(self.bytes, p)?;
                let left = dot(cross(x, y), z) < 0.0;
                Ok(BtSurf::Cylinder { o, z, x, r, left })
            }
            3 => {
                let o = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let y = rd_p3(self.bytes, p)?;
                let r = rd_f64(self.bytes, p)?;
                let angle = rd_f64(self.bytes, p)?;
                let left = dot(cross(x, y), z) < 0.0;
                Ok(BtSurf::Cone { o, z, x, r, angle, left })
            }
            4 => {
                let c = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let y = rd_p3(self.bytes, p)?;
                let r = rd_f64(self.bytes, p)?;
                let left = dot(cross(x, y), z) < 0.0;
                Ok(BtSurf::Sphere { c, z, x, r, left })
            }
            5 => {
                let c = rd_p3(self.bytes, p)?;
                let z = rd_p3(self.bytes, p)?;
                let x = rd_p3(self.bytes, p)?;
                let y = rd_p3(self.bytes, p)?;
                let big = rd_f64(self.bytes, p)?;
                let small = rd_f64(self.bytes, p)?;
                let left = dot(cross(x, y), z) < 0.0;
                Ok(BtSurf::Torus { c, z, x, big, small, left })
            }
            6 => {
                let dir = rd_p3(self.bytes, p)?;
                let basis = self.rd_curve3d_body(p, depth + 1)?;
                Ok(BtSurf::Extrusion { dir, basis })
            }
            7 => {
                let o = rd_p3(self.bytes, p)?;
                let axis = rd_p3(self.bytes, p)?;
                let basis = self.rd_curve3d_body(p, depth + 1)?;
                Ok(BtSurf::Revolution { o, axis, basis })
            }
            8 => {
                let urat = rd_u8(self.bytes, p)? != 0;
                let vrat = rd_u8(self.bytes, p)? != 0;
                let nu = rd_u16(self.bytes, p)? as usize;
                let nv = rd_u16(self.bytes, p)? as usize;
                let total = nu.checked_mul(nv).ok_or_else(|| parse_err("Bezier surface overflow"))?;
                if nu < 2 || nv < 2 || total > MAX_POLES {
                    return Err(parse_err("invalid Bezier surface grid"));
                }
                let rat = urat || vrat;
                let mut pts = Vec::with_capacity(total);
                let mut wts = Vec::with_capacity(total);
                for _ in 0..total {
                    pts.push(vec3(rd_p3(self.bytes, p)?));
                    wts.push(if rat { rd_f64(self.bytes, p)? } else { 1.0 });
                }
                let surface = NurbsSurface {
                    degree_u: nu - 1,
                    degree_v: nv - 1,
                    count_u: nu,
                    count_v: nv,
                    control_points: pts,
                    weights: wts,
                    knots_u: KnotVector::clamped_uniform(nu, nu - 1),
                    knots_v: KnotVector::clamped_uniform(nv, nv - 1),
                };
                Ok(BtSurf::Nurbs { surface })
            }
            9 => {
                let urat = rd_u8(self.bytes, p)? != 0;
                let vrat = rd_u8(self.bytes, p)? != 0;
                let uper = rd_u8(self.bytes, p)? != 0;
                let vper = rd_u8(self.bytes, p)? != 0;
                let udeg = rd_u16(self.bytes, p)? as usize;
                let vdeg = rd_u16(self.bytes, p)? as usize;
                let nu = rd_u32(self.bytes, p)? as usize;
                let nv = rd_u32(self.bytes, p)? as usize;
                let nuk = rd_u32(self.bytes, p)? as usize;
                let nvk = rd_u32(self.bytes, p)? as usize;
                let total = nu.checked_mul(nv).ok_or_else(|| parse_err("BSpline surface overflow"))?;
                if nu == 0 || nv == 0 || total > MAX_POLES || nuk > MAX_POLES || nvk > MAX_POLES {
                    return Err(parse_err("invalid BSpline surface dimensions"));
                }
                let rat = urat || vrat;
                let mut pts = Vec::with_capacity(total);
                let mut wts = Vec::with_capacity(total);
                for _ in 0..total {
                    pts.push(vec3(rd_p3(self.bytes, p)?));
                    wts.push(if rat { rd_f64(self.bytes, p)? } else { 1.0 });
                }
                let mut uknots = Vec::with_capacity(nuk);
                for _ in 0..nuk {
                    let k = rd_f64(self.bytes, p)?;
                    let m = rd_i32(self.bytes, p)?;
                    if !(0..=1000).contains(&m) {
                        return Err(parse_err("invalid BSpline surface u-knot multiplicity"));
                    }
                    uknots.push((k, m as usize));
                }
                let mut vknots = Vec::with_capacity(nvk);
                for _ in 0..nvk {
                    let k = rd_f64(self.bytes, p)?;
                    let m = rd_i32(self.bytes, p)?;
                    if !(0..=1000).contains(&m) {
                        return Err(parse_err("invalid BSpline surface v-knot multiplicity"));
                    }
                    vknots.push((k, m as usize));
                }
                let surface = build_nurbs_surface(udeg, vdeg, nu, nv, pts, wts, &uknots, &vknots, uper, vper)?;
                Ok(BtSurf::Nurbs { surface })
            }
            10 => {
                skip_bytes(self.bytes, p, 32)?;
                let basis = self.rd_surface_body(p, depth + 1)?;
                Ok(BtSurf::Trimmed { basis: Box::new(basis) })
            }
            11 => {
                let dist = rd_f64(self.bytes, p)?;
                let basis = self.rd_surface_body(p, depth + 1)?;
                Ok(BtSurf::Offset { dist, basis: Box::new(basis) })
            }
            _ => Err(parse_err(format!("unknown Surface type {st}"))),
        }
    }

    fn rd_surface(&mut self, p: &mut usize) -> Result<Option<usize>, LoadError> {
        let tp = *p;
        let tag = rd_u8(self.bytes, p)?;
        match tag {
            1..=4 => {
                let tgt = self.rd_ref(tag, tp, p)?;
                let idx = *self.surf_by_pos.get(&tgt).ok_or_else(|| parse_err("dangling Surface reference"))?;
                Ok(Some(idx))
            }
            14 => Ok(None),
            13 => {
                let s = self.rd_surface_body(p, 0)?;
                let idx = self.surfs.len();
                self.surfs.push(s);
                self.surf_by_pos.insert(tp, idx);
                Ok(Some(idx))
            }
            _ => Err(parse_err(format!("unknown Surface tag {tag} at {tp}"))),
        }
    }

    fn rd_tri(&mut self, p: &mut usize) -> Result<Option<usize>, LoadError> {
        let tp = *p;
        let tag = rd_u8(self.bytes, p)?;
        match tag {
            1..=4 => {
                let tgt = self.rd_ref(tag, tp, p)?;
                let idx = *self.tri_by_pos.get(&tgt).ok_or_else(|| parse_err("dangling Triangulation reference"))?;
                Ok(Some(idx))
            }
            0 | 10 | 20 => Ok(None),
            15 | 19 => {
                let nn = rd_u32(self.bytes, p)? as usize;
                let nt = rd_u32(self.bytes, p)? as usize;
                let has_uv = rd_u8(self.bytes, p)? != 0;
                let has_n = rd_u8(self.bytes, p)? != 0;
                let _deflection = rd_f64(self.bytes, p)?;
                if nn > 10_000_000 || nt > 20_000_000 {
                    return Err(parse_err("triangulation size exceeds safety cap"));
                }
                let mut nodes = Vec::with_capacity(nn);
                for _ in 0..nn {
                    nodes.push(rd_p3(self.bytes, p)?);
                }
                if has_uv {
                    skip_bytes(self.bytes, p, nn.checked_mul(16).ok_or_else(|| parse_err("tri UV overflow"))?)?;
                }
                let mut tris = Vec::with_capacity(nt);
                for _ in 0..nt {
                    let a = rd_i32(self.bytes, p)?;
                    let b = rd_i32(self.bytes, p)?;
                    let c = rd_i32(self.bytes, p)?;
                    if a >= 1 && b >= 1 && c >= 1 && (a as usize) <= nn && (b as usize) <= nn && (c as usize) <= nn {
                        tris.push([(a - 1) as u32, (b - 1) as u32, (c - 1) as u32]);
                    }
                }
                let mut normals = Vec::new();
                if has_n {
                    normals.reserve(nn);
                    for _ in 0..nn {
                        let nx = rd_f32(self.bytes, p)?;
                        let ny = rd_f32(self.bytes, p)?;
                        let nz = rd_f32(self.bytes, p)?;
                        normals.push([nx, ny, nz]);
                    }
                }
                let idx = self.tris.len();
                self.tris.push(BtTri { nodes, tris, normals });
                self.tri_by_pos.insert(tp, idx);
                Ok(Some(idx))
            }
            _ => Err(parse_err(format!("unknown Triangulation tag {tag} at {tp}"))),
        }
    }

    fn rd_shape(&mut self, p: &mut usize, limit: usize, depth: usize) -> Result<Option<ShapeUse>, LoadError> {
        if depth > 128 {
            return Err(parse_err("shape hierarchy exceeds maximum depth"));
        }
        if *p >= limit {
            return Err(parse_err("unexpected end of shape stream"));
        }
        let tp = *p;
        let tag = rd_u8(self.bytes, p)?;
        if (1..=4).contains(&tag) {
            let tgt = self.rd_ref(tag, tp, p)?;
            let loc = self.rd_loc(p, 0)?;
            let orient = Orient::from_u8(rd_u8(self.bytes, p)?);
            let tshape = *self.tshape_by_pos.get(&tgt).ok_or_else(|| parse_err("dangling Shape reference"))?;
            return Ok(Some(ShapeUse { tshape, loc, orient }));
        }
        if tag == 198 {
            return Ok(None);
        }
        if !(200..232).contains(&tag) {
            return Err(parse_err(format!("invalid Shape tag {tag} at {tp}")));
        }
        let kind = match (tag - 200) / 4 {
            0 => ShapeKind::Compound,
            1 => ShapeKind::CompSolid,
            2 => ShapeKind::Solid,
            3 => ShapeKind::Shell,
            4 => ShapeKind::Face,
            5 => ShapeKind::Wire,
            6 => ShapeKind::Edge,
            _ => ShapeKind::Vertex,
        };
        let orient = Orient::from_u8((tag - 200) % 4);
        let loc = self.rd_loc(p, 0)?;

        let geom = match kind {
            ShapeKind::Vertex => {
                let _tol = rd_f64(self.bytes, p)?;
                let pos = rd_p3(self.bytes, p)?;
                loop {
                    let rt = rd_u8(self.bytes, p)?;
                    match rt {
                        0 => break,
                        1 => {
                            skip_bytes(self.bytes, p, 8)?;
                            let _ = self.rd_curve3d(p)?;
                            let _ = self.rd_loc(p, 0)?;
                        }
                        2 => {
                            skip_bytes(self.bytes, p, 8)?;
                            self.skip_curve2d(p)?;
                            let _ = self.rd_surface(p)?;
                            let _ = self.rd_loc(p, 0)?;
                        }
                        3 => {
                            skip_bytes(self.bytes, p, 16)?;
                            let _ = self.rd_surface(p)?;
                            let _ = self.rd_loc(p, 0)?;
                        }
                        _ => return Err(parse_err(format!("unknown Vertex rep {rt}"))),
                    }
                }
                let _flags = rd_u8(self.bytes, p)?;
                ShapeGeom::Vertex { p: pos }
            }
            ShapeKind::Edge => {
                let _tol = rd_f64(self.bytes, p)?;
                let eflags = rd_u8(self.bytes, p)?;
                let degenerated = (eflags & 0x04) != 0;
                let mut curves = Vec::new();
                loop {
                    let rt = rd_u8(self.bytes, p)?;
                    match rt {
                        0 => break,
                        1 => {
                            let c = self.rd_curve3d(p)?;
                            let cloc = self.rd_loc(p, 0)?;
                            let first = rd_f64(self.bytes, p)?;
                            let last = rd_f64(self.bytes, p)?;
                            if let Some(curve) = c {
                                curves.push(CurveRep { curve, loc: cloc, range: [first, last] });
                            }
                        }
                        2 => {
                            self.skip_curve2d(p)?;
                            let _ = self.rd_surface(p)?;
                            let _ = self.rd_loc(p, 0)?;
                            skip_bytes(self.bytes, p, 16)?;
                        }
                        3 => {
                            self.skip_curve2d(p)?;
                            self.skip_curve2d(p)?;
                            let _cont = rd_u8(self.bytes, p)?;
                            let _ = self.rd_surface(p)?;
                            let _ = self.rd_loc(p, 0)?;
                            skip_bytes(self.bytes, p, 16)?;
                        }
                        4 => {
                            let _cont = rd_u8(self.bytes, p)?;
                            let _ = self.rd_surface(p)?;
                            let _ = self.rd_loc(p, 0)?;
                            let _ = self.rd_surface(p)?;
                            let _ = self.rd_loc(p, 0)?;
                        }
                        _ => return Err(parse_err(format!("unknown Edge rep {rt}"))),
                    }
                }
                let _flags = rd_u8(self.bytes, p)?;
                ShapeGeom::Edge { degenerated, curves }
            }
            ShapeKind::Face => {
                let _nat_rest = rd_u8(self.bytes, p)?;
                let _tol = rd_f64(self.bytes, p)?;
                let surface = self.rd_surface(p)?;
                let sloc = self.rd_loc(p, 0)?;
                let tri = self.rd_tri(p)?;
                let _flags = rd_u8(self.bytes, p)?;
                ShapeGeom::Face { surface, loc: sloc, tri }
            }
            _ => {
                let _flags = rd_u8(self.bytes, p)?;
                ShapeGeom::None
            }
        };

        // Reserve TShape index before parsing children (children may reference earlier entities).
        let idx = self.tshapes.len();
        self.tshapes.push(TShape { kind, geom, children: Vec::new() });
        self.tshape_by_pos.insert(tp, idx);

        let mut children = Vec::new();
        loop {
            if *p >= limit {
                return Err(parse_err("unterminated shape children"));
            }
            if self.bytes[*p] == 199 {
                *p += 1;
                break;
            }
            if let Some(child) = self.rd_shape(p, limit, depth + 1)? {
                children.push(child);
            }
        }
        self.tshapes[idx].children = children;
        Ok(Some(ShapeUse { tshape: idx, loc, orient }))
    }
}

// =============================================================================
// NURBS helpers (periodic unwrapping + knot insertion trimming + arcs)
// =============================================================================

fn expand_knots(
    raw: &[(f64, usize)],
    periodic: bool,
    deg: usize,
    n_poles: usize,
) -> Result<(Vec<f64>, usize), LoadError> {
    if !periodic {
        let mut out = Vec::new();
        for &(k, m) in raw {
            for _ in 0..m {
                out.push(k);
            }
        }
        if out.len() != n_poles + deg + 1 {
            return Err(parse_err(format!("BSpline knot count mismatch ({} != {} + {} + 1)", out.len(), n_poles, deg)));
        }
        return Ok((out, n_poles));
    }
    // Periodic BSpline: unwrap by repeating the first `deg` poles and extending knots.
    if raw.len() < 2 {
        return Err(parse_err("periodic BSpline needs at least 2 distinct knots"));
    }
    let period = raw.last().unwrap().0 - raw[0].0;
    if !period.is_finite() || period <= 0.0 {
        return Err(parse_err("invalid periodic BSpline period"));
    }
    let mut base = Vec::new();
    for &(k, m) in raw {
        for _ in 0..m {
            base.push(k);
        }
    }
    let m0 = raw[0].1;
    let m_last = raw.last().unwrap().1;
    let pad_left = deg.saturating_add(1).saturating_sub(m0);
    let pad_right = deg.saturating_add(1).saturating_sub(m_last);
    let mut full = Vec::with_capacity(base.len() + pad_left + pad_right);
    let interior_end = base.len().saturating_sub(m_last);
    full.extend(base[interior_end.saturating_sub(pad_left)..interior_end].iter().map(|k| k - period));
    full.extend_from_slice(&base);
    full.extend(base[m0.min(base.len())..(m0 + pad_right).min(base.len())].iter().map(|k| k + period));
    let unwrapped_poles = full.len().saturating_sub(deg + 1);
    Ok((full, unwrapped_poles))
}

fn build_nurbs_curve(
    deg: usize,
    mut pts: Vec<Vec3<f64>>,
    mut wts: Vec<f64>,
    raw_knots: &[(f64, usize)],
    periodic: bool,
) -> Result<NurbsCurve<f64>, LoadError> {
    let (knots, target_poles) = expand_knots(raw_knots, periodic, deg, pts.len())?;
    let orig = pts.len();
    while pts.len() < target_poles {
        let i = pts.len() % orig;
        pts.push(pts[i]);
        wts.push(wts[i]);
    }
    if pts.len() != target_poles {
        return Err(parse_err("BSpline pole count mismatch"));
    }
    let kv = KnotVector::new(knots).map_err(|e| parse_err(e.to_string()))?;
    Ok(NurbsCurve { degree: deg, control_points: pts, weights: wts, knots: kv })
}

#[allow(clippy::too_many_arguments)]
fn build_nurbs_surface(
    udeg: usize,
    vdeg: usize,
    nu: usize,
    nv: usize,
    pts: Vec<Vec3<f64>>,
    wts: Vec<f64>,
    uknots: &[(f64, usize)],
    vknots: &[(f64, usize)],
    uper: bool,
    vper: bool,
) -> Result<NurbsSurface<f64>, LoadError> {
    let (uk, target_u) = expand_knots(uknots, uper, udeg, nu)?;
    let (vk, target_v) = expand_knots(vknots, vper, vdeg, nv)?;
    let mut new_pts = Vec::with_capacity(target_u * target_v);
    let mut new_wts = Vec::with_capacity(target_u * target_v);
    for u in 0..target_u {
        let su = u % nu;
        for v in 0..target_v {
            let sv = v % nv;
            let idx = su * nv + sv;
            new_pts.push(pts[idx]);
            new_wts.push(wts[idx]);
        }
    }
    let knots_u = KnotVector::new(uk).map_err(|e| parse_err(e.to_string()))?;
    let knots_v = KnotVector::new(vk).map_err(|e| parse_err(e.to_string()))?;
    Ok(NurbsSurface {
        degree_u: udeg,
        degree_v: vdeg,
        count_u: target_u,
        count_v: target_v,
        control_points: new_pts,
        weights: new_wts,
        knots_u,
        knots_v,
    })
}

fn polyline_nurbs(pts: &[P3]) -> Option<NurbsCurve<f64>> {
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len();
    let control_points: Vec<Vec3<f64>> = pts.iter().map(|&p| vec3(p)).collect();
    let weights = vec![1.0; n];
    let knots = KnotVector::clamped_uniform(n, 1);
    Some(NurbsCurve { degree: 1, control_points, weights, knots })
}

fn frame(z: P3, x: P3) -> Option<(P3, P3, P3)> {
    let z = unit(z)?;
    let x = sub(x, scl(z, dot(x, z)));
    let x = unit(x).unwrap_or_else(|| perp(z));
    Some((z, x, cross(z, x)))
}

fn eval_curve(c: &BtCurve, t: f64) -> Option<P3> {
    let p = match c {
        BtCurve::Line { o, d } => add(*o, scl(*d, t)),
        BtCurve::Circle { c, z, x, r } => {
            let (_, x, y) = frame(*z, *x)?;
            add(*c, scl(add(scl(x, t.cos()), scl(y, t.sin())), *r))
        }
        BtCurve::Ellipse { c, z, x, a, b } => {
            let (_, x, y) = frame(*z, *x)?;
            add(*c, add(scl(x, a * t.cos()), scl(y, b * t.sin())))
        }
        BtCurve::Parabola { v, z, x, f } => {
            if f.abs() < 1e-300 {
                return None;
            }
            let (_, x, y) = frame(*z, *x)?;
            add(*v, add(scl(x, t * t / (4.0 * f)), scl(y, t)))
        }
        BtCurve::Hyperbola { c, z, x, a, b } => {
            let (_, x, y) = frame(*z, *x)?;
            add(*c, add(scl(x, a * t.cosh()), scl(y, b * t.sinh())))
        }
        BtCurve::Nurbs { curve, periodic } => {
            let (d0, d1) = curve.domain();
            let u = if *periodic && d1 > d0 { d0 + (t - d0).rem_euclid(d1 - d0) } else { t.clamp(d0, d1) };
            p3(curve.evaluate(u))
        }
        BtCurve::Trimmed { basis, .. } => eval_curve(basis, t)?,
        BtCurve::Offset { dist, dir, basis } => {
            let p = eval_curve(basis, t)?;
            let h = 1e-6;
            let tang = sub(eval_curve(basis, t + h)?, eval_curve(basis, t - h)?);
            let n = unit(cross(*dir, tang))?;
            add(p, scl(n, *dist))
        }
    };
    finite(p).then_some(p)
}

fn put_curve(c: &BtCurve, m: &Xf) -> BtCurve {
    if m.is_identity() {
        return c.clone();
    }
    let s = m.scale();
    match c {
        BtCurve::Line { o, d } => BtCurve::Line { o: m.point(*o), d: m.vector(*d) },
        BtCurve::Circle { c, z, x, r } => {
            BtCurve::Circle { c: m.point(*c), z: m.vector(*z), x: m.vector(*x), r: r * s }
        }
        BtCurve::Ellipse { c, z, x, a, b } => {
            BtCurve::Ellipse { c: m.point(*c), z: m.vector(*z), x: m.vector(*x), a: a * s, b: b * s }
        }
        BtCurve::Parabola { v, z, x, f } => {
            BtCurve::Parabola { v: m.point(*v), z: m.vector(*z), x: m.vector(*x), f: f * s }
        }
        BtCurve::Hyperbola { c, z, x, a, b } => {
            BtCurve::Hyperbola { c: m.point(*c), z: m.vector(*z), x: m.vector(*x), a: a * s, b: b * s }
        }
        BtCurve::Nurbs { curve, periodic } => {
            let mut n = curve.clone();
            for pt in &mut n.control_points {
                *pt = vec3(m.point(p3(*pt)));
            }
            BtCurve::Nurbs { curve: n, periodic: *periodic }
        }
        BtCurve::Trimmed { range, basis } => BtCurve::Trimmed { range: *range, basis: Box::new(put_curve(basis, m)) },
        BtCurve::Offset { dist, dir, basis } => {
            BtCurve::Offset { dist: dist * s, dir: m.vector(*dir), basis: Box::new(put_curve(basis, m)) }
        }
    }
}

fn put_surf(sf: &BtSurf, m: &Xf) -> BtSurf {
    if m.is_identity() {
        return sf.clone();
    }
    let s = m.scale();
    let mirror = m.det() < 0.0;
    match sf {
        BtSurf::Plane { o, z, x, left } => {
            BtSurf::Plane { o: m.point(*o), z: m.vector(*z), x: m.vector(*x), left: *left ^ mirror }
        }
        BtSurf::Cylinder { o, z, x, r, left } => {
            BtSurf::Cylinder { o: m.point(*o), z: m.vector(*z), x: m.vector(*x), r: r * s, left: *left ^ mirror }
        }
        BtSurf::Cone { o, z, x, r, angle, left } => BtSurf::Cone {
            o: m.point(*o),
            z: m.vector(*z),
            x: m.vector(*x),
            r: r * s,
            angle: *angle,
            left: *left ^ mirror,
        },
        BtSurf::Sphere { c, z, x, r, left } => {
            BtSurf::Sphere { c: m.point(*c), z: m.vector(*z), x: m.vector(*x), r: r * s, left: *left ^ mirror }
        }
        BtSurf::Torus { c, z, x, big, small, left } => BtSurf::Torus {
            c: m.point(*c),
            z: m.vector(*z),
            x: m.vector(*x),
            big: big * s,
            small: small * s,
            left: *left ^ mirror,
        },
        BtSurf::Extrusion { dir, basis } => BtSurf::Extrusion { dir: m.vector(*dir), basis: put_curve(basis, m) },
        BtSurf::Revolution { o, axis, basis } => {
            BtSurf::Revolution { o: m.point(*o), axis: m.vector(*axis), basis: put_curve(basis, m) }
        }
        BtSurf::Nurbs { surface } => {
            let mut n = surface.clone();
            for pt in &mut n.control_points {
                *pt = vec3(m.point(p3(*pt)));
            }
            BtSurf::Nurbs { surface: n }
        }
        BtSurf::Trimmed { basis } => BtSurf::Trimmed { basis: Box::new(put_surf(basis, m)) },
        BtSurf::Offset { dist, basis } => BtSurf::Offset { dist: dist * s, basis: Box::new(put_surf(basis, m)) },
    }
}

fn placed_edge_curve(c: &BtCurve, t0: f64, t1: f64, m: &Xf) -> Option<(BrepCurve<f64>, bool)> {
    let pc = put_curve(c, m);
    let make_curve = |curve: &BtCurve, f: f64, l: f64| -> Option<(BrepCurve<f64>, bool)> {
        match curve {
            BtCurve::Line { o, d } => {
                let a = add(*o, scl(*d, f));
                let b = add(*o, scl(*d, l));
                if !finite(a) || !finite(b) {
                    return None;
                }
                let deg = dist(a, b) <= 1e-9;
                Some((BrepCurve::Line { start: vec3(a), end: vec3(b) }, deg))
            }
            BtCurve::Circle { c, z, x, r } => {
                let (z, x, y) = frame(*z, *x)?;
                let sweep = l - f;
                if !sweep.is_finite() || !r.is_finite() || *r <= 0.0 {
                    return None;
                }
                let deg = sweep.abs() <= 1e-12 || *r <= 1e-9;
                let mut axis = z;
                if sweep < 0.0 {
                    axis = scl(axis, -1.0);
                }
                let n = vec3(axis);
                let u = n.any_perpendicular();
                let v = n.cross(u);
                let start = add(*c, scl(add(scl(x, f.cos()), scl(y, f.sin())), *r));
                let end = add(*c, scl(add(scl(x, l.cos()), scl(y, l.sin())), *r));
                let centre = vec3(*c);
                let angle_of = |pt: P3| {
                    let d = vec3(pt) - centre;
                    d.dot(v).atan2(d.dot(u))
                };
                let a0 = angle_of(start);
                let full = sweep.abs() >= TAU - 1e-9;
                let span = if full { TAU } else { (angle_of(end) - a0).rem_euclid(TAU) };
                Some((BrepCurve::Circle { centre, axis: n, radius: *r, range: (a0, a0 + span) }, deg))
            }
            BtCurve::Trimmed { basis, .. } => {
                // Use the edge's own [f, l] range on the basis.
                let pts: Option<Vec<P3>> = (0..=24).map(|i| eval_curve(basis, f + (l - f) * i as f64 / 24.0)).collect();
                let pts = pts?;
                let deg = pts.windows(2).all(|w| dist(w[0], w[1]) <= 1e-9);
                Some((BrepCurve::Nurbs(polyline_nurbs(&pts)?), deg))
            }
            _ => {
                let n = 32usize;
                let pts: Option<Vec<P3>> =
                    (0..=n).map(|i| eval_curve(curve, f + (l - f) * i as f64 / n as f64)).collect();
                let pts = pts?;
                let deg = pts.windows(2).all(|w| dist(w[0], w[1]) <= 1e-9);
                Some((BrepCurve::Nurbs(polyline_nurbs(&pts)?), deg))
            }
        }
    };
    make_curve(&pc, t0, t1)
}

fn make_brep_surface(sf: &BtSurf, m: &Xf, hint: &[P3]) -> Option<(Surface<f64>, bool)> {
    let ps = put_surf(sf, m);
    convert_surface(&ps, hint)
}

fn convert_surface(sf: &BtSurf, hint: &[P3]) -> Option<(Surface<f64>, bool)> {
    match sf {
        BtSurf::Plane { o, z, left, .. } => {
            let n = unit(*z)?;
            Some((Surface::Plane { origin: vec3(*o), normal: vec3(n) }, *left))
        }
        BtSurf::Cylinder { o, z, r, left, .. } => {
            if !r.is_finite() || *r <= 0.0 {
                return None;
            }
            let a = unit(*z)?;
            Some((Surface::Cylinder { origin: vec3(*o), axis: vec3(a), radius: *r }, *left))
        }
        BtSurf::Cone { o, z, r, angle, left, .. } => {
            let a = unit(*z)?;
            let tan_a = angle.tan();
            if !tan_a.is_finite() || tan_a.abs() < 1e-12 {
                return None;
            }
            let apex = sub(*o, scl(a, *r / tan_a));
            let (axis, flip_cone) = if *angle < 0.0 { (scl(a, -1.0), true) } else { (a, false) };
            Some((Surface::Cone { apex: vec3(apex), axis: vec3(axis), half_angle: angle.abs() }, *left ^ flip_cone))
        }
        BtSurf::Sphere { c, r, left, .. } => {
            if !r.is_finite() || *r <= 0.0 {
                return None;
            }
            Some((Surface::Sphere { centre: vec3(*c), radius: *r }, *left))
        }
        BtSurf::Torus { c, z, big, small, left, .. } => {
            if !big.is_finite() || !small.is_finite() || *big <= 0.0 || *small <= 0.0 {
                return None;
            }
            let a = unit(*z)?;
            Some((Surface::Torus { centre: vec3(*c), axis: vec3(a), major_radius: *big, minor_radius: *small }, *left))
        }
        BtSurf::Nurbs { surface } => Some((Surface::Nurbs(surface.clone()), false)),
        BtSurf::Trimmed { basis } => convert_surface(basis, hint),
        BtSurf::Offset { dist, basis } => {
            let (s, flip) = convert_surface(basis, hint)?;
            let d = if flip { -*dist } else { *dist };
            match s {
                Surface::Plane { origin, normal } => {
                    Some((Surface::Plane { origin: origin + normal * d, normal }, flip))
                }
                Surface::Cylinder { origin, axis, radius } if radius + d > 0.0 => {
                    Some((Surface::Cylinder { origin, axis, radius: radius + d }, flip))
                }
                Surface::Sphere { centre, radius } if radius + d > 0.0 => {
                    Some((Surface::Sphere { centre, radius: radius + d }, flip))
                }
                Surface::Torus { centre, axis, major_radius, minor_radius } if minor_radius + d > 0.0 => {
                    Some((Surface::Torus { centre, axis, major_radius, minor_radius: minor_radius + d }, flip))
                }
                _ => None,
            }
        }
        BtSurf::Extrusion { dir, basis } => {
            let d = unit(*dir)?;
            match basis {
                BtCurve::Line { o, d: ld } => {
                    let n = unit(cross(*ld, d))?;
                    Some((Surface::Plane { origin: vec3(*o), normal: vec3(n) }, false))
                }
                BtCurve::Circle { c, z, r, .. } => {
                    let cz = unit(*z)?;
                    if dot(cz, d).abs() > 1.0 - 1e-6 && *r > 0.0 {
                        Some((Surface::Cylinder { origin: vec3(*c), axis: vec3(cz), radius: *r }, dot(cz, d) < 0.0))
                    } else {
                        extrude_nurbs(basis, d, hint)
                    }
                }
                _ => extrude_nurbs(basis, d, hint),
            }
        }
        BtSurf::Revolution { o, axis, basis } => {
            let ax = unit(*axis)?;
            match basis {
                BtCurve::Line { o: lo, d: ld } => {
                    let ld = unit(*ld)?;
                    let par = dot(ld, ax).abs();
                    if par > 1.0 - 1e-6 {
                        let v = sub(*lo, *o);
                        let radial = sub(v, scl(ax, dot(v, ax)));
                        let r = len(radial);
                        if r > 1e-9 {
                            return Some((Surface::Cylinder { origin: vec3(*o), axis: vec3(ax), radius: r }, false));
                        }
                    } else if par < 1e-6 {
                        return Some((Surface::Plane { origin: vec3(*lo), normal: vec3(ax) }, false));
                    }
                    revolve_nurbs(basis, *o, ax, hint)
                }
                _ => revolve_nurbs(basis, *o, ax, hint),
            }
        }
    }
}

fn extrude_nurbs(basis: &BtCurve, dir: P3, hint: &[P3]) -> Option<(Surface<f64>, bool)> {
    let (u0, u1) = match basis {
        BtCurve::Nurbs { curve, .. } => curve.domain(),
        BtCurve::Trimmed { range, .. } => *range,
        _ => (0.0, 1.0),
    };
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let base_pt = eval_curve(basis, 0.5 * (u0 + u1)).unwrap_or([0.0; 3]);
    for &p in hint {
        let v = dot(sub(p, base_pt), dir);
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    if !vmin.is_finite() || !vmax.is_finite() || (vmax - vmin).abs() < 1e-9 {
        vmin = -1.0;
        vmax = 1.0;
    }
    let nu = 16usize;
    let mut pts = Vec::with_capacity(nu * 2);
    for i in 0..nu {
        let u = u0 + (u1 - u0) * i as f64 / (nu - 1) as f64;
        let bp = eval_curve(basis, u)?;
        pts.push(vec3(add(bp, scl(dir, vmin))));
        pts.push(vec3(add(bp, scl(dir, vmax))));
    }
    let surf = NurbsSurface {
        degree_u: 1,
        degree_v: 1,
        count_u: nu,
        count_v: 2,
        control_points: pts,
        weights: vec![1.0; nu * 2],
        knots_u: KnotVector::clamped_uniform(nu, 1),
        knots_v: KnotVector::clamped_uniform(2, 1),
    };
    Some((Surface::Nurbs(surf), false))
}

fn revolve_nurbs(basis: &BtCurve, origin: P3, axis: P3, _hint: &[P3]) -> Option<(Surface<f64>, bool)> {
    let (v0, v1) = match basis {
        BtCurve::Nurbs { curve, .. } => curve.domain(),
        BtCurve::Trimmed { range, .. } => *range,
        _ => (0.0, 1.0),
    };
    let nu = 25usize;
    let nv = 12usize;
    let mut pts = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        let theta = TAU * i as f64 / (nu - 1) as f64;
        let (s, c) = theta.sin_cos();
        for j in 0..nv {
            let v = v0 + (v1 - v0) * j as f64 / (nv - 1) as f64;
            let bp = eval_curve(basis, v)?;
            let r = sub(bp, origin);
            let ax_part = scl(axis, dot(r, axis));
            let perp_part = sub(r, ax_part);
            let rot = add(add(ax_part, scl(perp_part, c)), scl(cross(axis, perp_part), s));
            pts.push(vec3(add(origin, rot)));
        }
    }
    let surf = NurbsSurface {
        degree_u: 1,
        degree_v: 1,
        count_u: nu,
        count_v: nv,
        control_points: pts,
        weights: vec![1.0; nu * nv],
        knots_u: KnotVector::clamped_uniform(nu, 1),
        knots_v: KnotVector::clamped_uniform(nv, 1),
    };
    Some((Surface::Nurbs(surf), false))
}

// =============================================================================
// XCAF styles + B-rep builder
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct XcafStyle {
    surf: Option<[f32; 4]>,
    curv: Option<[f32; 4]>,
    surf_explicit: bool,
    curv_explicit: bool,
}

impl XcafStyle {
    fn apply(&mut self, color: [f32; 4], kind: ColorKind) {
        match kind {
            ColorKind::Gen => {
                if !self.surf_explicit {
                    self.surf = Some(color);
                }
                if !self.curv_explicit {
                    self.curv = Some(color);
                }
            }
            ColorKind::Surf => {
                self.surf = Some(color);
                self.surf_explicit = true;
            }
            ColorKind::Curv => {
                self.curv = Some(color);
                self.curv_explicit = true;
            }
        }
    }

    fn inherit_from(&self, parent: &XcafStyle) -> XcafStyle {
        XcafStyle {
            surf: self.surf.or(parent.surf),
            curv: self.curv.or(parent.curv),
            surf_explicit: self.surf_explicit || parent.surf_explicit,
            curv_explicit: self.curv_explicit || parent.curv_explicit,
        }
    }
}

#[derive(Clone, Copy)]
struct Occ {
    tshape: usize,
    xf: Xf,
    rev: bool,
    style: XcafStyle,
}

struct PartBuilt {
    brep: Brep<f64>,
    edge_colors: Vec<Option<[f32; 3]>>,
    fallback_tris: Vec<FallbackTris>,
}

struct MatPalette {
    materials: Vec<Material>,
    by_key: HashMap<[u16; 4], u32>,
}

impl MatPalette {
    fn new() -> Self {
        Self { materials: Vec::new(), by_key: HashMap::new() }
    }

    fn intern(&mut self, rgba_srgb: [f32; 4], double_sided: bool) -> u32 {
        let key = [
            (rgba_srgb[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (rgba_srgb[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (rgba_srgb[2].clamp(0.0, 1.0) * 65535.0).round() as u16,
            (rgba_srgb[3].clamp(0.0, 1.0) * 65535.0).round() as u16,
        ];
        if let Some(&idx) = self.by_key.get(&key) {
            if double_sided {
                self.materials[idx as usize].double_sided = true;
            }
            return idx;
        }
        let idx = self.materials.len() as u32;
        let lin =
            [srgb_to_linear(rgba_srgb[0]), srgb_to_linear(rgba_srgb[1]), srgb_to_linear(rgba_srgb[2]), rgba_srgb[3]];
        let mut m = Material { name: format!("xcaf_mat_{idx}"), ..Default::default() };
        m.id = EntityId(idx as u64 + 1);
        m.base_color = lin;
        m.metallic = 0.0;
        m.roughness = 0.5;
        m.double_sided = double_sided;
        self.materials.push(m);
        self.by_key.insert(key, idx);
        idx
    }
}

struct BrepCtx {
    brep: Brep<f64>,
    edge_colors: Vec<Option<[f32; 3]>>,
    verts: HashMap<(usize, u32), (u32, P3)>,
    edges: HashMap<(usize, u32), Option<(u32, bool)>>,
    surfs: HashMap<(usize, u32), (u32, bool)>,
    fallback_tris: Vec<FallbackTris>,
}

impl BrepCtx {
    fn new() -> Self {
        Self {
            brep: Brep::new(),
            edge_colors: Vec::new(),
            verts: HashMap::new(),
            edges: HashMap::new(),
            surfs: HashMap::new(),
            fallback_tris: Vec::new(),
        }
    }
}

struct Builder<'a> {
    store: &'a BinToolsStore<'a>,
    styles: &'a HashMap<usize, XcafStyle>,
    palette: &'a mut MatPalette,
    loc_ids: HashMap<[i64; 12], u32>,
}

impl<'a> Builder<'a> {
    fn loc_id(&mut self, x: &Xf) -> u32 {
        if x.is_identity() {
            return 0;
        }
        let q = |v: f64| (v * 1e9).round() as i64;
        let key = [
            q(x.r[0][0]),
            q(x.r[0][1]),
            q(x.r[0][2]),
            q(x.r[1][0]),
            q(x.r[1][1]),
            q(x.r[1][2]),
            q(x.r[2][0]),
            q(x.r[2][1]),
            q(x.r[2][2]),
            q(x.t[0]),
            q(x.t[1]),
            q(x.t[2]),
        ];
        let next = self.loc_ids.len() as u32 + 1;
        *self.loc_ids.entry(key).or_insert(next)
    }

    fn child(&self, parent: &Occ, u: &ShapeUse) -> Occ {
        let own = self.styles.get(&u.tshape).copied().unwrap_or_default();
        Occ {
            tshape: u.tshape,
            xf: parent.xf.after(&u.loc),
            rev: parent.rev ^ (u.orient == Orient::Reversed),
            style: own.inherit_from(&parent.style),
        }
    }

    fn build_root(&mut self, root: ShapeUse, root_xf: Xf, root_style: XcafStyle) -> Vec<PartBuilt> {
        let mut parts = Vec::new();
        let mut loose: Vec<Vec<Occ>> = Vec::new();
        let mut visits = 0usize;
        let own = self.styles.get(&root.tshape).copied().unwrap_or_default();
        let mut stack = vec![Occ {
            tshape: root.tshape,
            xf: root_xf.after(&root.loc),
            rev: root.orient == Orient::Reversed,
            style: own.inherit_from(&root_style),
        }];
        while let Some(o) = stack.pop() {
            visits += 1;
            if visits > MAX_OCCURRENCES {
                break;
            }
            let Some(shape) = self.store.tshapes.get(o.tshape) else { continue };
            match shape.kind {
                ShapeKind::Compound | ShapeKind::CompSolid => {
                    for u in shape.children.iter().rev() {
                        stack.push(self.child(&o, u));
                    }
                }
                ShapeKind::Solid => {
                    let mut shells: Vec<Vec<Occ>> = Vec::new();
                    for u in &shape.children {
                        let so = self.child(&o, u);
                        match self.store.tshapes.get(so.tshape).map(|s| s.kind) {
                            Some(ShapeKind::Shell) => shells.push(self.shell_faces(&so, &mut visits)),
                            Some(ShapeKind::Face) => shells.push(vec![so]),
                            _ => {}
                        }
                    }
                    if let Some(p) = self.build_part(&shells, true) {
                        parts.push(p);
                    }
                }
                ShapeKind::Shell => {
                    loose.push(self.shell_faces(&o, &mut visits));
                }
                ShapeKind::Face => {
                    loose.push(vec![o]);
                }
                _ => {}
            }
        }
        if loose.iter().any(|s| !s.is_empty())
            && let Some(p) = self.build_part(&loose, false)
        {
            parts.push(p);
        }
        parts
    }

    fn shell_faces(&self, shell: &Occ, visits: &mut usize) -> Vec<Occ> {
        let Some(s) = self.store.tshapes.get(shell.tshape) else { return Vec::new() };
        let mut out = Vec::new();
        for u in &s.children {
            *visits += 1;
            let fo = self.child(shell, u);
            if self.store.tshapes.get(fo.tshape).map(|x| x.kind) == Some(ShapeKind::Face) {
                out.push(fo);
            }
        }
        out
    }

    fn build_part(&mut self, shells: &[Vec<Occ>], solid: bool) -> Option<PartBuilt> {
        let mut c = BrepCtx::new();
        let mut closed_shells: Vec<u32> = Vec::new();
        let mut volumes: Vec<f64> = Vec::new();
        for faces in shells {
            let mut made = Vec::new();
            for f in faces {
                made.extend(self.face(&mut c, f, !solid));
            }
            if made.is_empty() {
                continue;
            }
            let closed = shell_is_closed(&c.brep, &made);
            c.brep.shells.push(Shell { faces: made.clone(), closed });
            if solid && closed {
                let idx = (c.brep.shells.len() - 1) as u32;
                let v = if closed_shells.len() < 32 { volume_of(&mut c.brep, &made) } else { f64::NAN };
                closed_shells.push(idx);
                volumes.push(v);
            }
        }
        if solid && !closed_shells.is_empty() {
            let positive = |v: f64| v.is_nan() || v >= 0.0;
            let any_positive = volumes.iter().any(|v| positive(*v));
            let mut outer = Vec::new();
            let mut voids = Vec::new();
            for (s, v) in closed_shells.iter().zip(&volumes) {
                if positive(*v) || !any_positive {
                    if !any_positive {
                        let fs = c.brep.shells[*s as usize].faces.clone();
                        for f in fs {
                            flip_face(&mut c.brep, f);
                        }
                    }
                    outer.push(*s);
                } else {
                    voids.push(*s);
                }
            }
            for (i, s) in outer.iter().enumerate() {
                c.brep.solids.push(Solid { outer_shell: *s, voids: if i == 0 { voids.clone() } else { Vec::new() } });
            }
        }
        if c.brep.faces.is_empty() && c.fallback_tris.is_empty() {
            return None;
        }
        Some(PartBuilt { brep: c.brep, edge_colors: c.edge_colors, fallback_tris: c.fallback_tris })
    }

    fn vertex(&mut self, c: &mut BrepCtx, tshape: usize, xf: &Xf) -> Option<(u32, P3)> {
        let id = self.loc_id(xf);
        if let Some(&v) = c.verts.get(&(tshape, id)) {
            return Some(v);
        }
        let ShapeGeom::Vertex { p } = self.store.tshapes.get(tshape)?.geom else { return None };
        let pos = xf.point(p);
        if !finite(pos) {
            return None;
        }
        c.brep.vertices.push(vec3(pos));
        let v = ((c.brep.vertices.len() - 1) as u32, pos);
        c.verts.insert((tshape, id), v);
        Some(v)
    }

    fn edge(&mut self, c: &mut BrepCtx, tshape: usize, xf: &Xf, curv_color: Option<[f32; 3]>) -> Option<(u32, bool)> {
        let id = self.loc_id(xf);
        if let Some(&e) = c.edges.get(&(tshape, id)) {
            if let (Some((idx, _)), Some(col)) = (e, curv_color)
                && c.edge_colors[idx as usize].is_none()
            {
                c.edge_colors[idx as usize] = Some(col);
            }
            return e;
        }
        let made = self.make_edge(c, tshape, xf, curv_color);
        c.edges.insert((tshape, id), made);
        made
    }

    fn make_edge(
        &mut self,
        c: &mut BrepCtx,
        tshape: usize,
        xf: &Xf,
        curv_color: Option<[f32; 3]>,
    ) -> Option<(u32, bool)> {
        let s = self.store.tshapes.get(tshape)?;
        let ShapeGeom::Edge { degenerated, curves } = &s.geom else { return None };
        let (mut start, mut end) = (None, None);
        for u in &s.children {
            if self.store.tshapes.get(u.tshape).map(|x| x.kind) != Some(ShapeKind::Vertex) {
                continue;
            }
            match u.orient {
                Orient::Forward if start.is_none() => start = Some(u),
                Orient::Reversed if end.is_none() => end = Some(u),
                _ => {}
            }
        }
        let (Some(su), Some(eu)) = (start, end) else { return None };
        let (sv, sp) = self.vertex(c, su.tshape, &xf.after(&su.loc))?;
        let (ev, ep) = self.vertex(c, eu.tshape, &xf.after(&eu.loc))?;
        if *degenerated {
            let e = push_edge(c, sv, ev, BrepCurve::Line { start: vec3(sp), end: vec3(ep) }, curv_color);
            return Some((e, true));
        }
        let mut built = None;
        if let Some(rep) = curves.first()
            && rep.range[0].is_finite()
            && rep.range[1].is_finite()
            && let Some(bt_curve) = self.store.curves.get(rep.curve)
        {
            let cx = xf.after(&rep.loc);
            built = placed_edge_curve(bt_curve, rep.range[0], rep.range[1], &cx);
        }
        let (curve, deg) = built.unwrap_or_else(|| {
            let deg = dist(sp, ep) <= 1e-9;
            (BrepCurve::Line { start: vec3(sp), end: vec3(ep) }, deg)
        });
        Some((push_edge(c, sv, ev, curve, curv_color), deg))
    }

    fn face(&mut self, c: &mut BrepCtx, f: &Occ, double_sided: bool) -> Vec<u32> {
        let Some(shape) = self.store.tshapes.get(f.tshape) else { return Vec::new() };
        let ShapeGeom::Face { surface, loc, tri } = &shape.geom else { return Vec::new() };
        let face_mat = f.style.surf.map(|rgba| self.palette.intern(rgba, double_sided));

        // If no analytical surface, fall back to embedded triangulation if present.
        let Some(surf_idx) = *surface else {
            if let Some(tri_idx) = *tri
                && let Some(bt) = self.store.tris.get(tri_idx)
            {
                let nodes: Vec<P3> = bt.nodes.iter().map(|&p| f.xf.point(p)).collect();
                let mut tris = bt.tris.clone();
                if f.rev {
                    for t in &mut tris {
                        t.swap(1, 2);
                    }
                }
                c.fallback_tris.push((nodes, tris, bt.normals.clone(), face_mat));
            }
            return Vec::new();
        };

        let mut loops = Vec::new();
        let mut hint = Vec::new();
        for wu in &shape.children {
            if self.store.tshapes.get(wu.tshape).map(|x| x.kind) != Some(ShapeKind::Wire) {
                continue;
            }
            let wire_occ = self.child(f, wu);
            if let Some(l) = self.wire_loop(c, &wire_occ, &mut hint) {
                loops.push(l);
            }
        }
        if loops.is_empty() {
            return Vec::new();
        }
        let sxf = f.xf.after(loc);
        let sid = self.loc_id(&sxf);
        let Some(bt_surf) = self.store.surfs.get(surf_idx) else { return Vec::new() };
        let procedural = matches!(bt_surf, BtSurf::Extrusion { .. } | BtSurf::Revolution { .. });
        let cached = if procedural { None } else { c.surfs.get(&(surf_idx, sid)).copied() };
        let (si, flip) = match cached {
            Some(x) => x,
            None => match make_brep_surface(bt_surf, &sxf, &hint) {
                Some((s, fl)) => {
                    c.brep.surfaces.push(s);
                    let x = ((c.brep.surfaces.len() - 1) as u32, fl);
                    if !procedural {
                        c.surfs.insert((surf_idx, sid), x);
                    }
                    x
                }
                None => return Vec::new(),
            },
        };
        let reversed = f.rev ^ flip;
        if only_seams(&c.brep, &loops)
            && let Some(cut) = cut_whole(c, si, reversed, face_mat)
        {
            return cut;
        }
        c.brep.faces.push(Face { surface: si, loops, reversed, material: face_mat, loops_oriented: true });
        vec![(c.brep.faces.len() - 1) as u32]
    }

    fn wire_loop(&mut self, c: &mut BrepCtx, wire: &Occ, hint: &mut Vec<P3>) -> Option<u32> {
        let w = self.store.tshapes.get(wire.tshape)?;
        let mut uses: Vec<(u32, bool, u32, u32)> = Vec::new();
        for eu in &w.children {
            if self.store.tshapes.get(eu.tshape).map(|x| x.kind) != Some(ShapeKind::Edge) {
                continue;
            }
            if matches!(eu.orient, Orient::Internal | Orient::External) {
                continue;
            }
            let e_occ = self.child(wire, eu);
            let curv_rgb = e_occ
                .style
                .curv
                .map(|rgba| [srgb_to_linear(rgba[0]), srgb_to_linear(rgba[1]), srgb_to_linear(rgba[2])]);
            let Some((edge, degenerate)) = self.edge(c, eu.tshape, &e_occ.xf, curv_rgb) else { continue };
            if degenerate {
                continue;
            }
            let reversed = eu.orient == Orient::Reversed;
            let e = c.brep.edges.get(edge as usize)?;
            let (a, b) = if reversed { (e.end, e.start) } else { (e.start, e.end) };
            uses.push((edge, reversed, a, b));
        }
        if uses.is_empty() {
            return None;
        }
        let ends: Vec<(u32, u32)> = uses.iter().map(|u| (u.2, u.3)).collect();
        let order = traversal_order(&ends);
        let turn = wire.rev;
        let mut out: Vec<EdgeUse> = order
            .into_iter()
            .filter_map(|i| uses.get(i))
            .map(|u| EdgeUse { edge: u.0, reversed: u.1 ^ turn })
            .collect();
        if turn {
            out.reverse();
        }
        for u in &out {
            if let Some(e) = c.brep.edges.get(u.edge as usize) {
                for v in [e.start, e.end] {
                    if let Some(&pt) = c.brep.vertices.get(v as usize) {
                        hint.push(p3(pt));
                    }
                }
            }
        }
        c.brep.loops.push(Loop { edges: out });
        Some((c.brep.loops.len() - 1) as u32)
    }
}

fn push_edge(c: &mut BrepCtx, a: u32, b: u32, curve: BrepCurve<f64>, curv_color: Option<[f32; 3]>) -> u32 {
    c.brep.curves.push(curve);
    let ci = (c.brep.curves.len() - 1) as u32;
    c.brep.edges.push(BrepEdge { start: a, end: b, curve: Some(ci), material: None });
    c.edge_colors.push(curv_color);
    (c.brep.edges.len() - 1) as u32
}

fn cut_whole(c: &mut BrepCtx, surface: u32, reversed: bool, material: Option<u32>) -> Option<Vec<u32>> {
    let s = c.brep.surfaces.get(surface as usize)?.clone();
    let mut out = Vec::new();
    let mut add_face = |c: &mut BrepCtx, edges: Vec<EdgeUse>| {
        c.brep.loops.push(Loop { edges });
        let l = (c.brep.loops.len() - 1) as u32;
        c.brep.faces.push(Face { surface, loops: vec![l], reversed, material, loops_oriented: true });
        out.push((c.brep.faces.len() - 1) as u32);
    };
    let add_vert = |c: &mut BrepCtx, p: P3| {
        c.brep.vertices.push(vec3(p));
        (c.brep.vertices.len() - 1) as u32
    };
    match s {
        Surface::Sphere { centre, radius } => {
            let o = p3(centre);
            let v = add_vert(c, add(o, [radius, 0.0, 0.0]));
            let edge = push_edge(
                c,
                v,
                v,
                BrepCurve::Circle { centre, axis: Vec3::new(0.0, 0.0, 1.0), radius, range: (0.0, TAU) },
                None,
            );
            for upper in [true, false] {
                add_face(c, vec![EdgeUse { edge, reversed: upper == reversed }]);
            }
        }
        Surface::Torus { centre, axis, major_radius: big, minor_radius: small } if big > small => {
            let o = p3(centre);
            let a = unit(p3(axis))?;
            let e1 = unit(perp(a))?;
            let e2 = cross(a, e1);
            let radial = |u: f64| add(scl(e1, u.cos()), scl(e2, u.sin()));
            let pt = |u: f64, v: f64| add(add(o, scl(radial(u), big + small * v.cos())), scl(a, small * v.sin()));
            let mut vert = [[0u32; 2]; 2];
            for (ui, row) in vert.iter_mut().enumerate() {
                for (vi, cell) in row.iter_mut().enumerate() {
                    *cell = add_vert(c, pt(ui as f64 * PI, vi as f64 * PI));
                }
            }
            let make_arc = |c: &mut BrepCtx, va: u32, vb: u32, cc: P3, ax: P3, rad: f64| -> u32 {
                let n = vec3(ax);
                let u = n.any_perpendicular();
                let v = n.cross(u);
                let p0 = c.brep.vertices[va as usize] - vec3(cc);
                let a0 = p0.dot(v).atan2(p0.dot(u));
                push_edge(
                    c,
                    va,
                    vb,
                    BrepCurve::Circle { centre: vec3(cc), axis: n, radius: rad, range: (a0, a0 + PI) },
                    None,
                )
            };
            let mut h = [[0u32; 2]; 2];
            for (vi, row) in h.iter_mut().enumerate() {
                let rho = if vi == 0 { big + small } else { big - small };
                for (k, cell) in row.iter_mut().enumerate() {
                    *cell = make_arc(c, vert[k][vi], vert[1 - k][vi], o, a, rho);
                }
            }
            let mut m = [[0u32; 2]; 2];
            for (ui, row) in m.iter_mut().enumerate() {
                let rad = radial(ui as f64 * PI);
                let ax_m = cross(rad, a);
                for (j, cell) in row.iter_mut().enumerate() {
                    *cell = make_arc(c, vert[ui][j], vert[ui][1 - j], add(o, scl(rad, big)), ax_m, small);
                }
            }
            for k in 0..2 {
                for j in 0..2 {
                    let mut uses = vec![
                        EdgeUse { edge: h[j][k], reversed: false },
                        EdgeUse { edge: m[1 - k][j], reversed: false },
                        EdgeUse { edge: h[1 - j][k], reversed: true },
                        EdgeUse { edge: m[k][j], reversed: true },
                    ];
                    if reversed {
                        uses.reverse();
                        for u in &mut uses {
                            u.reversed = !u.reversed;
                        }
                    }
                    add_face(c, uses);
                }
            }
        }
        _ => return None,
    }
    Some(out)
}

fn shell_is_closed(b: &Brep<f64>, faces: &[u32]) -> bool {
    let mut count: HashMap<u32, u32> = HashMap::new();
    for &f in faces {
        let Some(face) = b.faces.get(f as usize) else { return false };
        for &l in &face.loops {
            let Some(lp) = b.loops.get(l as usize) else { return false };
            for u in &lp.edges {
                *count.entry(u.edge).or_default() += 1;
            }
        }
    }
    !count.is_empty() && count.values().all(|&n| n >= 2 && n % 2 == 0)
}

fn volume_of(b: &mut Brep<f64>, faces: &[u32]) -> f64 {
    let all = std::mem::take(&mut b.faces);
    b.faces = faces.iter().filter_map(|&f| all.get(f as usize).cloned()).collect();
    let v = b.tessellate(&TessellationOptions::default()).signed_volume();
    b.faces = all;
    if v.is_finite() { v } else { f64::NAN }
}

fn flip_face(b: &mut Brep<f64>, face: u32) {
    let Some(f) = b.faces.get_mut(face as usize) else { return };
    f.reversed = !f.reversed;
    let loops = f.loops.clone();
    for l in loops {
        if let Some(lp) = b.loops.get_mut(l as usize) {
            lp.edges.reverse();
            for u in &mut lp.edges {
                u.reversed = !u.reversed;
            }
        }
    }
}

fn only_seams(b: &Brep<f64>, loops: &[u32]) -> bool {
    if loops.is_empty() {
        return false;
    }
    loops.iter().all(|&l| {
        let Some(lp) = b.loops.get(l as usize) else { return false };
        let mut balance: HashMap<u32, i32> = HashMap::new();
        for u in &lp.edges {
            *balance.entry(u.edge).or_default() += if u.reversed { -1 } else { 1 };
        }
        !balance.is_empty() && balance.values().all(|&n| n == 0)
    })
}

fn traversal_order(ends: &[(u32, u32)]) -> Vec<usize> {
    let stored = || (0..ends.len()).collect();
    if ends.iter().zip(ends.iter().cycle().skip(1)).all(|(a, b)| a.1 == b.0) {
        return stored();
    }
    unique_closed_chain(ends).unwrap_or_else(stored)
}

fn unique_closed_chain(ends: &[(u32, u32)]) -> Option<Vec<usize>> {
    let count = ends.len();
    let mut from: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, &(a, _)) in ends.iter().enumerate() {
        from.entry(a).or_default().push(i);
    }
    let mut used = vec![false; count];
    *used.first_mut()? = true;
    let mut path = vec![0usize];
    let mut cursors = vec![0usize];
    let mut found: Option<Vec<usize>> = None;
    let mut steps = 0usize;
    while let (Some(&tip), Some(cursor)) = (path.last(), cursors.last_mut()) {
        let next = if path.len() == count {
            if ends[tip].1 == ends[0].0 {
                if found.is_some() {
                    return None;
                }
                found = Some(path.clone());
            }
            None
        } else {
            let cands = from.get(&ends[tip].1).map_or(&[][..], Vec::as_slice);
            let mut next = None;
            for &cand in cands.get(*cursor..).unwrap_or(&[]) {
                steps += 1;
                if steps > MAX_WIRE_STEPS {
                    return None;
                }
                *cursor += 1;
                if !used[cand] {
                    next = Some(cand);
                    break;
                }
            }
            next
        };
        match next {
            Some(cand) => {
                used[cand] = true;
                path.push(cand);
                cursors.push(0);
            }
            None => {
                if let Some(last) = path.pop() {
                    used[last] = false;
                }
                cursors.pop();
            }
        }
    }
    found
}

// =============================================================================
// Public loader entrypoint
// =============================================================================

fn unit_from_xcaf(name: &str, scale_to_m: f64) -> Unit {
    match name.to_ascii_lowercase().as_str() {
        "m" | "meter" | "metre" => Unit::Metre,
        "cm" | "centimeter" | "centimetre" => Unit::Centimetre,
        "mm" | "millimeter" | "millimetre" => Unit::Millimetre,
        "in" | "inch" => Unit::Inch,
        "ft" | "foot" => Unit::Foot,
        _ => {
            if (scale_to_m - 1.0).abs() < 1e-6 {
                Unit::Metre
            } else if (scale_to_m - 0.01).abs() < 1e-6 {
                Unit::Centimetre
            } else if (scale_to_m - 0.0254).abs() < 1e-6 {
                Unit::Inch
            } else {
                Unit::Millimetre
            }
        }
    }
}

/// Load an OpenCASCADE XBF (`.xbf`) binary OCAF/XCAF file into a [`Scene`].
pub(crate) fn load(bytes: &[u8], path: &Path, params: &LoadParams) -> Result<Scene, LoadError> {
    let bin = parse_binfile(bytes)?;

    // 1. Parse every BinTools v4 shape stream in file order so backward references resolve.
    let mut store = BinToolsStore::new(bytes);
    let mut label_shapes: Vec<Option<ShapeUse>> = vec![None; bin.labels.len()];
    let mut shape_count = 0usize;
    for (li, label) in bin.labels.iter().enumerate() {
        if let Some((s0, s1)) = label.shape_stream {
            let mut p = s0;
            if let Some(su) = store.rd_shape(&mut p, s1, 0)? {
                label_shapes[li] = Some(su);
                shape_count += 1;
            }
        }
    }
    if shape_count == 0 {
        return Err(parse_err("no shapes found in XBF document"));
    }

    // 2. Collect XCAF colors keyed by their TreeNode oid, plus document unit.
    let mut color_by_tn_oid: HashMap<i32, ([f32; 4], ColorKind)> = HashMap::new();
    let mut shape_ref_by_tn_oid: HashMap<i32, usize> = HashMap::new();
    let mut doc_unit = Unit::Millimetre;
    for (li, label) in bin.labels.iter().enumerate() {
        if let Some((ref ustr, scale)) = label.length_unit {
            doc_unit = unit_from_xcaf(ustr, scale);
        }
        if let Some(col) = label.color {
            for tn in &label.tree_nodes {
                let kind = if tn.guid == GUID_COLOR_GEN {
                    Some(ColorKind::Gen)
                } else if tn.guid == GUID_COLOR_SURF {
                    Some(ColorKind::Surf)
                } else if tn.guid == GUID_COLOR_CURV {
                    Some(ColorKind::Curv)
                } else {
                    None
                };
                if let Some(k) = kind {
                    color_by_tn_oid.insert(tn.oid, (col, k));
                }
            }
        }
        for tn in &label.tree_nodes {
            if tn.guid == GUID_SHAPE_REF && tn.father < 0 {
                shape_ref_by_tn_oid.insert(tn.oid, li);
            }
        }
    }

    // 3. Attach XCAF styles directly to each TShape referenced by a styled label.
    let mut styles: HashMap<usize, XcafStyle> = HashMap::new();
    for (li, label) in bin.labels.iter().enumerate() {
        let Some(su) = label_shapes[li] else { continue };
        for tn in &label.tree_nodes {
            if tn.father >= 0
                && let Some(&(col, kind)) = color_by_tn_oid.get(&tn.father)
            {
                styles.entry(su.tshape).or_default().apply(col, kind);
            }
        }
    }

    // 4. Identify top-level shapes under XCAFDoc_ShapeTool (0:1:1:N, i.e. path.len() == 4
    //    and path[0..3] == [0, 1, 1]). Fall back to all non-ref root streams if layout differs.
    let mut top_labels: Vec<usize> = bin
        .labels
        .iter()
        .enumerate()
        .filter(|(li, l)| {
            l.path.len() == 4 && l.path[0] == 0 && l.path[1] == 1 && l.path[2] == 1 && label_shapes[*li].is_some()
        })
        .map(|(li, _)| li)
        .collect();
    if top_labels.is_empty() {
        top_labels = bin
            .labels
            .iter()
            .enumerate()
            .filter(|(li, l)| label_shapes[*li].is_some() && l.shape_stream.is_some_and(|(a, b)| b - a > 16))
            .map(|(li, _)| li)
            .collect();
    }

    // Check whether any top-level label is referenced as an assembly component.
    let mut referenced_targets: HashMap<usize, bool> = HashMap::new();
    for label in &bin.labels {
        for tn in &label.tree_nodes {
            if tn.guid == GUID_SHAPE_REF
                && tn.father >= 0
                && let Some(&target_li) = shape_ref_by_tn_oid.get(&tn.father)
            {
                referenced_targets.insert(target_li, true);
            }
        }
    }

    // 5. Build B-rep parts + materials.
    let mut palette = MatPalette::new();
    let mut doc = Document::new(CoordinateFrame { unit: doc_unit, ..CoordinateFrame::CAD_MM });
    doc.metadata.insert("cad_format".into(), "xbf".into());
    let mut wire_batches: Vec<(Brep<f64>, EdgeColors, String)> = Vec::new();
    let mut fallback_meshes: Vec<(String, FallbackTris)> = Vec::new();

    {
        let mut builder = Builder { store: &store, styles: &styles, palette: &mut palette, loc_ids: HashMap::new() };
        let mut next_brep_id = 1u64;
        for &li in &top_labels {
            // Skip component prototypes that are placed by assembly reference labels.
            if referenced_targets.contains_key(&li) {
                continue;
            }
            let Some(root_su) = label_shapes[li] else { continue };
            let label = &bin.labels[li];
            let part_name = label.name.clone().unwrap_or_else(|| format!("shape_{}", li + 1));
            let root_xf = label.location.unwrap_or(Xf::IDENTITY);
            let root_style = styles.get(&root_su.tshape).copied().unwrap_or_default();

            let built = builder.build_root(root_su, root_xf, root_style);
            for (pi, mut part) in built.into_iter().enumerate() {
                let nm = if pi == 0 { part_name.clone() } else { format!("{part_name}_{pi}") };
                for (nodes, tris, normals, mat) in part.fallback_tris {
                    fallback_meshes.push((nm.clone(), (nodes, tris, normals, mat)));
                }
                if !part.brep.faces.is_empty() {
                    part.brep.id = EntityId(next_brep_id);
                    part.brep.name = nm.clone();
                    next_brep_id += 1;
                    if params.read_wire && !part.brep.edges.is_empty() {
                        wire_batches.push((part.brep.clone(), part.edge_colors, nm.clone()));
                    }
                    let id = part.brep.id;
                    doc.breps.push(part.brep);
                    let mut node = SceneNode::new(nm);
                    node.id = id;
                    node.geometry.push(igc_geom::GeometryRef::Brep(id));
                    // A root with no parent; `add` cannot fail for `None`.
                    let _ = doc.scene.add(node, None);
                }
            }
        }
    }

    doc.materials = palette.materials;
    if doc.breps.is_empty() && fallback_meshes.is_empty() {
        return Err(parse_err("XBF document yielded no tessellatable geometry"));
    }

    // 6. Convert Document -> Scene via IGV's standard B-rep pipeline (suppressing default
    //    all-black wires so we can emit per-XCAF-curve-color wires below).
    let mut no_wire_params = params.clone();
    no_wire_params.read_wire = false;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let (mut scene, _, _) = convert_document_with_images_and_params(doc, base, path, &[], &no_wire_params);

    // 7. Emit B-rep wire edges grouped by XCAF ColorCurv (default black `[0, 0, 0]`).
    if params.read_wire && !wire_batches.is_empty() {
        let mut by_color: BTreeMap<[u16; 3], ([f32; 3], Vec<Polyline>)> = BTreeMap::new();
        for (brep, edge_colors, _) in &wire_batches {
            let (_, report) = brep.tessellate_with_report(&params.tess);
            for (ei, col_opt) in edge_colors.iter().enumerate() {
                let poly = edge_polyline(brep, ei, report.angle, report.chord);
                if poly.len() < 2 {
                    continue;
                }
                let rgb = col_opt.unwrap_or([0.0, 0.0, 0.0]);
                let key = [
                    (rgb[0].clamp(0.0, 1.0) * 65535.0).round() as u16,
                    (rgb[1].clamp(0.0, 1.0) * 65535.0).round() as u16,
                    (rgb[2].clamp(0.0, 1.0) * 65535.0).round() as u16,
                ];
                by_color.entry(key).or_insert_with(|| (rgb, Vec::new())).1.push(poly);
            }
        }
        for (i, (_, (rgb, polylines))) in by_color.into_iter().enumerate() {
            if let Some(mut md) = mesh::lines_mesh(&format!("xbf_edges_{i}"), &polylines) {
                md.line_color = Some(rgb);
                let mi = scene.meshes.len();
                scene.meshes.push(md.into());
                scene.instances.push(plain_instance(format!("xbf_edges_{i}"), Geometry::Mesh(mi)));
            }
        }
    }

    // 8. Emit triangulation-only fallback faces (if any).
    for (nm, (nodes, tris, normals, mat)) in fallback_meshes {
        if tris.is_empty() {
            continue;
        }
        let positions: Vec<[f32; 3]> = nodes.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
        let indices: Vec<u32> = tris.into_iter().flatten().collect();
        let mut md = igv_scene::MeshData { name: nm.clone(), positions, indices, ..Default::default() };
        if normals.len() == md.positions.len() {
            md.normals = Some(normals);
        } else {
            md.compute_normals();
        }
        let mi = scene.meshes.len();
        scene.meshes.push(md.into());
        let mut inst = plain_instance(nm, Geometry::Mesh(mi));
        inst.material = mat.map(|m| m as usize);
        scene.instances.push(inst);
    }

    // 9. F3D's per-cell `Colors` array (face colour, white when unset), which its XCAF tests colour by.
    crate::add_occt_face_colors(&mut scene);
    crate::whiten_unassigned(&mut scene);
    Ok(scene)
}

/// An identity-placed, visible instance of `geometry`.
fn plain_instance(name: String, geometry: Geometry) -> Instance {
    Instance {
        name,
        geometry,
        material: None,
        transform: glam::DMat4::IDENTITY.to_cols_array(),
        visible: true,
        source_id: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::ScalarLocation;

    fn sample(name: &str) -> Option<(std::path::PathBuf, Vec<u8>)> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/f3d/testing/data").join(name);
        let bytes = std::fs::read(&p).ok()?;
        Some((p, bytes))
    }

    fn counts(scene: &Scene) -> (usize, usize) {
        let tris = scene.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let segs = scene.meshes.iter().map(|m| m.lines.len() / 2).sum();
        (tris, segs)
    }

    #[test]
    fn xbf_samples_have_faces() {
        for name in ["f3d.xbf", "cheese.xbf", "xcaf-colors.xbf"] {
            let Some((p, bytes)) = sample(name) else {
                eprintln!("SKIP {name}: reference data missing");
                continue;
            };
            let scene = load(&bytes, &p, &LoadParams::default()).unwrap();
            let (tris, segs) = counts(&scene);
            let placed = scene
                .instances
                .iter()
                .filter(|i| matches!(i.geometry, Geometry::Mesh(m) if !scene.meshes[m].indices.is_empty()))
                .count();
            eprintln!(
                "{name}: {} meshes, {tris} triangles, {segs} line segments, {placed} face instances",
                scene.meshes.len()
            );
            assert!(tris > 0, "{name} produced no triangles");
            // Regression: B-rep nodes must be scene roots, or the converter never instantiates their faces.
            assert!(placed > 0, "{name} has faces but no instance draws them");
        }
    }

    #[test]
    fn xbf_invalid_samples_error() {
        for name in ["invalid.xbf", "invalid_truncated.xbf"] {
            if let Some((p, bytes)) = sample(name) {
                assert!(load(&bytes, &p, &LoadParams::default()).is_err(), "{name} should fail to load");
            }
        }
    }
    /// F3D's `TestXCAFColorsXBF` colours by the per-cell `Colors` array (`-csy`): a face's surface colour, inherited
    /// from its solid and then its compound when it has none of its own, and white when nothing sets one. Curve
    /// colours do not reach faces.
    #[test]
    fn xcaf_colors_fill_the_cell_colors_array() {
        let Some((p, bytes)) = sample("xcaf-colors.xbf") else {
            eprintln!("SKIP xcaf-colors.xbf: reference data missing");
            return;
        };
        let scene = load(&bytes, &p, &LoadParams::default()).unwrap();
        let colors_of = |part: &str| -> Vec<[u8; 3]> {
            let inst = scene.instances.iter().find(|i| i.name == part).unwrap_or_else(|| panic!("no part {part}"));
            let Geometry::Mesh(mi) = inst.geometry else { panic!("{part} is not a mesh") };
            let m = &scene.meshes[mi];
            let a = m.scalars.iter().find(|s| s.name == "Colors").unwrap_or_else(|| panic!("{part} has no Colors"));
            assert_eq!((a.location, a.components, a.values.len()), (ScalarLocation::Cell, 3, m.indices.len()));
            let mut c: Vec<[u8; 3]> = a.values.as_chunks::<3>().0.iter().map(|v| v.map(|x| x as u8)).collect();
            c.sort();
            c.dedup();
            c
        };
        let (white, blue, green, red) = ([255, 255, 255], [0, 0, 255], [0, 255, 0], [255, 0, 0]);
        for (part, want) in [
            ("default compound, default shape, default faces", white),
            ("default compound, default shape, blue faces", blue),
            ("default compound, default shape, blue curv faces", white),
            ("default compound, green shape, blue curv faces", green),
            ("default compound, green curv shape, default faces", white),
            ("red compound, default shape, default faces", red),
            ("red surf compound, green curv shape, blue curv faces", red),
            ("red curv compound, green surf shape, blue curv faces", green),
            ("red curv compound, green curv shape, blue curv faces", white),
            ("red compound, green surf shape, blue surf faces", blue),
        ] {
            assert_eq!(colors_of(part), vec![want], "{part}");
        }
    }
}
