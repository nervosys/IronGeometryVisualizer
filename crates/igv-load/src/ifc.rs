//! Native IFC (ISO 10303-21 STEP ASCII, `.ifc`) BIM geometry and material reader.
//!
//! Supports `IFCLOCALPLACEMENT` / `IFCAXIS2PLACEMENT3D` transform hierarchies, `IFCFACEBASEDSURFACEMODEL`,
//! `IFCFACETEDBREP`, `IFCSHELLBASEDSURFACEMODEL`, `IFCTRIANGULATEDFACESET`, `IFCPOLYGONALFACESET`,
//! `IFCEXTRUDEDAREASOLID` (rectangle, circle, and arbitrary closed profiles), `IFCBOOLEANCLIPPINGRESULT`
//! with `IFCHALFSPACESOLID` Sutherland-Hodgman plane clipping, `IFCMAPPEDITEM`, and `IFCSTYLEDITEM` /
//! `IFCSURFACESTYLERENDERING` / `IFCCOLOURRGB` materials.

use crate::citygml::triangulate_polygon_3d;
use glam::{DMat4, DVec3};
use igv_scene::{Aabb, AlphaMode, Geometry, Instance, LoadError, MeshData, PbrMaterial, Scene, srgb_to_linear};
use std::collections::HashMap;
use std::path::Path;

const MAX_ENTITIES: usize = 1_000_000;
const MAX_DEPTH: usize = 64;

pub(crate) fn is_ifc_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("ifc"))
}

pub(crate) fn is_ifc_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("ifc") || h.eq_ignore_ascii_case("webifc")
}

pub(crate) fn looks_like_ifc(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
    head.contains("ISO-10303-21")
        && (head.contains("IFC2X") || head.contains("IFC4") || head.contains("FILE_SCHEMA(('IFC"))
}

#[derive(Debug, Clone)]
enum StepVal {
    Null,
    Ref(u32),
    Num(f64),
    Str(String),
    Enum(String),
    List(Vec<StepVal>),
    Typed(Box<StepVal>),
}

#[derive(Debug, Clone)]
struct StepEntity {
    kind: String,
    args: Vec<StepVal>,
}

fn parse_step_args(src: &str, pos: &mut usize, depth: usize) -> Vec<StepVal> {
    if depth > 32 {
        return Vec::new();
    }
    let b = src.as_bytes();
    let mut out = Vec::new();
    while *pos < b.len() {
        skip_ws(b, pos);
        if *pos >= b.len() || b[*pos] == b')' {
            if *pos < b.len() {
                *pos += 1;
            }
            break;
        }
        if b[*pos] == b',' {
            *pos += 1;
            continue;
        }
        out.push(parse_step_val(src, pos, depth + 1));
    }
    out
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() {
        if b[*pos].is_ascii_whitespace() {
            *pos += 1;
        } else if b[*pos] == b'/' && b.get(*pos + 1) == Some(&b'*') {
            *pos += 2;
            while *pos + 1 < b.len() && !(b[*pos] == b'*' && b[*pos + 1] == b'/') {
                *pos += 1;
            }
            *pos = (*pos + 2).min(b.len());
        } else {
            break;
        }
    }
}

fn parse_step_val(src: &str, pos: &mut usize, depth: usize) -> StepVal {
    let b = src.as_bytes();
    skip_ws(b, pos);
    if *pos >= b.len() {
        return StepVal::Null;
    }
    match b[*pos] {
        b'$' | b'*' => {
            *pos += 1;
            StepVal::Null
        }
        b'(' => {
            *pos += 1;
            StepVal::List(parse_step_args(src, pos, depth + 1))
        }
        b'#' => {
            *pos += 1;
            let start = *pos;
            while *pos < b.len() && b[*pos].is_ascii_digit() {
                *pos += 1;
            }
            src[start..*pos].parse::<u32>().map_or(StepVal::Null, StepVal::Ref)
        }
        b'\'' => {
            *pos += 1;
            let mut s = String::new();
            while *pos < b.len() {
                if b[*pos] == b'\'' {
                    if b.get(*pos + 1) == Some(&b'\'') {
                        s.push('\'');
                        *pos += 2;
                    } else {
                        *pos += 1;
                        break;
                    }
                } else {
                    s.push(b[*pos] as char);
                    *pos += 1;
                }
            }
            StepVal::Str(s)
        }
        b'.' => {
            *pos += 1;
            let start = *pos;
            while *pos < b.len() && b[*pos] != b'.' {
                *pos += 1;
            }
            let s = src[start..*pos].to_ascii_uppercase();
            if *pos < b.len() {
                *pos += 1;
            }
            StepVal::Enum(s)
        }
        c if c.is_ascii_digit() || c == b'-' || c == b'+' => {
            let start = *pos;
            while *pos < b.len() && (b[*pos].is_ascii_digit() || matches!(b[*pos], b'.' | b'e' | b'E' | b'+' | b'-')) {
                *pos += 1;
            }
            src[start..*pos].parse::<f64>().ok().filter(|v| v.is_finite()).map_or(StepVal::Null, StepVal::Num)
        }
        c if c.is_ascii_alphabetic() || c == b'_' => {
            let start = *pos;
            while *pos < b.len() && (b[*pos].is_ascii_alphanumeric() || b[*pos] == b'_') {
                *pos += 1;
            }
            let name = src[start..*pos].to_ascii_uppercase();
            skip_ws(b, pos);
            if b.get(*pos) == Some(&b'(') {
                *pos += 1;
                let inner = parse_step_args(src, pos, depth + 1);
                let val = inner.into_iter().next().unwrap_or(StepVal::Null);
                StepVal::Typed(Box::new(val))
            } else {
                StepVal::Str(name)
            }
        }
        _ => {
            *pos += 1;
            StepVal::Null
        }
    }
}

fn parse_step_entities(text: &str) -> HashMap<u32, StepEntity> {
    let mut map = HashMap::new();
    let Some(data_pos) = text.find("DATA;") else { return map };
    let body = &text[data_pos + 5..];
    let b = body.as_bytes();
    let mut pos = 0usize;
    while pos < b.len() && map.len() < MAX_ENTITIES {
        skip_ws(b, &mut pos);
        if pos >= b.len() {
            break;
        }
        if body[pos..].starts_with("ENDSEC;") {
            break;
        }
        if b[pos] != b'#' {
            while pos < b.len() && b[pos] != b';' {
                pos += 1;
            }
            pos = (pos + 1).min(b.len());
            continue;
        }
        pos += 1;
        let id_start = pos;
        while pos < b.len() && b[pos].is_ascii_digit() {
            pos += 1;
        }
        let Ok(id) = body[id_start..pos].parse::<u32>() else {
            while pos < b.len() && b[pos] != b';' {
                pos += 1;
            }
            pos = (pos + 1).min(b.len());
            continue;
        };
        skip_ws(b, &mut pos);
        if b.get(pos) != Some(&b'=') {
            while pos < b.len() && b[pos] != b';' {
                pos += 1;
            }
            pos = (pos + 1).min(b.len());
            continue;
        }
        pos += 1;
        skip_ws(b, &mut pos);
        let kw_start = pos;
        while pos < b.len() && (b[pos].is_ascii_alphanumeric() || b[pos] == b'_') {
            pos += 1;
        }
        let kind = body[kw_start..pos].to_ascii_uppercase();
        skip_ws(b, &mut pos);
        let args = if b.get(pos) == Some(&b'(') {
            pos += 1;
            parse_step_args(body, &mut pos, 0)
        } else {
            Vec::new()
        };
        while pos < b.len() && b[pos] != b';' {
            pos += 1;
        }
        pos = (pos + 1).min(b.len());
        if !kind.is_empty() {
            map.insert(id, StepEntity { kind, args });
        }
    }
    map
}

fn val_ref(v: Option<&StepVal>) -> Option<u32> {
    match v {
        Some(StepVal::Ref(id)) => Some(*id),
        _ => None,
    }
}

fn val_num(v: Option<&StepVal>) -> Option<f64> {
    match v {
        Some(StepVal::Num(x)) => Some(*x),
        Some(StepVal::Typed(inner)) => val_num(Some(inner)),
        _ => None,
    }
}

fn val_str(v: Option<&StepVal>) -> Option<&str> {
    match v {
        Some(StepVal::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn val_enum(v: Option<&StepVal>) -> Option<&str> {
    match v {
        Some(StepVal::Enum(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn val_list(v: Option<&StepVal>) -> &[StepVal] {
    match v {
        Some(StepVal::List(l)) => l.as_slice(),
        _ => &[],
    }
}

struct IfcDb {
    ents: HashMap<u32, StepEntity>,
    item_styles: HashMap<u32, usize>,
    materials: Vec<PbrMaterial>,
}

impl IfcDb {
    fn get(&self, id: u32) -> Option<&StepEntity> {
        self.ents.get(&id)
    }

    fn point(&self, id: u32) -> Option<DVec3> {
        let e = self.get(id)?;
        if e.kind != "IFCCARTESIANPOINT" {
            return None;
        }
        let coords = val_list(e.args.first());
        let x = val_num(coords.first()).unwrap_or(0.0);
        let y = val_num(coords.get(1)).unwrap_or(0.0);
        let z = val_num(coords.get(2)).unwrap_or(0.0);
        Some(DVec3::new(x, y, z))
    }

    fn direction(&self, id: u32) -> Option<DVec3> {
        let e = self.get(id)?;
        if e.kind != "IFCDIRECTION" {
            return None;
        }
        let coords = val_list(e.args.first());
        let x = val_num(coords.first()).unwrap_or(0.0);
        let y = val_num(coords.get(1)).unwrap_or(0.0);
        let z = val_num(coords.get(2)).unwrap_or(0.0);
        DVec3::new(x, y, z).try_normalize()
    }

    fn axis2placement(&self, id: u32) -> DMat4 {
        let Some(e) = self.get(id) else { return DMat4::IDENTITY };
        let loc = val_ref(e.args.first()).and_then(|p| self.point(p)).unwrap_or(DVec3::ZERO);
        if e.kind == "IFCAXIS2PLACEMENT2D" {
            let x_raw = val_ref(e.args.get(1)).and_then(|d| self.direction(d)).unwrap_or(DVec3::X);
            let x = DVec3::new(x_raw.x, x_raw.y, 0.0).try_normalize().unwrap_or(DVec3::X);
            let y = DVec3::new(-x.y, x.x, 0.0);
            return DMat4::from_cols(x.extend(0.0), y.extend(0.0), DVec3::Z.extend(0.0), loc.extend(1.0));
        }
        let z = val_ref(e.args.get(1)).and_then(|d| self.direction(d)).unwrap_or(DVec3::Z);
        let ref_x = val_ref(e.args.get(2))
            .and_then(|d| self.direction(d))
            .unwrap_or_else(|| if z.x.abs() < 0.9 { DVec3::X } else { DVec3::Y });
        let x = (ref_x - z * ref_x.dot(z)).try_normalize().unwrap_or_else(|| {
            let alt = if z.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
            alt.cross(z).normalize()
        });
        let y = z.cross(x);
        DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), loc.extend(1.0))
    }

    fn local_placement(&self, id: u32, depth: usize) -> DMat4 {
        if depth > MAX_DEPTH {
            return DMat4::IDENTITY;
        }
        let Some(e) = self.get(id) else { return DMat4::IDENTITY };
        if e.kind != "IFCLOCALPLACEMENT" {
            return DMat4::IDENTITY;
        }
        let parent = val_ref(e.args.first()).map_or(DMat4::IDENTITY, |pid| self.local_placement(pid, depth + 1));
        let local = val_ref(e.args.get(1)).map_or(DMat4::IDENTITY, |aid| self.axis2placement(aid));
        parent * local
    }

    fn polyline_points(&self, id: u32) -> Vec<DVec3> {
        let Some(e) = self.get(id) else { return Vec::new() };
        match e.kind.as_str() {
            "IFCPOLYLINE" | "IFCPOLYLOOP" => {
                let mut pts: Vec<DVec3> = val_list(e.args.first())
                    .iter()
                    .filter_map(|v| val_ref(Some(v)).and_then(|pid| self.point(pid)))
                    .collect();
                if pts.len() >= 2 && pts.first().unwrap().distance_squared(*pts.last().unwrap()) < 1e-12 {
                    pts.pop();
                }
                pts
            }
            "IFCINDEXEDPOLYCURVE" => {
                let Some(plist_id) = val_ref(e.args.first()) else { return Vec::new() };
                let pts = self.point_list(plist_id);
                if pts.len() >= 2 && pts.first().unwrap().distance_squared(*pts.last().unwrap()) < 1e-12 {
                    pts[..pts.len() - 1].to_vec()
                } else {
                    pts
                }
            }
            _ => Vec::new(),
        }
    }

    fn point_list(&self, id: u32) -> Vec<DVec3> {
        let Some(e) = self.get(id) else { return Vec::new() };
        val_list(e.args.first())
            .iter()
            .filter_map(|row| {
                let c = val_list(Some(row));
                let x = val_num(c.first())?;
                let y = val_num(c.get(1))?;
                let z = val_num(c.get(2)).unwrap_or(0.0);
                Some(DVec3::new(x, y, z))
            })
            .collect()
    }

    fn profile_polygon(&self, id: u32) -> Vec<DVec3> {
        let Some(e) = self.get(id) else { return Vec::new() };
        match e.kind.as_str() {
            "IFCRECTANGLEPROFILEDEF" => {
                let xform = val_ref(e.args.get(2)).map_or(DMat4::IDENTITY, |aid| self.axis2placement(aid));
                let hx = val_num(e.args.get(3)).unwrap_or(1.0) * 0.5;
                let hy = val_num(e.args.get(4)).unwrap_or(1.0) * 0.5;
                [DVec3::new(-hx, -hy, 0.0), DVec3::new(hx, -hy, 0.0), DVec3::new(hx, hy, 0.0), DVec3::new(-hx, hy, 0.0)]
                    .into_iter()
                    .map(|p| xform.transform_point3(p))
                    .collect()
            }
            "IFCCIRCLEPROFILEDEF" => {
                let xform = val_ref(e.args.get(2)).map_or(DMat4::IDENTITY, |aid| self.axis2placement(aid));
                let r = val_num(e.args.get(3)).unwrap_or(1.0).max(1e-6);
                (0..24)
                    .map(|i| {
                        let a = std::f64::consts::TAU * i as f64 / 24.0;
                        xform.transform_point3(DVec3::new(r * a.cos(), r * a.sin(), 0.0))
                    })
                    .collect()
            }
            "IFCARBITRARYCLOSEDPROFILEDEF" | "IFCARBITRARYPROFILEDEFWITHVOIDS" => {
                val_ref(e.args.get(2)).map_or_else(Vec::new, |cid| self.polyline_points(cid))
            }
            _ => Vec::new(),
        }
    }

    fn eval_faces_of_shell(&self, shell_id: u32) -> Vec<Vec<DVec3>> {
        let Some(e) = self.get(shell_id) else { return Vec::new() };
        let mut out = Vec::new();
        for fval in val_list(e.args.first()) {
            let Some(fid) = val_ref(Some(fval)) else { continue };
            let Some(face) = self.get(fid) else { continue };
            for bval in val_list(face.args.first()) {
                let Some(bid) = val_ref(Some(bval)) else { continue };
                let Some(bound) = self.get(bid) else { continue };
                if bound.kind != "IFCFACEOUTERBOUND" && bound.kind != "IFCFACEBOUND" {
                    continue;
                }
                let Some(loop_id) = val_ref(bound.args.first()) else { continue };
                let mut ring = self.polyline_points(loop_id);
                if ring.len() >= 3 {
                    if val_enum(bound.args.get(1)) == Some("F") {
                        ring.reverse();
                    }
                    out.push(ring);
                }
                break; // outer loop only
            }
        }
        out
    }

    /// Evaluate a representation item into 3D polygon rings in the item's local space.
    fn eval_item_polygons(&self, id: u32, depth: usize) -> Vec<Vec<DVec3>> {
        if depth > MAX_DEPTH {
            return Vec::new();
        }
        let Some(e) = self.get(id) else { return Vec::new() };
        match e.kind.as_str() {
            "IFCFACEBASEDSURFACEMODEL" | "IFCSHELLBASEDSURFACEMODEL" => {
                let mut out = Vec::new();
                for sval in val_list(e.args.first()) {
                    if let Some(sid) = val_ref(Some(sval)) {
                        out.extend(self.eval_faces_of_shell(sid));
                    }
                }
                out
            }
            "IFCFACETEDBREP" => val_ref(e.args.first()).map_or_else(Vec::new, |sid| self.eval_faces_of_shell(sid)),
            "IFCEXTRUDEDAREASOLID" => {
                let Some(prof_id) = val_ref(e.args.first()) else { return Vec::new() };
                let mut ring = self.profile_polygon(prof_id);
                if ring.len() < 3 {
                    return Vec::new();
                }
                let pos = val_ref(e.args.get(1)).map_or(DMat4::IDENTITY, |aid| self.axis2placement(aid));
                let dir = val_ref(e.args.get(2)).and_then(|d| self.direction(d)).unwrap_or(DVec3::Z);
                let depth_val = val_num(e.args.get(3)).unwrap_or(0.0);
                if depth_val.abs() < 1e-9 {
                    return Vec::new();
                }
                let ext = dir * depth_val;
                // Ensure profile ring is CCW with respect to extrusion direction so side normals point outward.
                let mut n = DVec3::ZERO;
                for i in 0..ring.len() {
                    let a = ring[i];
                    let b = ring[(i + 1) % ring.len()];
                    n += a.cross(b);
                }
                if n.dot(ext) < 0.0 {
                    ring.reverse();
                }
                let mut polys = Vec::with_capacity(ring.len() + 2);
                // Bottom cap (flipped so normal faces -ext)
                let mut bot: Vec<DVec3> = ring.iter().map(|&p| pos.transform_point3(p)).collect();
                bot.reverse();
                polys.push(bot);
                // Top cap
                let top: Vec<DVec3> = ring.iter().map(|&p| pos.transform_point3(p + ext)).collect();
                polys.push(top);
                // Side quads
                let m = ring.len();
                for i in 0..m {
                    let a = pos.transform_point3(ring[i]);
                    let b = pos.transform_point3(ring[(i + 1) % m]);
                    let c = pos.transform_point3(ring[(i + 1) % m] + ext);
                    let d = pos.transform_point3(ring[i] + ext);
                    polys.push(vec![a, b, c, d]);
                }
                polys
            }
            "IFCBOOLEANCLIPPINGRESULT" | "IFCBOOLEANRESULT" => {
                let first_polys =
                    val_ref(e.args.get(1)).map_or_else(Vec::new, |fid| self.eval_item_polygons(fid, depth + 1));
                if first_polys.is_empty() {
                    return Vec::new();
                }
                let Some(sec_id) = val_ref(e.args.get(2)) else { return first_polys };
                let Some((plane_p, plane_n)) = self.half_space_plane(sec_id) else { return first_polys };
                // Keep side opposite to removed half-space (`plane_n` points into the KEPT side).
                clip_solid_by_plane(first_polys, plane_p, plane_n)
            }
            "IFCTRIANGULATEDFACESET" => {
                let Some(pts_id) = val_ref(e.args.first()) else { return Vec::new() };
                let pts = self.point_list(pts_id);
                let mut out = Vec::new();
                for tri_val in val_list(e.args.get(3)) {
                    let row = val_list(Some(tri_val));
                    if row.len() >= 3
                        && let (Some(a), Some(b), Some(c)) =
                            (val_num(row.first()), val_num(row.get(1)), val_num(row.get(2)))
                    {
                        let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                        if ia >= 1 && ib >= 1 && ic >= 1 && ia <= pts.len() && ib <= pts.len() && ic <= pts.len() {
                            out.push(vec![pts[ia - 1], pts[ib - 1], pts[ic - 1]]);
                        }
                    }
                }
                out
            }
            "IFCPOLYGONALFACESET" => {
                let Some(pts_id) = val_ref(e.args.first()) else { return Vec::new() };
                let pts = self.point_list(pts_id);
                let mut out = Vec::new();
                for fval in val_list(e.args.get(2)) {
                    let Some(fid) = val_ref(Some(fval)) else { continue };
                    let Some(fe) = self.get(fid) else { continue };
                    let ring: Vec<DVec3> = val_list(fe.args.first())
                        .iter()
                        .filter_map(|v| {
                            let idx = val_num(Some(v))? as usize;
                            (idx >= 1 && idx <= pts.len()).then(|| pts[idx - 1])
                        })
                        .collect();
                    if ring.len() >= 3 {
                        out.push(ring);
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// Return `(plane_origin, kept_normal)` for `IFCHALFSPACESOLID` / `IFCPOLYGONALBOUNDEDHALFSPACE`.
    fn half_space_plane(&self, id: u32) -> Option<(DVec3, DVec3)> {
        let e = self.get(id)?;
        if e.kind != "IFCHALFSPACESOLID" && e.kind != "IFCPOLYGONALBOUNDEDHALFSPACE" {
            return None;
        }
        let surf_id = val_ref(e.args.first())?;
        let surf = self.get(surf_id)?;
        if surf.kind != "IFCPLANE" {
            return None;
        }
        let pos_id = val_ref(surf.args.first())?;
        let m = self.axis2placement(pos_id);
        let p = m.col(3).truncate();
        let z = m.col(2).truncate().try_normalize().unwrap_or(DVec3::Z);
        // In IFC, AgreementFlag=.F. means the half-space to REMOVE is along +Z (so we KEEP -Z),
        // AgreementFlag=.T. means the half-space to REMOVE is along -Z (so we KEEP +Z).
        let keep_n = if val_enum(e.args.get(1)) == Some("T") { z } else { -z };
        Some((p, keep_n))
    }

    fn resolve_style_material(&mut self, style_id: u32, depth: usize) -> Option<usize> {
        if depth > 16 {
            return None;
        }
        let e = self.ents.get(&style_id)?.clone();
        match e.kind.as_str() {
            "IFCPRESENTATIONSTYLEASSIGNMENT" => {
                for v in val_list(e.args.first()) {
                    if let Some(rid) = val_ref(Some(v))
                        && let Some(m) = self.resolve_style_material(rid, depth + 1)
                    {
                        return Some(m);
                    }
                }
                None
            }
            "IFCSURFACESTYLE" => {
                for v in val_list(e.args.get(2)) {
                    if let Some(rid) = val_ref(Some(v))
                        && let Some(m) = self.resolve_style_material(rid, depth + 1)
                    {
                        return Some(m);
                    }
                }
                None
            }
            "IFCSURFACESTYLERENDERING" | "IFCSURFACESTYLESHADING" => {
                let col_id = val_ref(e.args.first())?;
                let col = self.ents.get(&col_id)?;
                if col.kind != "IFCCOLOURRGB" {
                    return None;
                }
                let r = val_num(col.args.get(1)).unwrap_or(0.75).clamp(0.0, 1.0);
                let g = val_num(col.args.get(2)).unwrap_or(0.75).clamp(0.0, 1.0);
                let b = val_num(col.args.get(3)).unwrap_or(0.75).clamp(0.0, 1.0);
                let tr = val_num(e.args.get(1)).unwrap_or(0.0).clamp(0.0, 1.0);
                let opacity = (1.0 - tr) as f32;
                let idx = self.materials.len();
                self.materials.push(PbrMaterial {
                    name: val_str(col.args.first()).map_or_else(|| format!("ifc_mat_{idx}"), str::to_string),
                    base_color: [srgb_to_linear(r) as f32, srgb_to_linear(g) as f32, srgb_to_linear(b) as f32, opacity],
                    roughness: 0.75,
                    metallic: 0.0,
                    alpha_mode: if opacity < 0.999 { AlphaMode::Blend } else { AlphaMode::Opaque },
                    double_sided: true,
                    ..Default::default()
                });
                Some(idx)
            }
            _ => None,
        }
    }

    fn build_style_map(&mut self) {
        let styled: Vec<(u32, Vec<u32>)> = self
            .ents
            .values()
            .filter(|e| e.kind == "IFCSTYLEDITEM")
            .filter_map(|e| {
                let item_id = val_ref(e.args.first())?;
                let style_ids: Vec<u32> = val_list(e.args.get(1)).iter().filter_map(|v| val_ref(Some(v))).collect();
                Some((item_id, style_ids))
            })
            .collect();
        let mut style_cache: HashMap<u32, usize> = HashMap::new();
        for (item_id, style_ids) in styled {
            for sid in style_ids {
                let mat = if let Some(&cached) = style_cache.get(&sid) {
                    Some(cached)
                } else if let Some(m) = self.resolve_style_material(sid, 0) {
                    style_cache.insert(sid, m);
                    Some(m)
                } else {
                    None
                };
                if let Some(m) = mat {
                    self.item_styles.entry(item_id).or_insert(m);
                    break;
                }
            }
        }
    }
}

/// Clip a list of 3D polygons against the kept half-space `(p - plane_p) · keep_n >= 0` (Sutherland-Hodgman).
fn clip_solid_by_plane(polys: Vec<Vec<DVec3>>, plane_p: DVec3, keep_n: DVec3) -> Vec<Vec<DVec3>> {
    let mut out = Vec::with_capacity(polys.len());
    for poly in polys {
        if poly.len() < 3 {
            continue;
        }
        let mut clipped = Vec::with_capacity(poly.len() + 1);
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            let da = (a - plane_p).dot(keep_n);
            let db = (b - plane_p).dot(keep_n);
            let a_in = da >= -1e-7;
            let b_in = db >= -1e-7;
            if a_in {
                clipped.push(a);
            }
            if a_in != b_in {
                let t = (da / (da - db)).clamp(0.0, 1.0);
                clipped.push(a + (b - a) * t);
            }
        }
        if clipped.len() >= 3 {
            out.push(clipped);
        }
    }
    out
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| LoadError::Parse(format!("{}: IFC file is not valid UTF-8", path.display())))?;
    if !text.contains("ISO-10303-21") && forced.is_none() {
        return Err(LoadError::Parse(format!("{}: missing ISO-10303-21 STEP header", path.display())));
    }
    let ents = parse_step_entities(text);
    if ents.is_empty() {
        return Err(LoadError::Parse(format!("{}: IFC file contains no STEP entities", path.display())));
    }

    // Detect length unit scale (mm -> m when IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.)).
    let mut unit_scale = 1.0f64;
    for e in ents.values() {
        if e.kind == "IFCSIUNIT" && val_enum(e.args.get(1)) == Some("LENGTHUNIT") {
            unit_scale = match val_enum(e.args.get(2)) {
                Some("MILLI") => 1e-3,
                Some("CENTI") => 1e-2,
                Some("KILO") => 1e3,
                _ => 1.0,
            };
            break;
        }
    }

    let mut db = IfcDb { ents, item_styles: HashMap::new(), materials: Vec::new() };
    db.build_style_map();

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("ifc");
    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), "IFC".into());
    scene.metadata.insert("up".into(), "+z".into());
    scene.materials = db.materials.clone();

    // Collect every physical product with a shape representation (skipping openings/spaces/containers).
    let mut products: Vec<(u32, String, Option<u32>, u32)> = Vec::new();
    for (&id, e) in &db.ents {
        if matches!(
            e.kind.as_str(),
            "IFCOPENINGELEMENT"
                | "IFCSPACE"
                | "IFCPROJECT"
                | "IFCBUILDING"
                | "IFCBUILDINGSTOREY"
                | "IFCRELVOIDSELEMENT"
        ) {
            continue;
        }
        if let Some(rep_id) = val_ref(e.args.get(6))
            && db.get(rep_id).is_some_and(|r| r.kind == "IFCPRODUCTDEFINITIONSHAPE")
        {
            let name = val_str(e.args.get(2))
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("{}_{id}", e.kind), str::to_string);
            let place_id = val_ref(e.args.get(5));
            products.push((id, name, place_id, rep_id));
        }
    }
    products.sort_by_key(|p| p.0);

    let scale_mat = DMat4::from_scale(DVec3::splat(unit_scale));
    let mut total_tris = 0usize;

    for (_pid, prod_name, place_id, rep_id) in products {
        let world_xform = scale_mat * place_id.map_or(DMat4::IDENTITY, |pl| db.local_placement(pl, 0));
        let Some(pds) = db.get(rep_id) else { continue };
        for rep_ref in val_list(pds.args.get(2)) {
            let Some(srep_id) = val_ref(Some(rep_ref)) else { continue };
            let Some(srep) = db.get(srep_id) else { continue };
            if srep.kind != "IFCSHAPEREPRESENTATION" {
                continue;
            }
            if matches!(val_str(srep.args.get(1)), Some("Axis" | "FootPrint" | "Box"))
                || matches!(val_str(srep.args.get(2)), Some("Curve2D" | "BoundingBox"))
            {
                continue;
            }
            let mut work: Vec<(u32, DMat4)> = val_list(srep.args.get(3))
                .iter()
                .filter_map(|v| val_ref(Some(v)).map(|iid| (iid, world_xform)))
                .collect();
            let mut visited = 0usize;
            while let Some((item_id, xform)) = work.pop() {
                if visited > 256 {
                    break;
                }
                visited += 1;
                if let Some(item_ent) = db.get(item_id)
                    && item_ent.kind == "IFCMAPPEDITEM"
                {
                    if let Some(src_id) = val_ref(item_ent.args.first())
                        && let Some(rmap) = db.get(src_id)
                    {
                        let map_origin = val_ref(rmap.args.first()).map_or(DMat4::IDENTITY, |a| db.axis2placement(a));
                        if let Some(mrep_id) = val_ref(rmap.args.get(1))
                            && let Some(mrep) = db.get(mrep_id)
                        {
                            for mv in val_list(mrep.args.get(3)) {
                                if let Some(mi) = val_ref(Some(mv)) {
                                    work.push((mi, xform * map_origin));
                                }
                            }
                        }
                    }
                    continue;
                }

                let polys = db.eval_item_polygons(item_id, 0);
                if polys.is_empty() {
                    continue;
                }
                let mat_idx = db.item_styles.get(&item_id).copied();
                let mut bounds = Aabb::EMPTY;
                for ring in &polys {
                    for &p in ring {
                        bounds.grow(p.to_array());
                    }
                }
                if bounds.is_empty() {
                    continue;
                }
                let origin = bounds.center().to_array();
                let mut positions = Vec::new();
                let mut normals = Vec::new();
                let mut indices = Vec::new();
                for ring in polys {
                    let (tris, n) = triangulate_polygon_3d(&ring);
                    let n32 = [n.x as f32, n.y as f32, n.z as f32];
                    for [a, b, c] in tris {
                        let base = positions.len() as u32;
                        for &k in &[a, b, c] {
                            let p = ring[k];
                            positions.push([
                                (p.x - origin[0]) as f32,
                                (p.y - origin[1]) as f32,
                                (p.z - origin[2]) as f32,
                            ]);
                            normals.push(n32);
                        }
                        indices.extend_from_slice(&[base, base + 1, base + 2]);
                        total_tris += 1;
                    }
                }
                if indices.is_empty() {
                    continue;
                }
                let mesh_idx = scene.meshes.len();
                scene.meshes.push(
                    MeshData {
                        name: prod_name.clone(),
                        origin,
                        positions,
                        normals: Some(normals),
                        indices,
                        ..Default::default()
                    }
                    .into(),
                );
                let src_id = scene.instances.len() as u64 + 1;
                scene.instances.push(Instance {
                    name: prod_name.clone(),
                    geometry: Geometry::Mesh(mesh_idx),
                    material: mat_idx,
                    transform: xform.to_cols_array(),
                    visible: true,
                    source_id: src_id,
                });
            }
        }
    }

    if scene.meshes.is_empty() {
        return Err(LoadError::Parse(format!("{}: IFC file produced no triangulable geometry", path.display())));
    }
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as IFC (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as IFC ({} elements, {total_tris} triangles)", path.display(), scene.meshes.len()),
    });
    scene.touch();
    Ok(scene)
}
