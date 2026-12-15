//! Native VRML 2.0 / VRML97 (`.wrl`, `.vrml`) scene-graph reader.
//!
//! Supports `DEF`/`USE` node sharing, `Transform` (`translation`, `rotation`, `scale`, `scaleOrientation`, `center`),
//! `Group`/`Collision`/`Switch`/`LOD`, `Shape`, `Appearance`, `Material` (`diffuseColor`, `emissiveColor`, `shininess`,
//! `transparency`), `ImageTexture`, `IndexedFaceSet` (`Coordinate`, `Normal`, `TextureCoordinate`, `coordIndex`, `ccw`,
//! `solid`, `creaseAngle`), and primitive geometries (`Box`, `Sphere`, `Cylinder`, `Cone`).

use crate::citygml::triangulate_polygon_3d;
use crate::vol_common::read_sibling_data;
use crate::vti::compute_smooth_normals;
use glam::{DMat4, DQuat, DVec3};
use igv_scene::{
    Aabb, AlphaMode, Geometry, Instance, LoadError, MeshData, PbrMaterial, Scene, Texture, srgb_to_linear,
};
use std::collections::HashMap;
use std::path::Path;

const MAX_DEPTH: usize = 128;
const MAX_TOKENS: usize = 2_000_000;
const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn is_vrml_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wrl") || e.eq_ignore_ascii_case("vrml"))
}

pub(crate) fn is_vrml_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("wrl") || h.eq_ignore_ascii_case("vrml")
}

pub(crate) fn looks_like_vrml(bytes: &[u8]) -> bool {
    bytes.starts_with(b"#VRML V2.0") || bytes.starts_with(b"#VRML V1.0")
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Str(String),
    Word(String),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() || c == b',' {
            i += 1;
            continue;
        }
        if c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if out.len() >= MAX_TOKENS {
            return Err("VRML token count exceeds safety limit".into());
        }
        match c {
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            b'[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            b'"' => {
                i += 1;
                let mut s = String::new();
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' && i + 1 < b.len() {
                        i += 1;
                    }
                    s.push(b[i] as char);
                    i += 1;
                }
                if i < b.len() {
                    i += 1;
                }
                out.push(Tok::Str(s));
            }
            _ => {
                let start = i;
                while i < b.len()
                    && !b[i].is_ascii_whitespace()
                    && !matches!(b[i], b',' | b'{' | b'}' | b'[' | b']' | b'#' | b'"')
                {
                    i += 1;
                }
                out.push(Tok::Word(src[start..i].to_string()));
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
enum VrmlValue {
    Null,
    Word(String),
    Str(String),
    List(Vec<VrmlValue>),
    Node(VrmlNode),
}

#[derive(Debug, Clone)]
struct VrmlNode {
    kind: String,
    def_name: Option<String>,
    fields: HashMap<String, VrmlValue>,
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    defs: HashMap<String, VrmlNode>,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_top_level(&mut self) -> Result<Vec<VrmlNode>, String> {
        let mut roots = Vec::new();
        while self.pos < self.toks.len() {
            match self.peek() {
                Some(Tok::Word(w)) if w == "ROUTE" => {
                    // ROUTE a.b TO c.d
                    self.pos += 1;
                    for _ in 0..3 {
                        self.next();
                    }
                }
                Some(Tok::Word(w)) if w == "PROTO" || w == "EXTERNPROTO" => {
                    self.skip_proto();
                }
                Some(Tok::Word(_)) => {
                    if let Some(n) = self.parse_node(0)? {
                        roots.push(n);
                    }
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        Ok(roots)
    }

    fn skip_proto(&mut self) {
        self.next(); // PROTO
        self.next(); // name
        self.skip_balanced(Tok::LBracket, Tok::RBracket);
        self.skip_balanced(Tok::LBrace, Tok::RBrace);
    }

    fn skip_balanced(&mut self, open: Tok, close: Tok) {
        if self.peek() != Some(&open) {
            return;
        }
        self.next();
        let mut depth = 1usize;
        while depth > 0 && self.pos < self.toks.len() {
            match self.next() {
                Some(t) if t == open => depth += 1,
                Some(t) if t == close => depth -= 1,
                _ => {}
            }
        }
    }

    fn parse_node(&mut self, depth: usize) -> Result<Option<VrmlNode>, String> {
        if depth > MAX_DEPTH {
            return Err("VRML nesting depth exceeds limit".into());
        }
        let mut def_name = None;
        if let Some(Tok::Word(w)) = self.peek() {
            if w == "NULL" {
                self.next();
                return Ok(None);
            }
            if w == "USE" {
                self.next();
                if let Some(Tok::Word(name)) = self.next() {
                    return Ok(self.defs.get(&name).cloned());
                }
                return Ok(None);
            }
            if w == "DEF" {
                self.next();
                if let Some(Tok::Word(name)) = self.next() {
                    def_name = Some(name);
                }
            }
        }
        let Some(Tok::Word(kind)) = self.next() else {
            return Ok(None);
        };
        if self.peek() != Some(&Tok::LBrace) {
            return Ok(None);
        }
        self.next(); // '{'
        let mut fields = HashMap::new();
        while self.pos < self.toks.len() {
            if self.peek() == Some(&Tok::RBrace) {
                self.next();
                break;
            }
            let Some(Tok::Word(field)) = self.next() else {
                self.next();
                continue;
            };
            if field == "ROUTE" {
                for _ in 0..3 {
                    self.next();
                }
                continue;
            }
            if field == "PROTO" || field == "EXTERNPROTO" {
                self.skip_proto();
                continue;
            }
            if field == "IS" {
                self.next();
                continue;
            }
            let val = self.parse_field_value(&field, depth + 1)?;
            fields.insert(field, val);
        }
        let node = VrmlNode { kind, def_name: def_name.clone(), fields };
        if let Some(name) = def_name {
            self.defs.insert(name, node.clone());
        }
        Ok(Some(node))
    }

    fn parse_field_value(&mut self, field: &str, depth: usize) -> Result<VrmlValue, String> {
        if depth > MAX_DEPTH {
            return Err("VRML field nesting exceeds limit".into());
        }
        match self.peek() {
            Some(Tok::LBracket) => {
                self.next();
                let mut items = Vec::new();
                while self.pos < self.toks.len() && self.peek() != Some(&Tok::RBracket) {
                    items.push(self.parse_single_item(depth + 1)?);
                }
                if self.peek() == Some(&Tok::RBracket) {
                    self.next();
                }
                Ok(VrmlValue::List(items))
            }
            _ => {
                // Multi-component scalar fields in VRML97 without brackets.
                let arity = match field {
                    "rotation" | "orientation" | "scaleOrientation" => 4,
                    "translation" | "center" | "scale" | "size" | "diffuseColor" | "emissiveColor"
                    | "specularColor" | "location" | "position" | "bboxCenter" | "bboxSize" => 3,
                    _ => 1,
                };
                if arity > 1 {
                    let mut items = Vec::with_capacity(arity);
                    for _ in 0..arity {
                        if let Some(Tok::Word(w)) = self.peek()
                            && w.parse::<f64>().is_ok()
                        {
                            items.push(VrmlValue::Word(w.clone()));
                            self.next();
                        } else {
                            break;
                        }
                    }
                    if !items.is_empty() {
                        return Ok(VrmlValue::List(items));
                    }
                }
                self.parse_single_item(depth + 1)
            }
        }
    }

    fn parse_single_item(&mut self, depth: usize) -> Result<VrmlValue, String> {
        match self.peek().cloned() {
            Some(Tok::Str(s)) => {
                self.next();
                Ok(VrmlValue::Str(s))
            }
            Some(Tok::Word(w)) if w == "NULL" => {
                self.next();
                Ok(VrmlValue::Null)
            }
            Some(Tok::Word(w)) if w == "DEF" || w == "USE" => {
                Ok(self.parse_node(depth + 1)?.map_or(VrmlValue::Null, VrmlValue::Node))
            }
            Some(Tok::Word(w)) => {
                // Node if followed by `{`.
                if self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                    Ok(self.parse_node(depth + 1)?.map_or(VrmlValue::Null, VrmlValue::Node))
                } else {
                    self.next();
                    Ok(VrmlValue::Word(w))
                }
            }
            Some(Tok::LBracket) => self.parse_field_value("", depth + 1),
            _ => {
                self.next();
                Ok(VrmlValue::Null)
            }
        }
    }
}

fn as_f64_vec(v: Option<&VrmlValue>) -> Vec<f64> {
    let mut out = Vec::new();
    match v {
        Some(VrmlValue::Word(w)) => {
            if let Ok(x) = w.parse::<f64>()
                && x.is_finite()
            {
                out.push(x);
            }
        }
        Some(VrmlValue::List(items)) => {
            for item in items {
                if let VrmlValue::Word(w) = item
                    && let Ok(x) = w.parse::<f64>()
                    && x.is_finite()
                {
                    out.push(x);
                }
            }
        }
        _ => {}
    }
    out
}

fn as_i32_vec(v: Option<&VrmlValue>) -> Vec<i32> {
    let mut out = Vec::new();
    match v {
        Some(VrmlValue::Word(w)) => {
            if let Ok(x) = w.parse::<i32>() {
                out.push(x);
            }
        }
        Some(VrmlValue::List(items)) => {
            for item in items {
                if let VrmlValue::Word(w) = item
                    && let Ok(x) = w.parse::<i32>()
                {
                    out.push(x);
                }
            }
        }
        _ => {}
    }
    out
}

fn as_bool(v: Option<&VrmlValue>, default: bool) -> bool {
    match v {
        Some(VrmlValue::Word(w)) if w.eq_ignore_ascii_case("TRUE") => true,
        Some(VrmlValue::Word(w)) if w.eq_ignore_ascii_case("FALSE") => false,
        _ => default,
    }
}

fn as_node(v: Option<&VrmlValue>) -> Option<&VrmlNode> {
    match v {
        Some(VrmlValue::Node(n)) => Some(n),
        _ => None,
    }
}

fn as_strings(v: Option<&VrmlValue>) -> Vec<String> {
    match v {
        Some(VrmlValue::Str(s)) => vec![s.clone()],
        Some(VrmlValue::List(items)) => items
            .iter()
            .filter_map(|x| match x {
                VrmlValue::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn transform_matrix(node: &VrmlNode) -> DMat4 {
    let t = as_f64_vec(node.fields.get("translation"));
    let tv = if t.len() >= 3 { DVec3::new(t[0], t[1], t[2]) } else { DVec3::ZERO };
    let c = as_f64_vec(node.fields.get("center"));
    let cv = if c.len() >= 3 { DVec3::new(c[0], c[1], c[2]) } else { DVec3::ZERO };
    let s = as_f64_vec(node.fields.get("scale"));
    let sv = if s.len() >= 3 { DVec3::new(s[0], s[1], s[2]) } else { DVec3::ONE };

    let axis_angle_quat = |vals: &[f64]| -> DQuat {
        if vals.len() >= 4 {
            let axis = DVec3::new(vals[0], vals[1], vals[2]);
            if let Some(dir) = axis.try_normalize() {
                return DQuat::from_axis_angle(dir, vals[3]);
            }
        }
        DQuat::IDENTITY
    };
    let r = axis_angle_quat(&as_f64_vec(node.fields.get("rotation")));
    let sr = axis_angle_quat(&as_f64_vec(node.fields.get("scaleOrientation")));

    DMat4::from_translation(tv)
        * DMat4::from_translation(cv)
        * DMat4::from_quat(r)
        * DMat4::from_quat(sr)
        * DMat4::from_scale(sv)
        * DMat4::from_quat(sr.inverse())
        * DMat4::from_translation(-cv)
}

fn build_material(path: &Path, app: Option<&VrmlNode>, solid: bool, scene: &mut Scene) -> Option<usize> {
    let mat_node = app.and_then(|a| as_node(a.fields.get("material")));
    let tex_node = app.and_then(|a| as_node(a.fields.get("texture")));

    let mut base_tex = None;
    if let Some(tn) = tex_node
        && tn.kind == "ImageTexture"
    {
        for url in as_strings(tn.fields.get("url")) {
            if let Ok(raw) = read_sibling_data(path, &url, MAX_TEXTURE_BYTES)
                && let Ok(img) = image::load_from_memory(&raw)
            {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let idx = scene.textures.len();
                scene.textures.push(Texture { name: url, width: w, height: h, srgb: true, rgba8: rgba.into_raw() });
                base_tex = Some(idx);
                break;
            }
        }
    }

    let (diffuse, emissive, opacity, roughness, name) = if let Some(m) = mat_node {
        let d = as_f64_vec(m.fields.get("diffuseColor"));
        let diff = if d.len() >= 3 {
            [
                srgb_to_linear(d[0].clamp(0.0, 1.0)) as f32,
                srgb_to_linear(d[1].clamp(0.0, 1.0)) as f32,
                srgb_to_linear(d[2].clamp(0.0, 1.0)) as f32,
            ]
        } else {
            [0.64, 0.64, 0.64]
        };
        let e = as_f64_vec(m.fields.get("emissiveColor"));
        let em = if e.len() >= 3 {
            [
                srgb_to_linear(e[0].clamp(0.0, 1.0)) as f32,
                srgb_to_linear(e[1].clamp(0.0, 1.0)) as f32,
                srgb_to_linear(e[2].clamp(0.0, 1.0)) as f32,
            ]
        } else {
            [0.0; 3]
        };
        let tr = as_f64_vec(m.fields.get("transparency")).first().copied().unwrap_or(0.0);
        let op = (1.0 - tr).clamp(0.0, 1.0) as f32;
        let sh = as_f64_vec(m.fields.get("shininess")).first().copied().unwrap_or(0.2);
        let rough = (1.0 - sh).clamp(0.15, 0.95) as f32;
        (diff, em, op, rough, m.def_name.clone().unwrap_or_else(|| format!("vrml_mat_{}", scene.materials.len())))
    } else if base_tex.is_some() {
        ([1.0, 1.0, 1.0], [0.0; 3], 1.0, 0.8, format!("vrml_mat_{}", scene.materials.len()))
    } else {
        return None;
    };

    let idx = scene.materials.len();
    scene.materials.push(PbrMaterial {
        name,
        base_color: [diffuse[0], diffuse[1], diffuse[2], opacity],
        base_color_texture: base_tex,
        emissive,
        roughness,
        metallic: 0.0,
        alpha_mode: if opacity < 0.999 { AlphaMode::Blend } else { AlphaMode::Opaque },
        double_sided: !solid,
        ..Default::default()
    });
    Some(idx)
}

fn build_indexed_face_set(geo: &VrmlNode, name: String) -> Option<(MeshData, bool)> {
    let coord = as_node(geo.fields.get("coord"))?;
    let pts_flat = as_f64_vec(coord.fields.get("point"));
    let pts: Vec<DVec3> = pts_flat.as_chunks::<3>().0.iter().map(|c| DVec3::new(c[0], c[1], c[2])).collect();
    if pts.is_empty() {
        return None;
    }
    let ccw = as_bool(geo.fields.get("ccw"), true);
    let solid = as_bool(geo.fields.get("solid"), true);
    let crease = as_f64_vec(geo.fields.get("creaseAngle")).first().copied().unwrap_or(0.0);
    let coord_idx = as_i32_vec(geo.fields.get("coordIndex"));
    let uv_flat = as_node(geo.fields.get("texCoord")).map(|tc| as_f64_vec(tc.fields.get("point"))).unwrap_or_default();
    let uv_pts: Vec<[f32; 2]> = uv_flat.as_chunks::<2>().0.iter().map(|c| [c[0] as f32, 1.0 - c[1] as f32]).collect();
    let uv_idx = as_i32_vec(geo.fields.get("texCoordIndex"));

    let mut bounds = Aabb::EMPTY;
    for &p in &pts {
        bounds.grow(p.to_array());
    }
    let origin = if !bounds.is_empty() { bounds.center().to_array() } else { [0.0; 3] };

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = if !uv_pts.is_empty() { Some(Vec::new()) } else { None };
    let mut indices = Vec::new();

    let mut face_vi: Vec<usize> = Vec::new();
    let mut face_ti: Vec<usize> = Vec::new();
    let mut flush_face = |face_vi: &mut Vec<usize>, face_ti: &mut Vec<usize>| {
        if face_vi.len() >= 3 {
            let ring: Vec<DVec3> = face_vi.iter().map(|&i| pts[i]).collect();
            let (tris, mut n) = triangulate_polygon_3d(&ring);
            if !ccw {
                n = -n;
            }
            let n32 = [n.x as f32, n.y as f32, n.z as f32];
            for [a, b, c] in tris {
                let tri = if ccw { [a, b, c] } else { [a, c, b] };
                let base = positions.len() as u32;
                for &k in &tri {
                    let p = ring[k];
                    positions.push([(p.x - origin[0]) as f32, (p.y - origin[1]) as f32, (p.z - origin[2]) as f32]);
                    normals.push(n32);
                    if let Some(ref mut uv_out) = uvs {
                        let ti = face_ti.get(k).copied().unwrap_or(face_vi[k]);
                        uv_out.push(uv_pts.get(ti).copied().unwrap_or([0.0, 0.0]));
                    }
                }
                indices.extend_from_slice(&[base, base + 1, base + 2]);
            }
        }
        face_vi.clear();
        face_ti.clear();
    };

    for (pos_i, &idx) in coord_idx.iter().enumerate() {
        if idx < 0 {
            flush_face(&mut face_vi, &mut face_ti);
        } else if (idx as usize) < pts.len() {
            face_vi.push(idx as usize);
            let ti = uv_idx.get(pos_i).copied().filter(|&x| x >= 0).map_or(idx as usize, |x| x as usize);
            face_ti.push(ti);
        }
    }
    flush_face(&mut face_vi, &mut face_ti);

    if indices.is_empty() {
        return None;
    }
    let final_normals = if crease > 0.01 { compute_smooth_normals(&positions, &indices) } else { normals };
    Some((
        MeshData { name, origin, positions, normals: Some(final_normals), uvs, indices, ..Default::default() },
        solid,
    ))
}

fn build_box_mesh(geo: &VrmlNode, name: String) -> MeshData {
    let s = as_f64_vec(geo.fields.get("size"));
    let (hx, hy, hz) =
        if s.len() >= 3 { ((s[0] * 0.5) as f32, (s[1] * 0.5) as f32, (s[2] * 0.5) as f32) } else { (1.0, 1.0, 1.0) };
    let faces = [
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, quad) in faces {
        let base = positions.len() as u32;
        positions.extend_from_slice(&quad);
        normals.extend_from_slice(&[n; 4]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData { name, positions, normals: Some(normals), indices, ..Default::default() }
}

fn build_sphere_mesh(geo: &VrmlNode, name: String) -> MeshData {
    let r = as_f64_vec(geo.fields.get("radius")).first().copied().unwrap_or(1.0).max(1e-6) as f32;
    let (stacks, slices) = (16usize, 24usize);
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
    for i in 0..=stacks {
        let phi = std::f32::consts::PI * i as f32 / stacks as f32;
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let theta = std::f32::consts::TAU * j as f32 / slices as f32;
            let (st, ct) = theta.sin_cos();
            let n = [sp * ct, cp, sp * st];
            normals.push(n);
            positions.push([n[0] * r, n[1] * r, n[2] * r]);
        }
    }
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    for i in 0..stacks {
        for j in 0..slices {
            let a = (i * (slices + 1) + j) as u32;
            let b = a + (slices + 1) as u32;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    MeshData { name, positions, normals: Some(normals), indices, ..Default::default() }
}

fn build_cylinder_or_cone_mesh(geo: &VrmlNode, name: String, cone: bool) -> MeshData {
    let r_bot = as_f64_vec(geo.fields.get(if cone { "bottomRadius" } else { "radius" }))
        .first()
        .copied()
        .unwrap_or(1.0)
        .max(1e-6) as f32;
    let r_top = if cone { 0.0 } else { r_bot };
    let h = as_f64_vec(geo.fields.get("height")).first().copied().unwrap_or(2.0).max(1e-6) as f32;
    let hh = h * 0.5;
    let segs = 24usize;
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for i in 0..segs {
        let a0 = std::f32::consts::TAU * i as f32 / segs as f32;
        let a1 = std::f32::consts::TAU * (i + 1) as f32 / segs as f32;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let b = positions.len() as u32;
        positions.extend_from_slice(&[
            [c0 * r_bot, -hh, s0 * r_bot],
            [c1 * r_bot, -hh, s1 * r_bot],
            [c1 * r_top, hh, s1 * r_top],
            [c0 * r_top, hh, s0 * r_top],
        ]);
        indices.extend_from_slice(&[b, b + 2, b + 1, b, b + 3, b + 2]);
    }
    let normals = compute_smooth_normals(&positions, &indices);
    MeshData { name, positions, normals: Some(normals), indices, ..Default::default() }
}

fn collect_scene(path: &Path, node: &VrmlNode, parent_xform: DMat4, scene: &mut Scene, depth: usize) {
    if depth > MAX_DEPTH {
        return;
    }
    match node.kind.as_str() {
        "Transform" => {
            let xform = parent_xform * transform_matrix(node);
            visit_children(path, node.fields.get("children"), xform, scene, depth + 1);
        }
        "Group" | "Collision" | "Anchor" | "Billboard" => {
            visit_children(path, node.fields.get("children"), parent_xform, scene, depth + 1);
        }
        "Switch" => {
            let which = as_i32_vec(node.fields.get("whichChoice")).first().copied().unwrap_or(-1);
            if which >= 0
                && let Some(VrmlValue::List(items)) = node.fields.get("choice")
                && let Some(VrmlValue::Node(child)) = items.get(which as usize)
            {
                collect_scene(path, child, parent_xform, scene, depth + 1);
            }
        }
        "LOD" => {
            if let Some(VrmlValue::List(items)) = node.fields.get("level")
                && let Some(VrmlValue::Node(child)) = items.first()
            {
                collect_scene(path, child, parent_xform, scene, depth + 1);
            }
        }
        "Shape" => {
            let Some(geo) = as_node(node.fields.get("geometry")) else { return };
            let name = node
                .def_name
                .clone()
                .or_else(|| geo.def_name.clone())
                .unwrap_or_else(|| format!("vrml_shape_{}", scene.meshes.len()));
            let built: Option<(MeshData, bool)> = match geo.kind.as_str() {
                "IndexedFaceSet" => build_indexed_face_set(geo, name.clone()),
                "Box" => Some((build_box_mesh(geo, name.clone()), true)),
                "Sphere" => Some((build_sphere_mesh(geo, name.clone()), true)),
                "Cylinder" => Some((build_cylinder_or_cone_mesh(geo, name.clone(), false), true)),
                "Cone" => Some((build_cylinder_or_cone_mesh(geo, name.clone(), true), true)),
                _ => None,
            };
            if let Some((mesh, solid)) = built {
                let mat = build_material(path, as_node(node.fields.get("appearance")), solid, scene);
                let mesh_idx = scene.meshes.len();
                scene.meshes.push(mesh.into());
                let src_id = scene.instances.len() as u64 + 1;
                scene.instances.push(Instance {
                    name,
                    geometry: Geometry::Mesh(mesh_idx),
                    material: mat,
                    transform: parent_xform.to_cols_array(),
                    visible: true,
                    source_id: src_id,
                });
            }
        }
        _ => {}
    }
}

fn visit_children(path: &Path, val: Option<&VrmlValue>, xform: DMat4, scene: &mut Scene, depth: usize) {
    match val {
        Some(VrmlValue::Node(n)) => collect_scene(path, n, xform, scene, depth),
        Some(VrmlValue::List(items)) => {
            for item in items {
                if let VrmlValue::Node(n) = item {
                    collect_scene(path, n, xform, scene, depth);
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| LoadError::Parse(format!("{}: VRML file is not valid UTF-8", path.display())))?;
    let first_line = text.lines().next().unwrap_or("");
    if !first_line.starts_with("#VRML") && forced.is_none() {
        return Err(LoadError::Parse(format!("{}: missing '#VRML' header", path.display())));
    }
    let toks = tokenize(text).map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;
    let mut parser = Parser { toks, pos: 0, defs: HashMap::new() };
    let roots = parser.parse_top_level().map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("vrml");
    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), "VRML 2.0".into());
    for root in &roots {
        collect_scene(path, root, DMat4::IDENTITY, &mut scene, 0);
    }
    if scene.meshes.is_empty() {
        return Err(LoadError::Parse(format!("{}: VRML scene contains no supported shapes", path.display())));
    }
    let total_tris: usize = scene.meshes.iter().map(|m| m.triangle_count()).sum();
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as VRML 2.0 (forced by --force-reader={h})", path.display()),
        None => {
            format!("loaded {} as VRML 2.0 ({} shapes, {total_tris} triangles)", path.display(), scene.meshes.len())
        }
    });
    scene.touch();
    Ok(scene)
}
