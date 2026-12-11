//! Native DirectX `.x` (ASCII `xof 030xtxt`) scene, mesh, material, skeletal skinning, and animation reader.
//!
//! Supports `AnimTicksPerSecond`, hierarchical `Frame` + `FrameTransformMatrix`, `Mesh` + `MeshNormals` +
//! `MeshTextureCoords` + `MeshMaterialList` + `Material` + `TextureFileName`, `SkinWeights` (bound to `Scene::skins`
//! for linear blend skinning and `--armature` bone display), and `AnimationSet` / `Animation` / `AnimationKey`
//! (`AnimationSupport::Single`).

use crate::vol_common::read_sibling_data;
use crate::vti::compute_smooth_normals;
use glam::{DMat4, DQuat, DVec3};
use igv_scene::{
    Aabb, AlphaMode, AnimationChannel, AnimationClip, ChannelPath, Geometry, Instance, Interpolation, LoadError,
    MeshData, PbrMaterial, Scene, SceneNode, SkinBinding, Texture, srgb_to_linear,
};
use std::collections::HashMap;
use std::path::Path;

const MAX_DEPTH: usize = 128;
const MAX_TOKENS: usize = 4_000_000;
const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn is_directx_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("x"))
}

pub(crate) fn is_directx_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("x") || h.eq_ignore_ascii_case("directx")
}

pub(crate) fn looks_like_directx(bytes: &[u8]) -> bool {
    bytes.len() >= 16 && &bytes[0..4] == b"xof "
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    LBrace,
    RBrace,
    Str(String),
    Word(String),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() || c == b';' || c == b',' {
            i += 1;
            continue;
        }
        // Comments: `#` or `//` to end of line.
        if c == b'#' || (c == b'/' && b.get(i + 1) == Some(&b'/')) {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // UUIDs `<...>` inside templates/objects: skip cleanly.
        if c == b'<' {
            while i < b.len() && b[i] != b'>' {
                i += 1;
            }
            if i < b.len() {
                i += 1;
            }
            continue;
        }
        if out.len() >= MAX_TOKENS {
            return Err("DirectX .x token count exceeds safety limit".into());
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
                    && !matches!(b[i], b';' | b',' | b'{' | b'}' | b'#' | b'"' | b'<')
                {
                    if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
                        break;
                    }
                    i += 1;
                }
                out.push(Tok::Word(src[start..i].to_string()));
            }
        }
    }
    Ok(out)
}

struct ParsedSkinWeight {
    joint_name: String,
    indices: Vec<usize>,
    weights: Vec<f32>,
    offset_matrix: [f64; 16],
}

struct ParsedMaterial {
    name: String,
    base_color: [f32; 4],
    emissive: [f32; 3],
    roughness: f32,
    texture_file: Option<String>,
}

struct ParsedMesh {
    name: String,
    node_idx: Option<usize>,
    verts: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    normals: Vec<[f32; 3]>,
    face_normals: Vec<Vec<usize>>,
    uvs: Vec<[f32; 2]>,
    face_mat_ids: Vec<usize>,
    materials: Vec<ParsedMaterial>,
    skin_weights: Vec<ParsedSkinWeight>,
}

struct ParsedAnimKey {
    key_type: i32,
    times: Vec<f64>,
    values: Vec<Vec<f64>>,
}

struct ParsedAnim {
    target_frame: String,
    keys: Vec<ParsedAnimKey>,
}

struct ParsedAnimSet {
    name: String,
    anims: Vec<ParsedAnim>,
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    ticks_per_second: f64,
    nodes: Vec<SceneNode>,
    node_by_name: HashMap<String, usize>,
    named_materials: HashMap<String, ParsedMaterial>,
    meshes: Vec<ParsedMesh>,
    anim_sets: Vec<ParsedAnimSet>,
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

    fn next_f64(&mut self) -> Result<f64, String> {
        match self.next() {
            Some(Tok::Word(w)) => {
                let v = w.parse::<f64>().map_err(|_| format!("expected float, got '{w}'"))?;
                Ok(if v.is_finite() { v } else { 0.0 })
            }
            other => Err(format!("expected float, got {other:?}")),
        }
    }

    fn next_i32(&mut self) -> Result<i32, String> {
        match self.next() {
            Some(Tok::Word(w)) => w.parse::<i32>().map_err(|_| format!("expected int, got '{w}'")),
            other => Err(format!("expected int, got {other:?}")),
        }
    }

    fn next_usize(&mut self) -> Result<usize, String> {
        let v = self.next_i32()?;
        usize::try_from(v).map_err(|_| format!("expected non-negative int, got {v}"))
    }

    fn expect_lbrace(&mut self) -> Result<(), String> {
        match self.next() {
            Some(Tok::LBrace) => Ok(()),
            other => Err(format!("expected '{{', got {other:?}")),
        }
    }

    fn skip_block_body(&mut self) {
        let mut depth = 1usize;
        while depth > 0 && self.pos < self.toks.len() {
            match self.next() {
                Some(Tok::LBrace) => depth += 1,
                Some(Tok::RBrace) => depth -= 1,
                _ => {}
            }
        }
    }

    /// Read optional block name + `{`.
    fn read_header(&mut self) -> Result<Option<String>, String> {
        let name = if let Some(Tok::Word(w)) = self.peek().cloned()
            && self.toks.get(self.pos + 1) == Some(&Tok::LBrace)
        {
            self.next();
            Some(w)
        } else {
            None
        };
        self.expect_lbrace()?;
        Ok(name)
    }

    fn parse_top_level(&mut self) -> Result<(), String> {
        while self.pos < self.toks.len() {
            let Some(Tok::Word(kw)) = self.next() else { continue };
            if kw.eq_ignore_ascii_case("template") {
                let _ = self.read_header();
                self.skip_block_body();
                continue;
            }
            if kw == "AnimTicksPerSecond" {
                let _ = self.read_header()?;
                if let Ok(tps) = self.next_f64()
                    && tps > 0.0
                {
                    self.ticks_per_second = tps;
                }
                self.skip_block_body();
            } else if kw == "Frame" {
                self.parse_frame(None, 0)?;
            } else if kw == "Mesh" {
                let name = self.read_header()?.unwrap_or_else(|| format!("mesh_{}", self.meshes.len()));
                let m = self.parse_mesh_body(name, None, 0)?;
                self.meshes.push(m);
            } else if kw == "Material" {
                let name = self.read_header()?.unwrap_or_else(|| format!("mat_{}", self.named_materials.len()));
                let m = self.parse_material_body(name.clone())?;
                self.named_materials.insert(name, m);
            } else if kw == "AnimationSet" {
                let name = self.read_header()?.unwrap_or_else(|| format!("anim_{}", self.anim_sets.len()));
                let set = self.parse_anim_set_body(name)?;
                self.anim_sets.push(set);
            } else if self.peek() == Some(&Tok::LBrace) || self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                let _ = self.read_header();
                self.skip_block_body();
            }
        }
        Ok(())
    }

    fn parse_frame(&mut self, parent: Option<usize>, depth: usize) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("DirectX Frame nesting exceeds limit".into());
        }
        let name = self.read_header()?.unwrap_or_else(|| format!("frame_{}", self.nodes.len()));
        let node_idx = self.nodes.len();
        self.nodes.push(SceneNode { name: name.clone(), parent, ..Default::default() });
        self.node_by_name.entry(name).or_insert(node_idx);

        while self.pos < self.toks.len() {
            if self.peek() == Some(&Tok::RBrace) {
                self.next();
                break;
            }
            let Some(Tok::Word(kw)) = self.next() else { continue };
            match kw.as_str() {
                "FrameTransformMatrix" => {
                    let _ = self.read_header()?;
                    let mut m = [0.0f64; 16];
                    for slot in &mut m {
                        *slot = self.next_f64()?;
                    }
                    self.skip_block_body();
                    let dm = DMat4::from_cols_array(&m);
                    let (s, r, t) = dm.to_scale_rotation_translation();
                    let n = &mut self.nodes[node_idx];
                    n.translation = t.to_array();
                    n.rotation = r.to_array();
                    n.scale = s.to_array();
                    n.matrix = Some(m);
                }
                "Frame" => {
                    self.parse_frame(Some(node_idx), depth + 1)?;
                }
                "Mesh" => {
                    let mname = self.read_header()?.unwrap_or_else(|| format!("mesh_{}", self.meshes.len()));
                    let m = self.parse_mesh_body(mname, Some(node_idx), depth + 1)?;
                    self.meshes.push(m);
                }
                _ => {
                    if self.peek() == Some(&Tok::LBrace) || self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                        let _ = self.read_header();
                        self.skip_block_body();
                    }
                }
            }
        }
        Ok(())
    }

    fn parse_mesh_body(&mut self, name: String, node_idx: Option<usize>, depth: usize) -> Result<ParsedMesh, String> {
        if depth > MAX_DEPTH {
            return Err("DirectX Mesh nesting exceeds limit".into());
        }
        let n_verts = self.next_usize()?;
        if n_verts > 5_000_000 {
            return Err(format!("DirectX mesh vertex count {n_verts} exceeds limit"));
        }
        let mut verts = Vec::with_capacity(n_verts);
        for _ in 0..n_verts {
            verts.push([self.next_f64()?, self.next_f64()?, self.next_f64()?]);
        }
        let n_faces = self.next_usize()?;
        if n_faces > 5_000_000 {
            return Err(format!("DirectX mesh face count {n_faces} exceeds limit"));
        }
        let mut faces = Vec::with_capacity(n_faces);
        for _ in 0..n_faces {
            let k = self.next_usize()?;
            if k > 1024 {
                return Err("DirectX face vertex count exceeds limit".into());
            }
            let mut f = Vec::with_capacity(k);
            for _ in 0..k {
                f.push(self.next_usize()?);
            }
            faces.push(f);
        }

        let mut normals = Vec::new();
        let mut face_normals = Vec::new();
        let mut uvs = Vec::new();
        let mut face_mat_ids = Vec::new();
        let mut materials = Vec::new();
        let mut skin_weights = Vec::new();

        while self.pos < self.toks.len() {
            if self.peek() == Some(&Tok::RBrace) {
                self.next();
                break;
            }
            let Some(Tok::Word(kw)) = self.next() else { continue };
            match kw.as_str() {
                "MeshNormals" => {
                    let _ = self.read_header()?;
                    let nn = self.next_usize()?;
                    if nn <= 5_000_000 {
                        normals.reserve(nn);
                        for _ in 0..nn {
                            normals.push([self.next_f64()? as f32, self.next_f64()? as f32, self.next_f64()? as f32]);
                        }
                        let nfn = self.next_usize()?;
                        if nfn <= 5_000_000 {
                            face_normals.reserve(nfn);
                            for _ in 0..nfn {
                                let k = self.next_usize()?;
                                let mut fn_idx = Vec::with_capacity(k.min(1024));
                                for _ in 0..k {
                                    fn_idx.push(self.next_usize()?);
                                }
                                face_normals.push(fn_idx);
                            }
                        }
                    }
                    self.skip_block_body();
                }
                "MeshTextureCoords" => {
                    let _ = self.read_header()?;
                    let nt = self.next_usize()?;
                    if nt <= 5_000_000 {
                        uvs.reserve(nt);
                        for _ in 0..nt {
                            uvs.push([self.next_f64()? as f32, self.next_f64()? as f32]);
                        }
                    }
                    self.skip_block_body();
                }
                "MeshMaterialList" => {
                    let _ = self.read_header()?;
                    let _n_mats = self.next_usize()?;
                    let n_fidx = self.next_usize()?;
                    if n_fidx <= 5_000_000 {
                        face_mat_ids.reserve(n_fidx);
                        for _ in 0..n_fidx {
                            face_mat_ids.push(self.next_usize()?);
                        }
                    }
                    while self.pos < self.toks.len() && self.peek() != Some(&Tok::RBrace) {
                        match self.peek().cloned() {
                            Some(Tok::Word(w)) if w == "Material" => {
                                self.next();
                                let mname = self.read_header()?.unwrap_or_else(|| format!("mat_{}", materials.len()));
                                materials.push(self.parse_material_body(mname)?);
                            }
                            Some(Tok::LBrace) => {
                                // Reference `{ mat_name }`
                                self.next();
                                if let Some(Tok::Word(ref_name)) = self.next()
                                    && let Some(m) = self.named_materials.get(&ref_name)
                                {
                                    materials.push(ParsedMaterial {
                                        name: m.name.clone(),
                                        base_color: m.base_color,
                                        emissive: m.emissive,
                                        roughness: m.roughness,
                                        texture_file: m.texture_file.clone(),
                                    });
                                }
                                self.skip_block_body();
                            }
                            _ => {
                                self.next();
                            }
                        }
                    }
                    if self.peek() == Some(&Tok::RBrace) {
                        self.next();
                    }
                }
                "SkinWeights" => {
                    let _ = self.read_header()?;
                    let joint_name = match self.next() {
                        Some(Tok::Str(s)) | Some(Tok::Word(s)) => s,
                        _ => String::new(),
                    };
                    let nw = self.next_usize()?;
                    if nw <= 5_000_000 {
                        let mut idxs = Vec::with_capacity(nw);
                        for _ in 0..nw {
                            idxs.push(self.next_usize()?);
                        }
                        let mut wts = Vec::with_capacity(nw);
                        for _ in 0..nw {
                            wts.push(self.next_f64()? as f32);
                        }
                        let mut mat = [0.0f64; 16];
                        for slot in &mut mat {
                            *slot = self.next_f64()?;
                        }
                        skin_weights.push(ParsedSkinWeight {
                            joint_name,
                            indices: idxs,
                            weights: wts,
                            offset_matrix: mat,
                        });
                    }
                    self.skip_block_body();
                }
                _ => {
                    if self.peek() == Some(&Tok::LBrace) || self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                        let _ = self.read_header();
                        self.skip_block_body();
                    }
                }
            }
        }

        Ok(ParsedMesh {
            name,
            node_idx,
            verts,
            faces,
            normals,
            face_normals,
            uvs,
            face_mat_ids,
            materials,
            skin_weights,
        })
    }

    fn parse_material_body(&mut self, name: String) -> Result<ParsedMaterial, String> {
        let r = self.next_f64()?;
        let g = self.next_f64()?;
        let b = self.next_f64()?;
        let a = self.next_f64()?;
        let power = self.next_f64()?;
        let _sr = self.next_f64()?;
        let _sg = self.next_f64()?;
        let _sb = self.next_f64()?;
        let er = self.next_f64()?;
        let eg = self.next_f64()?;
        let eb = self.next_f64()?;

        let mut texture_file = None;
        while self.pos < self.toks.len() && self.peek() != Some(&Tok::RBrace) {
            if let Some(Tok::Word(w)) = self.next() {
                if w == "TextureFileName" || w == "TextureFilename" {
                    let _ = self.read_header()?;
                    if let Some(Tok::Str(s)) = self.next()
                        && !s.trim().is_empty()
                    {
                        texture_file = Some(s);
                    }
                    self.skip_block_body();
                } else if self.peek() == Some(&Tok::LBrace) || self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                    let _ = self.read_header();
                    self.skip_block_body();
                }
            }
        }
        if self.peek() == Some(&Tok::RBrace) {
            self.next();
        }
        let roughness = if power > 1.0 { (2.0 / (power + 2.0)).sqrt().clamp(0.15, 0.95) as f32 } else { 0.85 };
        Ok(ParsedMaterial {
            name,
            base_color: [
                srgb_to_linear(r.clamp(0.0, 1.0)) as f32,
                srgb_to_linear(g.clamp(0.0, 1.0)) as f32,
                srgb_to_linear(b.clamp(0.0, 1.0)) as f32,
                a.clamp(0.0, 1.0) as f32,
            ],
            emissive: [
                srgb_to_linear(er.clamp(0.0, 1.0)) as f32,
                srgb_to_linear(eg.clamp(0.0, 1.0)) as f32,
                srgb_to_linear(eb.clamp(0.0, 1.0)) as f32,
            ],
            roughness,
            texture_file,
        })
    }

    fn parse_anim_set_body(&mut self, name: String) -> Result<ParsedAnimSet, String> {
        let mut anims = Vec::new();
        while self.pos < self.toks.len() && self.peek() != Some(&Tok::RBrace) {
            let Some(Tok::Word(kw)) = self.next() else { continue };
            if kw == "Animation" {
                let _ = self.read_header()?;
                let mut target_frame = String::new();
                let mut keys = Vec::new();
                while self.pos < self.toks.len() && self.peek() != Some(&Tok::RBrace) {
                    match self.peek().cloned() {
                        Some(Tok::LBrace) => {
                            // Target frame reference `{ FrameName }`
                            self.next();
                            if let Some(Tok::Word(f)) = self.next() {
                                target_frame = f;
                            }
                            self.skip_block_body();
                        }
                        Some(Tok::Word(w)) if w == "AnimationKey" => {
                            self.next();
                            let _ = self.read_header()?;
                            let key_type = self.next_i32()?;
                            let n_keys = self.next_usize()?;
                            if n_keys <= 1_000_000 {
                                let mut times = Vec::with_capacity(n_keys);
                                let mut values = Vec::with_capacity(n_keys);
                                for _ in 0..n_keys {
                                    let tick = self.next_f64()?;
                                    let nvals = self.next_usize()?;
                                    let mut vals = Vec::with_capacity(nvals.min(16));
                                    for _ in 0..nvals {
                                        vals.push(self.next_f64()?);
                                    }
                                    times.push(tick / self.ticks_per_second);
                                    values.push(vals);
                                }
                                keys.push(ParsedAnimKey { key_type, times, values });
                            }
                            self.skip_block_body();
                        }
                        _ => {
                            self.next();
                            if self.peek() == Some(&Tok::LBrace) || self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                                let _ = self.read_header();
                                self.skip_block_body();
                            }
                        }
                    }
                }
                if self.peek() == Some(&Tok::RBrace) {
                    self.next();
                }
                if !target_frame.is_empty() && !keys.is_empty() {
                    anims.push(ParsedAnim { target_frame, keys });
                }
            } else if self.peek() == Some(&Tok::LBrace) || self.toks.get(self.pos + 1) == Some(&Tok::LBrace) {
                let _ = self.read_header();
                self.skip_block_body();
            }
        }
        if self.peek() == Some(&Tok::RBrace) {
            self.next();
        }
        Ok(ParsedAnimSet { name, anims })
    }
}

fn push_material(path: &Path, pm: &ParsedMaterial, scene: &mut Scene) -> usize {
    let mut base_tex = None;
    if let Some(ref tex_rel) = pm.texture_file
        && let Ok(raw) = read_sibling_data(path, tex_rel, MAX_TEXTURE_BYTES)
        && let Ok(img) = image::load_from_memory(&raw)
    {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let tid = scene.textures.len();
        scene.textures.push(Texture { name: tex_rel.clone(), width: w, height: h, srgb: true, rgba8: rgba.into_raw() });
        base_tex = Some(tid);
    }
    let idx = scene.materials.len();
    scene.materials.push(PbrMaterial {
        name: pm.name.clone(),
        base_color: pm.base_color,
        base_color_texture: base_tex,
        emissive: pm.emissive,
        roughness: pm.roughness,
        metallic: 0.0,
        alpha_mode: if pm.base_color[3] < 0.999 { AlphaMode::Blend } else { AlphaMode::Opaque },
        double_sided: true,
        ..Default::default()
    });
    idx
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    if bytes.len() < 16 || &bytes[0..4] != b"xof " {
        return Err(LoadError::Parse(format!("{}: missing DirectX 'xof ' header", path.display())));
    }
    let fmt = &bytes[8..12];
    if fmt != b"txt " {
        let fmt_str = String::from_utf8_lossy(fmt);
        return Err(LoadError::UnsupportedFormat(format!(
            "{}: DirectX .x subformat '{fmt_str}' is not supported (ASCII 'txt ' supported)",
            path.display()
        )));
    }
    let body = std::str::from_utf8(&bytes[16..])
        .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in DirectX .x text", path.display())))?;
    let toks = tokenize(body).map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;

    let mut parser = Parser {
        toks,
        pos: 0,
        ticks_per_second: 4800.0,
        nodes: Vec::new(),
        node_by_name: HashMap::new(),
        named_materials: HashMap::new(),
        meshes: Vec::new(),
        anim_sets: Vec::new(),
    };
    parser.parse_top_level().map_err(|e| LoadError::Parse(format!("{}: {e}", path.display())))?;

    if parser.meshes.is_empty() {
        return Err(LoadError::Parse(format!("{}: DirectX .x file contains no meshes", path.display())));
    }

    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("directx");
    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), "DirectX .x".into());
    scene.nodes = parser.nodes;

    // Precompute world transforms for every node so non-skinned meshes sit at their authored Frame transforms.
    let node_world = |nodes: &[SceneNode], mut idx: usize| -> DMat4 {
        let mut chain = Vec::new();
        for _ in 0..MAX_DEPTH {
            let n = &nodes[idx];
            let local = n.matrix.map(|m| DMat4::from_cols_array(&m)).unwrap_or_else(|| {
                DMat4::from_scale_rotation_translation(
                    DVec3::from_array(n.scale),
                    DQuat::from_xyzw(n.rotation[0], n.rotation[1], n.rotation[2], n.rotation[3]),
                    DVec3::from_array(n.translation),
                )
            });
            chain.push(local);
            if let Some(p) = n.parent {
                idx = p;
            } else {
                break;
            }
        }
        chain.into_iter().rev().fold(DMat4::IDENTITY, |acc, m| acc * m)
    };

    for pm in parser.meshes {
        let mat_indices: Vec<usize> = pm.materials.iter().map(|m| push_material(path, m, &mut scene)).collect();
        let has_skin = !pm.skin_weights.is_empty();

        // Keep origin=[0,0,0] for skinned meshes so inverse_bind_matrices apply directly without origin rebasing.
        let origin = if has_skin {
            [0.0; 3]
        } else {
            let mut b = Aabb::EMPTY;
            for &v in &pm.verts {
                b.grow(v);
            }
            if !b.is_empty() { b.center().to_array() } else { [0.0; 3] }
        };

        // Group faces by material slot (0 when no MeshMaterialList).
        let num_groups = mat_indices.len().max(1);
        let mut group_faces: Vec<Vec<usize>> = vec![Vec::new(); num_groups];
        for fi in 0..pm.faces.len() {
            let mid = pm.face_mat_ids.get(fi).copied().unwrap_or(0).min(num_groups - 1);
            group_faces[mid].push(fi);
        }

        // Precompute top-4 skin influences per original vertex index.
        let mut skin_joint_nodes = Vec::new();
        let mut skin_ibms = Vec::new();
        let mut vert_influences: Vec<Vec<(u16, f32)>> =
            if has_skin { vec![Vec::new(); pm.verts.len()] } else { Vec::new() };
        if has_skin {
            for sw in &pm.skin_weights {
                if let Some(&jnode) = parser.node_by_name.get(&sw.joint_name) {
                    let j_local = skin_joint_nodes.len() as u16;
                    skin_joint_nodes.push(jnode);
                    skin_ibms.push(sw.offset_matrix);
                    for (&vi, &w) in sw.indices.iter().zip(&sw.weights) {
                        if vi < vert_influences.len() && w > 1e-6 && w.is_finite() {
                            vert_influences[vi].push((j_local, w));
                        }
                    }
                }
            }
        }

        for (g, fis) in group_faces.into_iter().enumerate() {
            if fis.is_empty() {
                continue;
            }
            let mut positions = Vec::new();
            let mut normals = Vec::new();
            let mut uvs = if !pm.uvs.is_empty() { Some(Vec::new()) } else { None };
            let mut indices = Vec::new();
            let mut orig_vids = Vec::new();
            let mut any_authored_nrm = false;

            for fi in fis {
                let face = &pm.faces[fi];
                if face.len() < 3 {
                    continue;
                }
                let fni = pm.face_normals.get(fi);
                for k in 1..face.len() - 1 {
                    let tri_v = [face[0], face[k], face[k + 1]];
                    if tri_v.iter().any(|&vi| vi >= pm.verts.len()) {
                        continue;
                    }
                    let tri_n = [0usize, k, k + 1];
                    let base = positions.len() as u32;
                    let mut n_sum = glam::Vec3::ZERO;
                    for (slot, &vi) in tri_v.iter().enumerate() {
                        let p = pm.verts[vi];
                        positions.push([
                            (p[0] - origin[0]) as f32,
                            (p[1] - origin[1]) as f32,
                            (p[2] - origin[2]) as f32,
                        ]);
                        orig_vids.push(vi);
                        if let Some(n_arr) = fni
                            && let Some(&ni) = n_arr.get(tri_n[slot])
                            && let Some(&nv) = pm.normals.get(ni)
                        {
                            normals.push(nv);
                            n_sum += glam::Vec3::from_array(nv);
                            any_authored_nrm = true;
                        } else {
                            normals.push([0.0, 1.0, 0.0]);
                        }
                        if let Some(ref mut uv_out) = uvs {
                            uv_out.push(pm.uvs.get(vi).copied().unwrap_or([0.0, 0.0]));
                        }
                    }
                    // Orient triangle to match authored normals when available.
                    let p0 = glam::Vec3::from_array(positions[base as usize]);
                    let p1 = glam::Vec3::from_array(positions[base as usize + 1]);
                    let p2 = glam::Vec3::from_array(positions[base as usize + 2]);
                    let geom_n = (p1 - p0).cross(p2 - p0);
                    if any_authored_nrm && geom_n.dot(n_sum) < 0.0 {
                        indices.extend_from_slice(&[base, base + 2, base + 1]);
                    } else {
                        indices.extend_from_slice(&[base, base + 1, base + 2]);
                    }
                }
            }
            if indices.is_empty() {
                continue;
            }
            let final_normals = if any_authored_nrm { normals } else { compute_smooth_normals(&positions, &indices) };
            let mesh_idx = scene.meshes.len();
            let mesh_name = if num_groups > 1 { format!("{}_mat{g}", pm.name) } else { pm.name.clone() };
            let base_pos_clone = if has_skin && !skin_joint_nodes.is_empty() { Some(positions.clone()) } else { None };
            let base_nrm_clone =
                if has_skin && !skin_joint_nodes.is_empty() { Some(final_normals.clone()) } else { None };
            scene.meshes.push(
                MeshData {
                    name: mesh_name.clone(),
                    origin,
                    positions,
                    normals: Some(final_normals),
                    uvs,
                    indices,
                    ..Default::default()
                }
                .into(),
            );
            let inst_idx = scene.instances.len();
            let xform = if has_skin && !skin_joint_nodes.is_empty() {
                DMat4::IDENTITY
            } else if let Some(ni) = pm.node_idx {
                node_world(&scene.nodes, ni)
            } else {
                DMat4::IDENTITY
            };
            scene.instances.push(Instance {
                name: mesh_name,
                geometry: Geometry::Mesh(mesh_idx),
                material: mat_indices.get(g).copied(),
                transform: xform.to_cols_array(),
                visible: true,
                source_id: inst_idx as u64 + 1,
            });
            if let Some(ni) = pm.node_idx
                && !has_skin
            {
                scene.nodes[ni].instances.push(inst_idx);
            }
            if let (Some(base_positions), Some(base_normals)) = (base_pos_clone, base_nrm_clone) {
                let joint_bind_pos: Vec<DVec3> =
                    skin_ibms.iter().map(|m| DMat4::from_cols_array(m).inverse().col(3).truncate()).collect();
                let mut joint_indices = Vec::with_capacity(orig_vids.len());
                let mut joint_weights = Vec::with_capacity(orig_vids.len());
                for (corner_i, &vi) in orig_vids.iter().enumerate() {
                    let mut inf = vert_influences[vi].clone();
                    inf.sort_by(|a, b| b.1.total_cmp(&a.1));
                    inf.truncate(4);
                    let sum: f32 = inf.iter().map(|x| x.1).sum();
                    let mut ji = [0u16; 4];
                    let mut jw = [0.0f32; 4];
                    if sum > 1e-6 {
                        for (slot, (j, w)) in inf.into_iter().enumerate() {
                            ji[slot] = j;
                            jw[slot] = w / sum;
                        }
                    } else {
                        // Vertex only referenced unauthored leaf joints: attach to the nearest authored joint in bind pose.
                        let vp = DVec3::new(
                            f64::from(base_positions[corner_i][0]),
                            f64::from(base_positions[corner_i][1]),
                            f64::from(base_positions[corner_i][2]),
                        );
                        let nearest = joint_bind_pos
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| a.distance_squared(vp).total_cmp(&b.distance_squared(vp)))
                            .map_or(0, |(idx, _)| idx as u16);
                        ji[0] = nearest;
                        jw[0] = 1.0;
                    }
                    joint_indices.push(ji);
                    joint_weights.push(jw);
                }
                let bind_node = pm.node_idx.unwrap_or(0);
                scene.skins.push(SkinBinding {
                    mesh: mesh_idx,
                    node: bind_node,
                    instances: vec![inst_idx],
                    joints: skin_joint_nodes.clone(),
                    inverse_bind_matrices: skin_ibms.clone(),
                    joint_indices,
                    joint_weights,
                    base_positions,
                    base_normals: Some(base_normals),
                });
            }
        }
    }

    // Build AnimationClips from AnimationSets.
    for aset in parser.anim_sets {
        let mut channels = Vec::new();
        let mut duration = 0.0f64;
        for anim in aset.anims {
            let Some(&node) = parser.node_by_name.get(&anim.target_frame) else { continue };
            for key in anim.keys {
                if key.times.is_empty() {
                    continue;
                }
                if let Some(&last_t) = key.times.last() {
                    duration = duration.max(last_t);
                }
                match key.key_type {
                    0 => {
                        // DirectX rotation quaternion (w, x, y, z) -> column-vector (-x, -y, -z, w).
                        let mut flat = Vec::with_capacity(key.values.len() * 4);
                        for v in &key.values {
                            if v.len() >= 4 {
                                let q = DQuat::from_xyzw(-v[1], -v[2], -v[3], v[0]);
                                let q = if q.length_squared() > 0.0 { q.normalize() } else { DQuat::IDENTITY };
                                flat.extend_from_slice(&q.to_array());
                            } else {
                                flat.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
                            }
                        }
                        channels.push(AnimationChannel {
                            node,
                            path: ChannelPath::Rotation,
                            interpolation: Interpolation::Linear,
                            times: key.times,
                            values: flat,
                        });
                    }
                    1 | 2 => {
                        let path = if key.key_type == 1 { ChannelPath::Scale } else { ChannelPath::Translation };
                        let fallback = if key.key_type == 1 { [1.0; 3] } else { [0.0; 3] };
                        let mut flat = Vec::with_capacity(key.values.len() * 3);
                        for v in &key.values {
                            if v.len() >= 3 {
                                flat.extend_from_slice(&v[..3]);
                            } else {
                                flat.extend_from_slice(&fallback);
                            }
                        }
                        channels.push(AnimationChannel {
                            node,
                            path,
                            interpolation: Interpolation::Linear,
                            times: key.times,
                            values: flat,
                        });
                    }
                    4 => {
                        // 4x4 matrix keys -> decompose into T, R, S channels.
                        let (mut ts, mut rs, mut ss) = (
                            Vec::with_capacity(key.values.len() * 3),
                            Vec::with_capacity(key.values.len() * 4),
                            Vec::with_capacity(key.values.len() * 3),
                        );
                        for v in &key.values {
                            if v.len() >= 16 {
                                let mut arr = [0.0; 16];
                                arr.copy_from_slice(&v[..16]);
                                let (s, r, t) = DMat4::from_cols_array(&arr).to_scale_rotation_translation();
                                ts.extend_from_slice(&t.to_array());
                                rs.extend_from_slice(&r.to_array());
                                ss.extend_from_slice(&s.to_array());
                            } else {
                                ts.extend_from_slice(&[0.0; 3]);
                                rs.extend_from_slice(&[0.0, 0.0, 0.0, 1.0]);
                                ss.extend_from_slice(&[1.0; 3]);
                            }
                        }
                        channels.push(AnimationChannel {
                            node,
                            path: ChannelPath::Translation,
                            interpolation: Interpolation::Linear,
                            times: key.times.clone(),
                            values: ts,
                        });
                        channels.push(AnimationChannel {
                            node,
                            path: ChannelPath::Rotation,
                            interpolation: Interpolation::Linear,
                            times: key.times.clone(),
                            values: rs,
                        });
                        channels.push(AnimationChannel {
                            node,
                            path: ChannelPath::Scale,
                            interpolation: Interpolation::Linear,
                            times: key.times,
                            values: ss,
                        });
                    }
                    _ => {}
                }
            }
        }
        if !channels.is_empty() {
            scene.animations.push(AnimationClip { name: aset.name, duration, channels });
        }
    }

    // Apply rest pose skinning immediately so static viewing matches the authored skeleton rest pose.
    if !scene.skins.is_empty() {
        scene.evaluate_animation(&[], 0.0);
    }

    let total_tris: usize = scene.meshes.iter().map(|m| m.triangle_count()).sum();
    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as DirectX .x (forced by --force-reader={h})", path.display()),
        None => format!(
            "loaded {} as DirectX .x ({} meshes, {total_tris} tris, {} skin(s), {} anim(s))",
            path.display(),
            scene.meshes.len(),
            scene.skins.len(),
            scene.animations.len()
        ),
    });
    scene.touch();
    Ok(scene)
}
