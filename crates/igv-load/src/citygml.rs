//! Native CityGML (`.gml` / `.citygml`) XML 3D building/geometry reader.
//!
//! Parses `<gml:Polygon>` exterior rings (`<gml:posList>` and `<gml:pos>`), projects arbitrary 3D polygons onto their
//! Newell plane for robust ear-clipping triangulation, preserves geodetic/UTM coordinate precision via `MeshData::origin`,
//! and binds `<app:X3DMaterial>` diffuse/emissive/transparency materials by `#gml:id` target.

use glam::DVec3;
use igv_scene::{Aabb, AlphaMode, LoadError, MeshData, PbrMaterial, Scene, srgb_to_linear};
use std::collections::HashMap;
use std::path::Path;

const MAX_POLYGONS: usize = 500_000;
const MAX_VERTS_PER_POLY: usize = 4096;

pub(crate) fn is_citygml_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gml") || e.eq_ignore_ascii_case("citygml"))
}

pub(crate) fn is_citygml_hint(hint: &str) -> bool {
    let h = hint.trim().trim_start_matches('.');
    h.eq_ignore_ascii_case("gml") || h.eq_ignore_ascii_case("citygml")
}

pub(crate) fn looks_like_citygml(bytes: &[u8]) -> bool {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]);
    head.contains("CityModel") || head.contains("opengis.net/citygml")
}

fn parse_f64_list(text: &str) -> Vec<f64> {
    text.split_ascii_whitespace().filter_map(|t| t.parse::<f64>().ok()).filter(|v| v.is_finite()).collect()
}

fn parse_rgb_linear(text: &str) -> Option<[f32; 3]> {
    let v = parse_f64_list(text);
    if v.len() >= 3 {
        Some([
            srgb_to_linear(v[0].clamp(0.0, 1.0)) as f32,
            srgb_to_linear(v[1].clamp(0.0, 1.0)) as f32,
            srgb_to_linear(v[2].clamp(0.0, 1.0)) as f32,
        ])
    } else {
        None
    }
}

/// Triangulate a simple 2D polygon via ear clipping (O(n^2) with safety cap, fan fallback for degenerate polygons).
pub(crate) fn triangulate_polygon_2d(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    // Signed area to ensure counter-clockwise winding in 2D projection.
    let mut area2 = 0.0f64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    let mut ring: Vec<usize> = if area2 < 0.0 { (0..n).rev().collect() } else { (0..n).collect() };
    let flip = area2 < 0.0;

    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let point_in_tri = |p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]| -> bool {
        let c1 = cross(a, b, p);
        let c2 = cross(b, c, p);
        let c3 = cross(c, a, p);
        c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
    };

    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = n * 4;
    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            let (a, b, c) = (pts[prev], pts[curr], pts[next]);
            if cross(a, b, c) <= 1e-12 {
                continue;
            }
            let mut empty = true;
            for (j, &idx) in ring.iter().enumerate() {
                if j == i || j == (i + m - 1) % m || j == (i + 1) % m {
                    continue;
                }
                if point_in_tri(pts[idx], a, b, c) {
                    empty = false;
                    break;
                }
            }
            if empty {
                tris.push(if flip { [prev, next, curr] } else { [prev, curr, next] });
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if ring.len() == 3 {
        tris.push(if flip { [ring[0], ring[2], ring[1]] } else { [ring[0], ring[1], ring[2]] });
    } else if ring.len() > 3 {
        // Fallback fan on remaining degenerate ring.
        for i in 1..ring.len() - 1 {
            tris.push(if flip { [ring[0], ring[i + 1], ring[i]] } else { [ring[0], ring[i], ring[i + 1]] });
        }
    }
    tris
}

/// Newell plane normal + 2D basis projection for a 3D polygon ring.
pub(crate) fn triangulate_polygon_3d(ring: &[DVec3]) -> (Vec<[usize; 3]>, DVec3) {
    if ring.len() < 3 {
        return (Vec::new(), DVec3::Z);
    }
    let mut n = DVec3::ZERO;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    let normal = n.try_normalize().unwrap_or(DVec3::Z);
    let ref_axis = if normal.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_axis.cross(normal).normalize();
    let v = normal.cross(u);
    let origin = ring[0];
    let pts2: Vec<[f64; 2]> = ring
        .iter()
        .map(|&p| {
            let d = p - origin;
            [d.dot(u), d.dot(v)]
        })
        .collect();
    (triangulate_polygon_2d(&pts2), normal)
}

fn read_linear_ring(ring_node: roxmltree::Node<'_, '_>) -> Vec<DVec3> {
    let mut coords = Vec::new();
    for child in ring_node.children().filter(|c| c.is_element()) {
        match child.tag_name().name() {
            "posList" => {
                if let Some(txt) = child.text() {
                    coords.extend(parse_f64_list(txt));
                }
            }
            "pos" => {
                if let Some(txt) = child.text() {
                    coords.extend(parse_f64_list(txt));
                }
            }
            "coordinates" => {
                if let Some(txt) = child.text() {
                    for tok in txt.split(|c: char| c.is_ascii_whitespace() || c == ',') {
                        if let Ok(v) = tok.parse::<f64>()
                            && v.is_finite()
                        {
                            coords.push(v);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut pts: Vec<DVec3> =
        coords.as_chunks::<3>().0.iter().take(MAX_VERTS_PER_POLY).map(|c| DVec3::new(c[0], c[1], c[2])).collect();
    if pts.len() >= 2 && pts.first().unwrap().distance_squared(*pts.last().unwrap()) < 1e-18 {
        pts.pop();
    }
    pts
}

pub(crate) fn load(path: &Path, bytes: &[u8], forced: Option<&str>) -> Result<Scene, LoadError> {
    let xml = std::str::from_utf8(bytes)
        .map_err(|_| LoadError::Parse(format!("{}: invalid UTF-8 in CityGML XML", path.display())))?;
    let doc = roxmltree::Document::parse(xml)
        .map_err(|e| LoadError::Parse(format!("{}: CityGML XML parse error: {e}", path.display())))?;

    // 1. Collect X3DMaterial definitions and their `#target` polygon IDs.
    let mut materials: Vec<PbrMaterial> = Vec::new();
    let mut target_to_mat: HashMap<String, usize> = HashMap::new();
    for node in doc.descendants().filter(|n| n.is_element() && n.tag_name().name() == "X3DMaterial") {
        let mut diffuse = [0.75f32, 0.75, 0.75];
        let mut emissive = [0.0f32; 3];
        let mut opacity = 1.0f32;
        let mut targets = Vec::new();
        for c in node.children().filter(|c| c.is_element()) {
            match c.tag_name().name() {
                "diffuseColor" => {
                    if let Some(rgb) = c.text().and_then(parse_rgb_linear) {
                        diffuse = rgb;
                    }
                }
                "emissiveColor" => {
                    if let Some(rgb) = c.text().and_then(parse_rgb_linear) {
                        emissive = rgb;
                    }
                }
                "transparency" => {
                    if let Some(t) = c.text().and_then(|s| s.trim().parse::<f32>().ok())
                        && t.is_finite()
                    {
                        opacity = (1.0 - t).clamp(0.0, 1.0);
                    }
                }
                "target" => {
                    if let Some(t) = c.text().map(str::trim).filter(|s| !s.is_empty()) {
                        targets.push(t.trim_start_matches('#').to_string());
                    }
                }
                _ => {}
            }
        }
        let mat_idx = materials.len();
        materials.push(PbrMaterial {
            name: format!("citygml_mat_{mat_idx}"),
            base_color: [diffuse[0], diffuse[1], diffuse[2], opacity],
            emissive,
            roughness: 0.85,
            metallic: 0.0,
            alpha_mode: if opacity < 0.999 { AlphaMode::Blend } else { AlphaMode::Opaque },
            double_sided: true,
            ..Default::default()
        });
        for t in targets {
            target_to_mat.entry(t).or_insert(mat_idx);
        }
    }

    // 2. Extract and triangulate every `<Polygon>` exterior ring grouped by material index.
    type TriList = Vec<([DVec3; 3], [f32; 3])>;
    let mut grouped: HashMap<Option<usize>, TriList> = HashMap::new();
    let mut bounds = Aabb::EMPTY;
    let mut poly_count = 0usize;

    for poly in doc.descendants().filter(|n| n.is_element() && n.tag_name().name() == "Polygon") {
        if poly_count >= MAX_POLYGONS {
            break;
        }
        let Some(ring_node) = poly
            .children()
            .find(|c| c.is_element() && c.tag_name().name() == "exterior")
            .and_then(|ext| ext.children().find(|c| c.is_element() && c.tag_name().name() == "LinearRing"))
        else {
            continue;
        };
        let ring = read_linear_ring(ring_node);
        if ring.len() < 3 {
            continue;
        }
        poly_count += 1;
        // Resolve material from polygon's own `gml:id` or an ancestor surface's `gml:id`.
        let mut mat_idx = None;
        let mut cur = Some(poly);
        for _ in 0..5 {
            let Some(n) = cur else { break };
            if let Some(id) = n.attributes().find(|a| a.name() == "id").map(|a| a.value())
                && let Some(&m) = target_to_mat.get(id)
            {
                mat_idx = Some(m);
                break;
            }
            cur = n.parent();
        }

        let (tris, normal) = triangulate_polygon_3d(&ring);
        let n32 = [normal.x as f32, normal.y as f32, normal.z as f32];
        let bucket = grouped.entry(mat_idx).or_default();
        for [a, b, c] in tris {
            let tri = [ring[a], ring[b], ring[c]];
            for p in &tri {
                bounds.grow(p.to_array());
            }
            bucket.push((tri, n32));
        }
    }

    if grouped.is_empty() || bounds.is_empty() {
        return Err(LoadError::Parse(format!("{}: CityGML contains no triangulable polygons", path.display())));
    }

    let origin = bounds.center().to_array();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("citygml");
    let mut scene = Scene::new(stem);
    scene.metadata.insert("format".into(), "CityGML".into());
    scene.metadata.insert("up".into(), "+z".into());
    scene.materials = materials;

    let mut total_tris = 0usize;
    let mut keys: Vec<Option<usize>> = grouped.keys().copied().collect();
    keys.sort_unstable();
    for mat_idx in keys {
        let Some(tris) = grouped.remove(&mat_idx) else { continue };
        let mut positions = Vec::with_capacity(tris.len() * 3);
        let mut normals = Vec::with_capacity(tris.len() * 3);
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for (tri, n) in tris {
            let base = positions.len() as u32;
            for p in tri {
                positions.push([(p.x - origin[0]) as f32, (p.y - origin[1]) as f32, (p.z - origin[2]) as f32]);
                normals.push(n);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2]);
            total_tris += 1;
        }
        let name = match mat_idx {
            Some(i) => format!("{stem}_mat{i}"),
            None => stem.into(),
        };
        scene.add_mesh(
            MeshData { name, origin, positions, normals: Some(normals), indices, ..Default::default() },
            mat_idx,
        );
    }

    scene.provenance.push(match forced {
        Some(h) => format!("loaded {} as CityGML (forced by --force-reader={h})", path.display()),
        None => format!("loaded {} as CityGML ({poly_count} polygons, {total_tris} triangles)", path.display()),
    });
    scene.touch();
    Ok(scene)
}
