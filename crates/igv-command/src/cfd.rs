//! CFD post-processing commands: `slice`, `clip`, `iso_surface` and `glyphs`.
//!
//! Each runs a pure CPU pass from `igv_scene::volume` over a volume (or, for `slice` and `clip`, a surface mesh) and
//! adds the result to the scene as a new mesh, so colouring, export and the agent tools apply to it unchanged.
//! Planes are in the source's own coordinates (instance transforms are not applied).

use crate::{CommandError, CommandSpec, Session, num, obj, str_param, vec3_param};
use igv_scene::{GlyphOptions, GlyphShape, MeshData, Plane};
use serde_json::{Value, json};

pub(crate) fn specs() -> Vec<CommandSpec> {
    let vec3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    let plane_source = |extra: Value| {
        let mut props = json!({
            "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
            "mesh": {"type": "integer", "minimum": 0, "description": "Index into the scene's meshes (surface slice or clip) instead of a volume."},
            "origin": vec3.clone(),
            "normal": vec3.clone(),
            "name": {"type": "string", "description": "Name of the new mesh."},
        });
        for (k, v) in extra.as_object().into_iter().flatten() {
            props[k] = v.clone();
        }
        props
    };
    vec![
        CommandSpec {
            name: "slice",
            summary: "Cut the volume (or a surface mesh) with a plane and add the cut as a new mesh. Point fields are interpolated, so it can be coloured by any field. origin defaults to the centre of the source bounds. A volume gives triangles; a surface mesh gives line segments.",
            params: obj(plane_source(json!({})), &["normal"]),
        },
        CommandSpec {
            name: "clip",
            summary: "Keep one half-space of the volume (as its closed outer surface, with the cut capped) or of a surface mesh (triangles cut at the plane) and add it as a new mesh. keep is the side the normal points to (positive, the default) or the other (negative).",
            params: obj(
                plane_source(json!({"keep": {"type": "string", "enum": ["positive", "negative"], "default": "positive"}})),
                &["normal"],
            ),
        },
        CommandSpec {
            name: "iso_surface",
            summary: "Iso-surface of a point field of a volume at a value (marching tetrahedra), added as a new mesh with the other point fields interpolated.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "default": 0},
                    "field": {"type": "string", "description": "Name of a point array. Vector arrays are contoured by magnitude."},
                    "value": {"type": "number"},
                    "name": {"type": "string"},
                }),
                &["field", "value"],
            ),
        },
        CommandSpec {
            name: "glyphs",
            summary: "Add arrow glyphs for a vector array of a volume or mesh as a new mesh. Arrows sit at the points (point arrays) or cell centres (cell arrays), point along the vector and are as long as magnitude * scale; by default the longest is 5% of the bounds diagonal. More than max_count arrows are subsampled at an even stride. The glyph vertices carry '<field> magnitude' and the vector, so they can be coloured. normals: true uses the mesh normals as the vector (F3D --normal-glyphs).",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"type": "integer", "minimum": 0, "description": "Index into the scene's meshes instead of a volume."},
                    "field": {"type": "string", "description": "Name of a 2- or 3-component array. Not needed with normals."},
                    "normals": {"type": "boolean", "default": false, "description": "Use the mesh vertex normals as the vector field."},
                    "scale": {"type": "number", "exclusiveMinimum": 0, "description": "Arrow length per unit of magnitude, in source units. Default: the longest arrow is 5% of the bounds diagonal."},
                    "relative_scale": {"type": "number", "exclusiveMinimum": 0, "default": 1, "description": "Multiplier on the default scale (ignored when scale is given)."},
                    "max_count": {"type": "integer", "minimum": 1, "default": 2000},
                    "mode": {"type": "string", "enum": ["arrow", "cone"], "default": "arrow"},
                    "name": {"type": "string"},
                }),
                &[],
            ),
        },
    ]
}

enum Source {
    Volume(usize),
    Mesh(usize),
}

fn index(p: &Value, k: &str) -> Result<Option<usize>, CommandError> {
    match p.get(k) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|i| Some(i as usize))
            .ok_or_else(|| CommandError::params(format!("{k} must be a non-negative integer"))),
    }
}

impl Session {
    fn cfd_source(&self, p: &Value) -> Result<Source, CommandError> {
        match (index(p, "volume")?, index(p, "mesh")?) {
            (Some(_), Some(_)) => Err(CommandError::params("give volume or mesh, not both")),
            (Some(i), None) if i < self.scene.volumes.len() => Ok(Source::Volume(i)),
            (Some(i), None) => Err(CommandError::new(
                "not_found",
                format!("no volume {i} (the scene has {} volumes)", self.scene.volumes.len()),
            )),
            (None, Some(i)) if i < self.scene.meshes.len() => Ok(Source::Mesh(i)),
            (None, Some(i)) => Err(CommandError::new(
                "not_found",
                format!("no mesh {i} (the scene has {} meshes)", self.scene.meshes.len()),
            )),
            (None, None) if !self.scene.volumes.is_empty() => Ok(Source::Volume(0)),
            (None, None) if !self.scene.meshes.is_empty() => Ok(Source::Mesh(0)),
            (None, None) => Err(CommandError::new("not_found", "the scene has no volumes or meshes")),
        }
    }

    fn cfd_plane(&self, p: &Value, src: &Source) -> Result<Plane, CommandError> {
        let normal = vec3_param(p, "normal")?.ok_or_else(|| CommandError::params("normal is required: [x, y, z]"))?;
        let origin = match vec3_param(p, "origin")? {
            Some(o) => o,
            None => {
                let b = match src {
                    Source::Volume(i) => self.scene.volumes[*i].bounds(),
                    Source::Mesh(i) => self.scene.meshes[*i].bounds(),
                };
                if b.is_empty() { [0.0; 3] } else { b.center().to_array() }
            }
        };
        Plane::new(origin, normal).ok_or_else(|| CommandError::params("normal must be a non-zero vector"))
    }

    pub(crate) fn cfd_command(&mut self, name: &str, p: &Value) -> Result<Value, CommandError> {
        let (mut mesh, from) = if name == "glyphs" {
            let opts = glyph_options(p)?;
            let normals = p.get("normals").and_then(Value::as_bool).unwrap_or(false);
            let src = if normals && index(p, "volume")?.is_none() && index(p, "mesh")?.is_none() {
                if self.scene.meshes.is_empty() {
                    return Err(CommandError::new("not_found", "the scene has no meshes"));
                }
                Source::Mesh(0)
            } else {
                self.cfd_source(p)?
            };
            match src {
                Source::Mesh(i) if normals => (
                    igv_scene::glyphs_normals(&self.scene.meshes[i], &opts)
                        .map_err(|e| CommandError::new("invalid_params", e))?,
                    format!("mesh {i}"),
                ),
                _ if normals => return Err(CommandError::params("normals needs a mesh, not a volume")),
                Source::Volume(i) => (
                    igv_scene::glyphs_volume(&self.scene.volumes[i], str_param(p, "field")?, &opts)
                        .map_err(|e| CommandError::new("invalid_params", e))?,
                    format!("volume {i}"),
                ),
                Source::Mesh(i) => (
                    igv_scene::glyphs_mesh(&self.scene.meshes[i], str_param(p, "field")?, &opts)
                        .map_err(|e| CommandError::new("invalid_params", e))?,
                    format!("mesh {i}"),
                ),
            }
        } else if name == "iso_surface" {
            let i = index(p, "volume")?.unwrap_or(0);
            let vol = self.scene.volumes.get(i).ok_or_else(|| {
                CommandError::new("not_found", format!("no volume {i} (the scene has {} volumes)", self.scene.volumes.len()))
            })?;
            let field = str_param(p, "field")?;
            if p.get("value").and_then(Value::as_f64).is_none() {
                return Err(CommandError::params("value is required and must be a number"));
            }
            let m = igv_scene::iso_surface(vol, field, num(p, "value", 0.0))
                .map_err(|e| CommandError::new("invalid_params", e))?;
            (m, format!("volume {i}"))
        } else {
            let src = self.cfd_source(p)?;
            let mut plane = self.cfd_plane(p, &src)?;
            if name == "clip" {
                match p.get("keep").and_then(Value::as_str).unwrap_or("positive") {
                    "positive" => {}
                    "negative" => plane = plane.flipped(),
                    other => {
                        return Err(CommandError::params(format!("keep must be positive or negative, not '{other}'")));
                    }
                }
            }
            match (name, src) {
                ("slice", Source::Volume(i)) => {
                    (igv_scene::slice_volume(&self.scene.volumes[i], &plane), format!("volume {i}"))
                }
                ("clip", Source::Volume(i)) => {
                    (igv_scene::clip_volume(&self.scene.volumes[i], &plane), format!("volume {i}"))
                }
                ("slice", Source::Mesh(i)) => {
                    (igv_scene::slice_mesh(&self.scene.meshes[i], &plane), format!("mesh {i}"))
                }
                (_, Source::Mesh(i)) => (igv_scene::clip_mesh(&self.scene.meshes[i], &plane), format!("mesh {i}")),
                (_, Source::Volume(_)) => return Err(CommandError::new("unknown_command", name.to_string())),
            }
        };
        if let Some(n) = p.get("name").and_then(Value::as_str) {
            mesh.name = n.to_string();
        }
        if mesh.indices.is_empty() && mesh.lines.is_empty() {
            return Ok(json!({"added": false, "empty": true, "source": from, "message": "the result has no geometry"}));
        }
        let mut out = summarize(&mesh);
        let instance = self.scene.add_mesh(mesh, None);
        out["added"] = json!(true);
        out["source"] = json!(from);
        out["instance"] = json!(instance);
        out["mesh"] = json!(self.scene.meshes.len() - 1);
        Ok(out)
    }
}

fn glyph_options(p: &Value) -> Result<GlyphOptions, CommandError> {
    let positive = |k: &str| -> Result<Option<f64>, CommandError> {
        match p.get(k) {
            None => Ok(None),
            Some(v) => v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0)
                .map(Some)
                .ok_or_else(|| CommandError::params(format!("{k} must be a positive number"))),
        }
    };
    let mut o = GlyphOptions { scale: positive("scale")?, ..Default::default() };
    if let Some(r) = positive("relative_scale")? {
        o.relative_scale = r;
    }
    if let Some(n) = index(p, "max_count")? {
        if n == 0 {
            return Err(CommandError::params("max_count must be at least 1"));
        }
        o.max_count = n;
    }
    if let Some(m) = p.get("mode") {
        o.shape =
            m.as_str().and_then(GlyphShape::parse).ok_or_else(|| CommandError::params("mode must be arrow or cone"))?;
    }
    Ok(o)
}

fn summarize(m: &MeshData) -> Value {
    let b = m.bounds();
    json!({
        "name": m.name,
        "vertices": m.positions.len(),
        "triangles": m.triangle_count(),
        "line_segments": m.lines.len() / 2,
        "arrays": m.scalars.iter().map(|a| a.name.clone()).collect::<Vec<_>>(),
        "bounds": if b.is_empty() { Value::Null } else { json!({"min": b.min, "max": b.max}) },
    })
}

#[cfg(test)]
mod tests {
    use crate::tests::session;
    use igv_scene::{MeshData, ScalarArray, ScalarLocation, VolumeMesh};
    use serde_json::json;

    fn cube() -> VolumeMesh {
        let mut v = VolumeMesh { name: "cube".into(), ..Default::default() };
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..2 {
                    v.positions.push([i as f32, j as f32, k as f32]);
                }
            }
        }
        // VTK hexahedron order
        v.add_cell(12, &[0, 1, 3, 2, 4, 5, 7, 6]).unwrap();
        v.scalars.push(ScalarArray {
            name: "p".into(),
            location: ScalarLocation::Point,
            components: 1,
            values: v.positions.iter().map(|p| p[0]).collect(),
            units: Some("Pa".into()),
        });
        v
    }

    fn area(m: &MeshData) -> f64 {
        m.indices
            .chunks_exact(3)
            .map(|t| {
                let p = |i: u32| glam::DVec3::from(m.positions[i as usize].map(f64::from));
                0.5 * (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length()
            })
            .sum()
    }

    #[test]
    fn slice_clip_and_iso_add_meshes() {
        let mut s = session();
        s.scene.volumes.push(cube());

        let r = s.execute("iso_surface", json!({"field": "p", "value": 0.5})).unwrap();
        assert_eq!(r["added"], true);
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["mesh"], 0);
        let iso = &s.scene.meshes[0];
        assert!((area(iso) - 1.0).abs() < 1e-5);
        assert!(iso.positions.iter().all(|p| (p[0] - 0.5).abs() < 1e-6));
        assert_eq!(r["instance"], 0);
        assert_eq!(s.scene.instances.len(), 1);

        let r = s.execute("slice", json!({"origin": [0.5, 0.5, 0.25], "normal": [0, 0, 1], "name": "cut"})).unwrap();
        assert_eq!(r["name"], "cut");
        assert!((area(&s.scene.meshes[r["mesh"].as_u64().unwrap() as usize]) - 1.0).abs() < 1e-5);

        // origin defaults to the centre of the volume
        let r = s.execute("slice", json!({"normal": [1, 0, 0]})).unwrap();
        let m = &s.scene.meshes[r["mesh"].as_u64().unwrap() as usize];
        assert!(m.positions.iter().all(|p| (p[0] - 0.5).abs() < 1e-6));

        let r = s.execute("clip", json!({"normal": [1, 0, 0], "keep": "negative"})).unwrap();
        let m = &s.scene.meshes[r["mesh"].as_u64().unwrap() as usize];
        assert!(m.positions.iter().all(|p| p[0] <= 0.5 + 1e-6));
        assert!((area(m) - 4.0).abs() < 1e-4);
        assert!(m.scalars.iter().any(|a| a.name == "p" && a.units.as_deref() == Some("Pa")));
        assert_eq!(s.scene.stats()["volumes"], 1);
        // the commands are recorded for replay
        let h = s.execute("history", json!({})).unwrap();
        assert_eq!(h["commands"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn surface_meshes_without_volumes() {
        let mut s = session();
        s.scene.add_mesh(
            MeshData {
                name: "tri".into(),
                positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                indices: vec![0, 1, 2],
                ..Default::default()
            },
            None,
        );
        let r = s.execute("slice", json!({"normal": [1, 0, 0], "origin": [1, 0, 0]})).unwrap();
        assert_eq!(r["triangles"], 0);
        assert_eq!(r["line_segments"], 1);
        let r = s.execute("clip", json!({"mesh": 0, "normal": [1, 0, 0], "origin": [1, 0, 0]})).unwrap();
        assert_eq!(r["triangles"], 1);
        assert!(s.scene.meshes[2].positions.iter().all(|p| p[0] >= 1.0 - 1e-6));
    }

    #[test]
    fn errors_and_empty_results_are_structured() {
        let mut s = session();
        assert_eq!(s.execute("slice", json!({"normal": [1, 0, 0]})).unwrap_err().code, "not_found");
        s.scene.volumes.push(cube());
        let code = |s: &mut crate::Session, name: &str, p: serde_json::Value| s.execute(name, p).unwrap_err().code;
        assert_eq!(code(&mut s, "slice", json!({})), "invalid_params");
        assert_eq!(code(&mut s, "slice", json!({"normal": [0, 0, 0]})), "invalid_params");
        assert_eq!(code(&mut s, "slice", json!({"normal": [1, 0, 0], "volume": 3})), "not_found");
        assert_eq!(code(&mut s, "slice", json!({"normal": [1, 0, 0], "volume": 0, "mesh": 0})), "invalid_params");
        assert_eq!(code(&mut s, "clip", json!({"normal": [1, 0, 0], "keep": "up"})), "invalid_params");
        assert_eq!(code(&mut s, "iso_surface", json!({"field": "nope", "value": 1})), "invalid_params");
        assert_eq!(code(&mut s, "iso_surface", json!({"field": "p"})), "invalid_params");
        // misses are reported and add nothing
        let r = s.execute("iso_surface", json!({"field": "p", "value": 9})).unwrap();
        assert_eq!(r["empty"], true);
        let r = s.execute("slice", json!({"origin": [9, 0, 0], "normal": [1, 0, 0]})).unwrap();
        assert_eq!(r["added"], false);
        assert!(s.scene.meshes.is_empty());
    }

    #[test]
    fn glyphs_command() {
        let mut s = session();
        assert_eq!(s.execute("glyphs", json!({"field": "U"})).unwrap_err().code, "not_found");
        let mut v = cube();
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: v.positions.iter().flat_map(|p| [p[0] + 1.0, 0.0, 0.0]).collect(),
            units: None,
        });
        s.scene.volumes.push(v);
        let r = s.execute("glyphs", json!({"field": "U", "max_count": 3, "name": "g"})).unwrap();
        assert_eq!(r["added"], true);
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["name"], "g");
        assert_eq!(r["vertices"], 3 * igv_scene::GlyphShape::Arrow.vertex_count());
        assert!(r["arrays"].as_array().unwrap().iter().any(|a| a == "U magnitude"));
        assert_eq!(s.scene.meshes.len(), 1);
        assert_eq!(s.scene.instances.len(), 1);
        let r = s.execute("glyphs", json!({"field": "U", "mode": "cone", "scale": 0.1})).unwrap();
        assert_eq!(r["vertices"], 8 * igv_scene::GlyphShape::Cone.vertex_count());

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("glyphs", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "nope"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p"})), "invalid_params"); // one component
        assert_eq!(code(&mut s, json!({"field": "U", "max_count": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "scale": -1})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "mode": "torus"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "volume": 4})), "not_found");
        assert_eq!(code(&mut s, json!({"normals": true, "volume": 0})), "invalid_params");

        // an all-zero field gives an empty result that adds nothing
        let n = s.scene.meshes.len();
        s.scene.volumes[0].scalars[1].values.fill(0.0);
        let r = s.execute("glyphs", json!({"field": "U"})).unwrap();
        assert_eq!(r["empty"], true);
        assert_eq!(s.scene.meshes.len(), n);
    }

    #[test]
    fn normal_glyphs_use_the_mesh_normals() {
        let mut s = session();
        s.scene.add_mesh(
            MeshData {
                name: "tri".into(),
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                indices: vec![0, 1, 2],
                ..Default::default()
            },
            None,
        );
        let r = s.execute("glyphs", json!({"normals": true, "relative_scale": 2.0})).unwrap();
        assert_eq!(r["source"], "mesh 0");
        assert_eq!(r["vertices"], 3 * igv_scene::GlyphShape::Arrow.vertex_count());
        assert_eq!(s.scene.meshes[1].name, "tri normals");
    }
}
