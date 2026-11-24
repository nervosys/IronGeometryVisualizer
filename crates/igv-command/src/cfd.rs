//! CFD post-processing commands: `slice`, `clip`, `iso_surface`, `contour`, `glyphs`, `streamlines`, `probe` and `line_plot`.
//!
//! Each runs a pure CPU pass from `igv_scene::volume` over a volume (or, for `slice` and `clip`, a surface mesh) and
//! adds the result to the scene as a new mesh, so colouring, export and the agent tools apply to it unchanged.
//! Planes are in the source's own coordinates (instance transforms are not applied).

use crate::{CommandError, CommandSpec, Session, num, obj, str_param, vec3_param};
use igv_scene::{GlyphOptions, GlyphShape, Levels, MeshData, Plane, Seeds, StreamDirection, StreamOptions};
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
            name: "contour",
            summary: "Several contour levels of a point field in one mesh, added to the scene. Of a volume: iso-surfaces (triangles). Of a surface mesh: iso-lines (line segments). The vertices carry a 'level' array (the level they lie on) next to the interpolated point fields, so the mesh can be coloured by level. Give values (explicit levels) or count (that many levels evenly spaced strictly inside the field's range, the ends excluded: count 3 over 0..1 gives 0.25, 0.5, 0.75). Vector fields are contoured by magnitude. Levels that hit nothing add nothing but are listed in levels. For one level of a volume, iso_surface does the same.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"type": "integer", "minimum": 0, "description": "Index into the scene's meshes (iso-lines) instead of a volume."},
                    "field": {"type": "string", "description": "Name of a point array."},
                    "values": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 1000, "description": "Explicit levels. Give this or count."},
                    "count": {"type": "integer", "minimum": 1, "maximum": 1000, "description": "Number of evenly spaced levels inside the field's range. Give this or values."},
                    "name": {"type": "string"},
                }),
                &["field"],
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
        CommandSpec {
            name: "streamlines",
            summary: "Integrate streamlines of a 3-component point vector field of a volume (RK4, a step of a quarter of the local cell size) from seeds and add them as one mesh of line segments, or of tubes with tubes: radius. Each vertex carries every point array interpolated, '<field> magnitude', 'integration time' (negative on the backward part, 0 at the seed) and 'streamline' (the curve number), so it can be coloured. A curve ends where it leaves the volume, at near-zero speed, or at max_length / max_steps. Seeds: {type: points, points}, {type: line, a, b, count}, {type: disc, center, normal, radius, count}, {type: rect, center, u, v, nu, nv} (u and v are the full edge vectors) or {type: inlet, max_count} (centroids of boundary faces where the field points inward: a stand-in for an inlet patch, it does not know the patches). Seeds outside the volume are skipped and counted. Curves do not follow walls (todo).",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "default": 0},
                    "field": {"type": "string", "description": "Name of a 3-component point array."},
                    "seeds": {"type": "object", "description": "type is points, line, disc, rect or inlet; the other keys depend on it (see the summary).", "properties": {
                        "type": {"type": "string", "enum": ["points", "line", "disc", "rect", "inlet"]},
                        "points": {"type": "array", "items": vec3.clone()},
                        "a": vec3.clone(), "b": vec3.clone(),
                        "count": {"type": "integer", "minimum": 1},
                        "center": vec3.clone(), "normal": vec3.clone(),
                        "radius": {"type": "number", "minimum": 0},
                        "u": vec3.clone(), "v": vec3.clone(),
                        "nu": {"type": "integer", "minimum": 1}, "nv": {"type": "integer", "minimum": 1},
                        "max_count": {"type": "integer", "minimum": 1, "default": 100},
                    }, "required": ["type"]},
                    "direction": {"type": "string", "enum": ["forward", "backward", "both"], "default": "forward"},
                    "step_fraction": {"type": "number", "exclusiveMinimum": 0, "default": 0.25, "description": "Step length as a fraction of the local tetrahedron size."},
                    "max_length": {"type": "number", "exclusiveMinimum": 0, "description": "Arc length cap per direction. Default: 10 times the bounds diagonal."},
                    "max_steps": {"type": "integer", "minimum": 1, "default": 10000, "description": "Step cap per direction."},
                    "min_speed": {"type": "number", "minimum": 0, "description": "Stop below this speed. Default: 1e-6 of the largest field magnitude."},
                    "tubes": {"type": "number", "exclusiveMinimum": 0, "description": "Tube radius, in source units. Without it the result is line segments."},
                    "tube_sides": {"type": "integer", "minimum": 3, "default": 8},
                    "name": {"type": "string"},
                }),
                &["field", "seeds"],
            ),
        },
        CommandSpec {
            name: "probe",
            summary: "Value of every field at a point. In a volume: the containing tetrahedron, point arrays interpolated barycentrically (found: false when the point is outside every cell). In a surface mesh: the closest point on the surface, interpolated on its triangle, with the distance to it. Returns data and adds nothing to the scene. method says which was used.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"type": "integer", "minimum": 0, "description": "Index into the scene's meshes instead of a volume."},
                    "point": vec3.clone(),
                }),
                &["point"],
            ),
        },
        CommandSpec {
            name: "line_plot",
            summary: "Sample one field at evenly spaced points from a to b (both included) and return [{t, x, y, z, value, inside}]. Points outside a volume have inside: false and value null; vector fields are plotted by magnitude. For a mesh, a point counts as inside when the closest surface point is within max_distance. Returns data and adds nothing to the scene.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"type": "integer", "minimum": 0, "description": "Index into the scene's meshes instead of a volume."},
                    "a": vec3.clone(),
                    "b": vec3.clone(),
                    "samples": {"type": "integer", "minimum": 2, "maximum": 100000, "default": 50},
                    "field": {"type": "string", "description": "Name of an array."},
                    "max_distance": {"type": "number", "minimum": 0, "description": "Meshes only: how far from the surface still counts as inside. Default: 0.1% of the mesh bounds diagonal."},
                }),
                &["a", "b", "field"],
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
        match name {
            "probe" => return self.probe_command(p),
            "line_plot" => return self.line_plot_command(p),
            "streamlines" => return self.streamlines_command(p),
            "contour" => return self.contour_command(p),
            _ => {}
        }
        let (mesh, from) = if name == "glyphs" {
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
        Ok(self.add_result(mesh, from, p))
    }

    /// Name the result, add it to the scene and describe it. An empty result is reported and adds nothing.
    fn add_result(&mut self, mut mesh: MeshData, from: String, p: &Value) -> Value {
        if let Some(n) = p.get("name").and_then(Value::as_str) {
            mesh.name = n.to_string();
        }
        if mesh.indices.is_empty() && mesh.lines.is_empty() {
            return json!({"added": false, "empty": true, "source": from, "message": "the result has no geometry"});
        }
        let mut out = summarize(&mesh);
        let instance = self.scene.add_mesh(mesh, None);
        out["added"] = json!(true);
        out["source"] = json!(from);
        out["instance"] = json!(instance);
        out["mesh"] = json!(self.scene.meshes.len() - 1);
        out
    }
}


fn point_param(p: &Value, k: &str) -> Result<[f64; 3], CommandError> {
    vec3_param(p, k)?.ok_or_else(|| CommandError::params(format!("{k} is required: [x, y, z]")))
}

fn field_json(f: &igv_scene::FieldValue) -> Value {
    let mut v = json!({
        "name": f.name,
        "location": f.location,
        "components": f.components,
        "units": f.units,
        "values": f.values,
    });
    if f.components > 1 {
        v["magnitude"] = json!(f.scalar());
    }
    v
}

impl Session {
    fn source_label(src: &Source) -> String {
        match src {
            Source::Volume(i) => format!("volume {i}"),
            Source::Mesh(i) => format!("mesh {i}"),
        }
    }

    fn probe_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let point = point_param(p, "point")?;
        let src = self.cfd_source(p)?;
        let from = Self::source_label(&src);
        let (method, probe) = match src {
            Source::Volume(i) => (igv_scene::ProbeMethod::TetContainment, igv_scene::probe_volume(&self.scene.volumes[i], point)),
            Source::Mesh(i) => (igv_scene::ProbeMethod::ClosestTriangle, igv_scene::probe_mesh(&self.scene.meshes[i], point)),
        };
        let Some(probe) = probe else {
            let why = match method {
                igv_scene::ProbeMethod::TetContainment => "the point is outside every cell of the volume",
                igv_scene::ProbeMethod::ClosestTriangle => "the mesh has no triangles",
            };
            return Ok(json!({"found": false, "inside": false, "source": from, "point": point, "method": method.name(), "fields": [], "message": why}));
        };
        Ok(json!({
            "found": true,
            "inside": method == igv_scene::ProbeMethod::TetContainment,
            "source": from,
            "point": point,
            "method": probe.method.name(),
            "position": probe.position,
            "distance": probe.distance,
            "fields": probe.fields.iter().map(field_json).collect::<Vec<_>>(),
        }))
    }

    fn line_plot_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let a = point_param(p, "a")?;
        let b = point_param(p, "b")?;
        let field = str_param(p, "field")?;
        let samples = index(p, "samples")?.unwrap_or(50);
        if !(2..=100_000).contains(&samples) {
            return Err(CommandError::params("samples must be between 2 and 100000"));
        }
        let src = self.cfd_source(p)?;
        let from = Self::source_label(&src);
        let (method, result) = match src {
            Source::Volume(i) => (
                igv_scene::ProbeMethod::TetContainment,
                igv_scene::line_plot_volume(&self.scene.volumes[i], a, b, samples, field),
            ),
            Source::Mesh(i) => {
                let mesh = &self.scene.meshes[i];
                let max_distance = match p.get("max_distance") {
                    None => 1e-3 * mesh.bounds().diagonal(),
                    Some(v) => v
                        .as_f64()
                        .filter(|x| x.is_finite() && *x >= 0.0)
                        .ok_or_else(|| CommandError::params("max_distance must be a non-negative number"))?,
                };
                (igv_scene::ProbeMethod::ClosestTriangle, igv_scene::line_plot_mesh(mesh, a, b, samples, field, max_distance))
            }
        };
        let plot = result.map_err(|e| CommandError::new("invalid_params", e))?;
        let inside = plot.iter().filter(|s| s.inside).count();
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in plot.iter().filter_map(|s| s.value).filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Ok(json!({
            "source": from,
            "field": field,
            "method": method.name(),
            "samples": plot
                .iter()
                .map(|s| json!({"t": s.t, "x": s.point[0], "y": s.point[1], "z": s.point[2], "value": s.value, "inside": s.inside}))
                .collect::<Vec<_>>(),
            "count": plot.len(),
            "inside_count": inside,
            "range": if lo <= hi { json!([lo, hi]) } else { Value::Null },
        }))
    }
}

impl Session {
    fn streamlines_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let i = index(p, "volume")?.unwrap_or(0);
        let from = format!("volume {i}");
        let field = str_param(p, "field")?;
        let seeds = seeds_param(p)?;
        let o = stream_options(p)?;
        let vol = self.scene.volumes.get(i).ok_or_else(|| {
            CommandError::new("not_found", format!("no volume {i} (the scene has {} volumes)", self.scene.volumes.len()))
        })?;
        let r = igv_scene::streamlines(vol, field, &seeds, &o).map_err(|e| CommandError::new("invalid_params", e))?;
        let mut stops = serde_json::Map::new();
        for why in r.lines.iter().flat_map(|l| [l.forward, l.backward]).flatten() {
            let n = stops.entry(why.name()).or_insert(json!(0));
            *n = json!(n.as_u64().unwrap_or(0) + 1);
        }
        let mut out = self.add_result(r.mesh, from, p);
        out["seeds"] = json!(r.seeds);
        out["seeds_outside"] = json!(r.seeds_outside);
        out["curves"] = json!(r.lines.len());
        out["total_length"] = json!(r.lines.iter().map(|l| l.length).sum::<f64>());
        out["stops"] = Value::Object(stops);
        Ok(out)
    }
}

impl Session {
    fn contour_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let field = str_param(p, "field")?;
        let levels = match (p.get("values"), p.get("count")) {
            (Some(_), Some(_)) => return Err(CommandError::params("give values or count, not both")),
            (None, None) => return Err(CommandError::params("give values (explicit levels) or count (evenly spaced levels)")),
            (Some(v), None) => {
                let a = v.as_array().ok_or_else(|| CommandError::params("values must be an array of numbers"))?;
                let a: Option<Vec<f64>> = a.iter().map(|x| x.as_f64().filter(|f| f.is_finite())).collect();
                Levels::Values(a.ok_or_else(|| CommandError::params("values must be finite numbers"))?)
            }
            (None, Some(_)) => Levels::Count(index(p, "count")?.unwrap_or(0)),
        };
        let src = self.cfd_source(p)?;
        let from = Self::source_label(&src);
        let r = match src {
            Source::Volume(i) => igv_scene::contours(&self.scene.volumes[i], field, &levels),
            Source::Mesh(i) => igv_scene::contour_lines(&self.scene.meshes[i], field, &levels),
        }
        .map_err(|e| CommandError::new("invalid_params", e))?;
        let mut out = self.add_result(r.mesh, from, p);
        out["levels"] = json!(r.levels);
        Ok(out)
    }
}

fn seeds_param(p: &Value) -> Result<Seeds, CommandError> {
    let s = p
        .get("seeds")
        .filter(|s| s.is_object())
        .ok_or_else(|| CommandError::params("seeds is required: {type: points|line|disc|rect|inlet, ...}"))?;
    let kind = str_param(s, "type")?;
    let count = |k: &str, default: Option<usize>| -> Result<usize, CommandError> {
        match (index(s, k)?, default) {
            (Some(n), _) if n >= 1 => Ok(n),
            (Some(_), _) => Err(CommandError::params(format!("seeds.{k} must be at least 1"))),
            (None, Some(d)) => Ok(d),
            (None, None) => Err(CommandError::params(format!("seeds.{k} is required for {kind} seeds"))),
        }
    };
    match kind {
        "points" => {
            let a = s
                .get("points")
                .and_then(Value::as_array)
                .ok_or_else(|| CommandError::params("seeds.points is required: [[x, y, z], ...]"))?;
            let mut pts = Vec::with_capacity(a.len());
            for (k, v) in a.iter().enumerate() {
                let one = json!({ "p": v });
                pts.push(
                    point_param(&one, "p")
                        .map_err(|_| CommandError::params(format!("seeds.points[{k}] must be [x, y, z]")))?,
                );
            }
            Ok(Seeds::Points(pts))
        }
        "line" => Ok(Seeds::Line { a: point_param(s, "a")?, b: point_param(s, "b")?, count: count("count", None)? }),
        "disc" => {
            let radius = s
                .get("radius")
                .and_then(Value::as_f64)
                .filter(|r| r.is_finite() && *r >= 0.0)
                .ok_or_else(|| CommandError::params("seeds.radius is required and must be non-negative"))?;
            Ok(Seeds::Disc {
                center: point_param(s, "center")?,
                normal: point_param(s, "normal")?,
                radius,
                count: count("count", None)?,
            })
        }
        "rect" => Ok(Seeds::Rect {
            center: point_param(s, "center")?,
            u: point_param(s, "u")?,
            v: point_param(s, "v")?,
            nu: count("nu", None)?,
            nv: count("nv", None)?,
        }),
        "inlet" => Ok(Seeds::Inlet { max_count: count("max_count", Some(100))? }),
        other => Err(CommandError::params(format!("seeds.type must be points, line, disc, rect or inlet, not '{other}'"))),
    }
}

fn stream_options(p: &Value) -> Result<StreamOptions, CommandError> {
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
    let mut o = StreamOptions::default();
    if let Some(d) = p.get("direction") {
        o.direction = d
            .as_str()
            .and_then(StreamDirection::parse)
            .ok_or_else(|| CommandError::params("direction must be forward, backward or both"))?;
    }
    if let Some(f) = positive("step_fraction")? {
        o.step_fraction = f;
    }
    o.max_length = positive("max_length")?;
    if let Some(n) = index(p, "max_steps")? {
        if n == 0 {
            return Err(CommandError::params("max_steps must be at least 1"));
        }
        o.max_steps = n;
    }
    if let Some(v) = p.get("min_speed") {
        o.min_speed = Some(
            v.as_f64()
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| CommandError::params("min_speed must be a non-negative number"))?,
        );
    }
    o.tube_radius = positive("tubes")?;
    if let Some(n) = index(p, "tube_sides")? {
        if n < 3 {
            return Err(CommandError::params("tube_sides must be at least 3"));
        }
        o.tube_sides = n;
    }
    Ok(o)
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

    fn linear_cube() -> VolumeMesh {
        let mut v = cube();
        v.scalars[0].values = v.positions.iter().map(|p| p[0] + 2.0 * p[1] + 3.0 * p[2]).collect();
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: v.positions.iter().flat_map(|p| [p[0], 0.0, 0.0]).collect(),
            units: None,
        });
        v
    }

    #[test]
    fn probe_command_on_a_volume() {
        let mut s = session();
        s.scene.volumes.push(linear_cube());
        let r = s.execute("probe", json!({"point": [0.1, 0.2, 0.3]})).unwrap();
        assert_eq!(r["found"], true);
        assert_eq!(r["inside"], true);
        assert_eq!(r["method"], "tet_containment");
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["distance"], 0.0);
        let f = |name: &str| r["fields"].as_array().unwrap().iter().find(|f| f["name"] == name).unwrap().clone();
        assert!((f("p")["values"][0].as_f64().unwrap() - 1.4).abs() < 1e-5);
        assert_eq!(f("p")["units"], "Pa");
        assert_eq!(f("p")["location"], "point");
        assert!((f("U")["magnitude"].as_f64().unwrap() - 0.1).abs() < 1e-6);
        // outside: reported, not an error
        let r = s.execute("probe", json!({"point": [5, 5, 5]})).unwrap();
        assert_eq!(r["found"], false);
        assert_eq!(r["fields"].as_array().unwrap().len(), 0);
        // nothing was added
        assert!(s.scene.meshes.is_empty() && s.scene.instances.is_empty());
        assert_eq!(s.execute("history", json!({})).unwrap()["commands"].as_array().unwrap().len(), 0, "read-only commands are not replayed");
    }

    #[test]
    fn probe_command_on_a_surface() {
        let mut s = session();
        s.scene.add_mesh(
            MeshData {
                name: "tri".into(),
                positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                indices: vec![0, 1, 2],
                scalars: vec![ScalarArray {
                    name: "f".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![0.0, 2.0, 4.0],
                    units: None,
                }],
                ..Default::default()
            },
            None,
        );
        let r = s.execute("probe", json!({"point": [0.5, 0.25, 3.0]})).unwrap();
        assert_eq!(r["method"], "closest_triangle");
        assert_eq!(r["source"], "mesh 0");
        assert_eq!(r["inside"], false);
        assert!((r["distance"].as_f64().unwrap() - 3.0).abs() < 1e-9);
        assert!((r["fields"][0]["values"][0].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(r["position"], json!([0.5, 0.25, 0.0]));
        assert_eq!(s.scene.meshes.len(), 1);
    }

    #[test]
    fn line_plot_command() {
        let mut s = session();
        s.scene.volumes.push(linear_cube());
        let r = s.execute("line_plot", json!({"a": [0, 0, 0], "b": [2, 0, 0], "samples": 5, "field": "p"})).unwrap();
        assert_eq!(r["count"], 5);
        assert_eq!(r["inside_count"], 3);
        let pts = r["samples"].as_array().unwrap();
        assert_eq!(pts[2]["x"], 1.0);
        assert!((pts[2]["value"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(pts[3]["inside"], false);
        assert!(pts[3]["value"].is_null() && pts[4]["value"].is_null());
        assert_eq!(r["range"], json!([0.0, 1.0]));
        // along a diagonal the values are linear in t
        let r = s.execute("line_plot", json!({"a": [0.1, 0.1, 0.1], "b": [0.9, 0.9, 0.9], "field": "p"})).unwrap();
        assert_eq!(r["count"], 50);
        let v: Vec<f64> = r["samples"].as_array().unwrap().iter().map(|x| x["value"].as_f64().unwrap()).collect();
        let step = v[1] - v[0];
        assert!(v.windows(2).all(|w| (w[1] - w[0] - step).abs() < 1e-4));
        assert!(s.scene.meshes.is_empty());

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("line_plot", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({"a": [0, 0, 0], "b": [1, 0, 0]})), "invalid_params");
        assert_eq!(code(&mut s, json!({"a": [0, 0, 0], "b": [1, 0, 0], "field": "nope"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"a": [0, 0, 0], "b": [1, 0, 0], "field": "p", "samples": 1})), "invalid_params");
        assert_eq!(code(&mut s, json!({"a": [0, 0, 0], "field": "p"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"a": [0, 0, 0], "b": [1, 0, 0], "field": "p", "volume": 2})), "not_found");
        assert_eq!(s.execute("probe", json!({})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("probe", json!({"point": [0, 0, 0], "mesh": 0})).unwrap_err().code, "not_found");
    }

    fn flow_cube() -> VolumeMesh {
        let mut v = cube();
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: v.positions.iter().flat_map(|_| [2.0, 0.0, 0.0]).collect(),
            units: Some("m/s".into()),
        });
        v
    }

    #[test]
    fn streamlines_command() {
        let mut s = session();
        let p = json!({"field": "U", "seeds": {"type": "points", "points": [[0.1, 0.5, 0.5]]}});
        assert_eq!(s.execute("streamlines", p.clone()).unwrap_err().code, "not_found");
        s.scene.volumes.push(flow_cube());

        let r = s.execute("streamlines", json!({"field": "U", "name": "sl", "seeds": {"type": "line", "a": [0.1, 0.2, 0.5], "b": [0.1, 0.8, 0.5], "count": 3}})).unwrap();
        assert_eq!(r["added"], true);
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["name"], "sl");
        assert_eq!((r["seeds"].clone(), r["seeds_outside"].clone(), r["curves"].clone()), (json!(3), json!(0), json!(3)));
        assert_eq!(r["stops"], json!({"left_volume": 3}));
        assert!((r["total_length"].as_f64().unwrap() - 2.7).abs() < 0.01);
        assert_eq!(r["triangles"], 0);
        assert!(r["line_segments"].as_u64().unwrap() >= 3);
        let arrays = r["arrays"].as_array().unwrap();
        for n in ["U", "U magnitude", "integration time", "streamline"] {
            assert!(arrays.iter().any(|a| a == n), "{n}");
        }
        assert_eq!(s.scene.meshes.len(), 1);
        assert_eq!(s.scene.instances.len(), 1);

        // both directions, tubes, and the other seed types
        let r = s.execute("streamlines", json!({"field": "U", "direction": "both", "tubes": 0.02, "tube_sides": 5, "seeds": {"type": "disc", "center": [0.5, 0.5, 0.5], "normal": [1, 0, 0], "radius": 0.2, "count": 4}})).unwrap();
        assert_eq!(r["curves"], 4);
        assert_eq!(r["line_segments"], 0);
        assert!(r["triangles"].as_u64().unwrap() > 0);
        let r = s.execute("streamlines", json!({"field": "U", "seeds": {"type": "rect", "center": [0.5, 0.5, 0.5], "u": [0, 0.5, 0], "v": [0, 0, 0.5], "nu": 2, "nv": 2}})).unwrap();
        assert_eq!(r["curves"], 4);
        let r = s.execute("streamlines", json!({"field": "U", "seeds": {"type": "inlet"}, "max_length": 0.2})).unwrap();
        assert!(r["curves"].as_u64().unwrap() > 0);
        assert_eq!(r["stops"], json!({"max_length": r["curves"].clone()}));

        // seeds outside the volume are counted; with none inside the result is empty and nothing is added
        let n = s.scene.meshes.len();
        let r = s.execute("streamlines", json!({"field": "U", "seeds": {"type": "points", "points": [[5, 5, 5]]}})).unwrap();
        assert_eq!((r["added"].clone(), r["empty"].clone(), r["seeds_outside"].clone()), (json!(false), json!(true), json!(1)));
        assert_eq!(s.scene.meshes.len(), n);

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("streamlines", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({"field": "U"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"seeds": {"type": "inlet"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "nope", "seeds": {"type": "inlet"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "seeds": {"type": "inlet"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "spiral"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "line", "a": [0, 0, 0]}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "points", "points": [[1, 2]]}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "direction": "up"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "max_steps": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "tubes": -1})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "tubes": 1, "tube_sides": 2})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "volume": 4})), "not_found");

        // recorded for replay: the history rebuilds the same meshes in a fresh session
        let h = s.execute("history", json!({})).unwrap();
        let mut s2 = session();
        s2.scene.volumes.push(flow_cube());
        s2.execute("replay", h.clone()).unwrap();
        assert_eq!(s2.scene.meshes.len(), s.scene.meshes.len());
        assert_eq!(s2.scene.meshes[0].positions, s.scene.meshes[0].positions);
        assert!(h["commands"].as_array().unwrap().iter().all(|c| c["name"] == "streamlines"));
    }

    #[test]
    fn contour_command() {
        let mut s = session();
        assert_eq!(s.execute("contour", json!({"field": "p", "count": 3})).unwrap_err().code, "not_found");
        s.scene.volumes.push(cube());

        let r = s.execute("contour", json!({"field": "p", "count": 3, "name": "levels"})).unwrap();
        assert_eq!(r["added"], true);
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["name"], "levels");
        assert_eq!(r["levels"], json!([0.25, 0.5, 0.75]));
        let m = &s.scene.meshes[r["mesh"].as_u64().unwrap() as usize];
        assert!((area(m) - 3.0).abs() < 1e-5);
        let level = m.scalars.iter().find(|a| a.name == "level").unwrap();
        assert_eq!(level.units.as_deref(), Some("Pa"));
        assert!(level.values.iter().zip(&m.positions).all(|(l, p)| (l - p[0]).abs() < 1e-6));
        assert!(r["arrays"].as_array().unwrap().iter().any(|a| a == "level"));

        // explicit values; a miss is listed but adds nothing
        let r = s.execute("contour", json!({"field": "p", "values": [0.5, 7.0]})).unwrap();
        assert_eq!(r["levels"], json!([0.5, 7.0]));
        assert!((area(&s.scene.meshes[r["mesh"].as_u64().unwrap() as usize]) - 1.0).abs() < 1e-5);
        let n = s.scene.meshes.len();
        let r = s.execute("contour", json!({"field": "p", "values": [7.0]})).unwrap();
        assert_eq!((r["added"].clone(), r["empty"].clone()), (json!(false), json!(true)));
        assert_eq!(r["levels"], json!([7.0]));
        assert_eq!(s.scene.meshes.len(), n);

        // a surface mesh gives iso-lines
        s.scene.add_mesh(
            MeshData {
                name: "tri".into(),
                positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                indices: vec![0, 1, 2],
                scalars: vec![ScalarArray {
                    name: "f".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![0.0, 4.0, 8.0],
                    units: None,
                }],
                ..Default::default()
            },
            None,
        );
        let tri = s.scene.meshes.len() - 1;
        let r = s.execute("contour", json!({"mesh": tri, "field": "f", "count": 3})).unwrap();
        assert_eq!(r["source"], format!("mesh {tri}"));
        assert_eq!(r["triangles"], 0);
        assert_eq!(r["line_segments"], 3);
        assert_eq!(r["levels"], json!([2.0, 4.0, 6.0]));

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("contour", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({"count": 3})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "count": 3, "values": [0.5]})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "count": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "count": 2.5})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "values": []})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "values": [0.5, "x"]})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "values": 0.5})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "nope", "count": 2})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "count": 2, "volume": 3})), "not_found");
        assert_eq!(code(&mut s, json!({"field": "p", "count": 2, "mesh": 99})), "not_found");
        assert_eq!(code(&mut s, json!({"field": "p", "count": 2, "volume": 0, "mesh": 0})), "invalid_params");

        // the four successful calls are recorded for replay, the failures are not
        let h = s.execute("history", json!({})).unwrap();
        let names: Vec<_> = h["commands"].as_array().unwrap().iter().map(|c| c["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["contour"; 4]);
        let mut s2 = session();
        s2.scene.volumes.push(cube());
        s2.execute("replay", json!({"commands": h["commands"].as_array().unwrap()[..3]})).unwrap();
        assert_eq!(s2.scene.meshes.len(), 2);
    }
}
