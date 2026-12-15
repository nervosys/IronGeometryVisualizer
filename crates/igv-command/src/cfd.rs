//! CFD post-processing commands: `slice`, `clip`, `iso_surface`, `contour`, `glyphs`, `streamlines`, `field_lines`,
//! `pathlines`, `lic` (line integral convolution on a planar mesh), `probe`, `line_plot`, `boundary_plot`,
//! `calculate` (field calculator, adds an array) and `report` (per-patch statistics, data only).
//!
//! Each runs a pure CPU pass from `igv_scene` over a volume (or a surface mesh, given by index or name) and adds the
//! result to the scene as a new mesh, so colouring, export and the agent tools apply to it unchanged. `lic` also adds
//! the texture and material of its mesh.
//! Planes are in the source's own coordinates (instance transforms are not applied).

use crate::{CommandError, CommandSpec, Session, num, obj, str_param, vec3_param};
use igv_scene::{
    GlyphOptions, GlyphSample, GlyphShape, Levels, MeshData, Plane, Seeds, StopReason, StreamDirection, StreamOptions,
};
use serde_json::{Value, json};

/// The JSON Schema of the `seeds` parameter of `streamlines`, `field_lines` and `pathlines`.
pub(crate) fn seeds_schema(vec3: &Value) -> Value {
    json!({"type": "object", "description": "type is points, line, disc, rect, inlet, patch or magnitude; the other keys depend on it (see the streamlines summary).", "properties": {
        "type": {"type": "string", "enum": ["points", "line", "disc", "rect", "inlet", "patch", "magnitude"]},
        "points": {"type": "array", "items": vec3},
        "a": vec3, "b": vec3,
        "count": {"type": "integer", "minimum": 1},
        "center": vec3, "normal": vec3,
        "radius": {"type": "number", "minimum": 0},
        "u": vec3, "v": vec3,
        "nu": {"type": "integer", "minimum": 1}, "nv": {"type": "integer", "minimum": 1},
        "patch": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Named boundary patch mesh (name or index) for patch/inlet seeds."},
        "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Alias for patch."},
        "max_count": {"type": "integer", "minimum": 1, "default": 100},
        "seed": {"type": "integer", "minimum": 0, "default": 0, "description": "Random seed of magnitude seeds."},
    }, "required": ["type"]})
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    let mut all = command_specs();
    for spec in all.iter_mut().filter(|s| crate::PIPELINE_COMMANDS.contains(&s.name)) {
        spec.params["properties"]["persist"] = json!({
            "type": "boolean",
            "default": true,
            "description": "Keep the command in the filter pipeline, so it runs again on every snapshot or file group loaded later (list_filters). false applies it to the current scene only.",
        });
    }
    all
}

fn command_specs() -> Vec<CommandSpec> {
    let vec3 = json!({"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3});
    // Seeds and integration options shared by streamlines and field_lines.
    let seeds = seeds_schema(&vec3);
    let trace_props = |direction: &str, extra: Value| {
        let mut props = json!({
            "volume": {"type": "integer", "minimum": 0, "default": 0},
            "seeds": seeds.clone(),
            "direction": {"type": "string", "enum": ["forward", "backward", "both"], "default": direction},
            "step_fraction": {"type": "number", "exclusiveMinimum": 0, "default": 0.25, "description": "Step length as a fraction of the local tetrahedron size."},
            "max_length": {"type": "number", "exclusiveMinimum": 0, "description": "Arc length cap per direction. Default: 10 times the bounds diagonal."},
            "max_steps": {"type": "integer", "minimum": 1, "default": 10000, "description": "Step cap per direction."},
            "min_speed": {"type": "number", "minimum": 0, "description": "Stop below this field magnitude. Default: 1e-6 of the largest field magnitude."},
            "tubes": {"type": "number", "exclusiveMinimum": 0, "description": "Tube radius, in source units. Without it the result is line segments."},
            "tube_sides": {"type": "integer", "minimum": 3, "default": 8},
            "follow_walls": {"type": "boolean", "default": false, "description": "Slide tangentially along boundary walls instead of stopping immediately on wall contact."},
            "name": {"type": "string"},
        });
        for (k, v) in extra.as_object().into_iter().flatten() {
            props[k] = v.clone();
        }
        props
    };
    let plane_source = |extra: Value| {
        let mut props = json!({
            "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
            "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index into the scene's meshes, or a mesh name (the last mesh of that name, such as a named slice), instead of a volume: a surface slice or clip."},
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
                plane_source(
                    json!({"keep": {"type": "string", "enum": ["positive", "negative"], "default": "positive"}}),
                ),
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
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index into the scene's meshes, or a mesh name (the last mesh of that name, such as a named slice), instead of a volume: iso-lines."},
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
            summary: "Add arrow glyphs for a vector array of a volume or mesh as a new mesh. Arrows sit at the points (point arrays) or cell centres (cell arrays), point along the vector and are as long as magnitude * scale; by default the longest (over every site, so subsets keep the same sizes) is 5% of the bounds diagonal. Any mesh works, including a slice: mesh takes an index or a name, e.g. {mesh: \"mid\"} after slice {name: \"mid\"}. Subsets: stride N keeps every Nth point (or cell) by index; then count draws a uniform random sample of that many sites (the same seed gives the same sample), or, without count, more than max_count arrows are subsampled at an even stride. The glyph vertices carry '<field> magnitude' and the vector, so they can be coloured. normals: true uses the mesh normals as the vector (F3D --normal-glyphs).",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index into the scene's meshes, or a mesh name (the last mesh of that name, such as a named slice), instead of a volume."},
                    "field": {"type": "string", "description": "Name of a 2- or 3-component array. Not needed with normals."},
                    "normals": {"type": "boolean", "default": false, "description": "Use the mesh vertex normals as the vector field."},
                    "scale": {"type": "number", "exclusiveMinimum": 0, "description": "Arrow length per unit of magnitude, in source units. Default: the longest arrow is 5% of the bounds diagonal."},
                    "relative_scale": {"type": "number", "exclusiveMinimum": 0, "default": 1, "description": "Multiplier on the default scale (ignored when scale is given)."},
                    "max_count": {"type": "integer", "minimum": 1, "default": 2000, "description": "Cap, kept at an even stride. Not with count."},
                    "stride": {"type": "integer", "minimum": 1, "default": 1, "description": "Keep every Nth point (or cell) of the source, by index."},
                    "count": {"type": "integer", "minimum": 1, "description": "A uniform random sample of this many sites (after stride) instead of the max_count cap."},
                    "seed": {"type": "integer", "minimum": 0, "default": 0, "description": "Random seed of the count sample."},
                    "mode": {"type": "string", "enum": ["arrow", "cone"], "default": "arrow"},
                    "name": {"type": "string"},
                }),
                &[],
            ),
        },
        CommandSpec {
            name: "streamlines",
            summary: "Integrate streamlines of a 3-component point vector field of a volume (RK4, a step of a quarter of the local cell size) from seeds and add them as one mesh of line segments, or of tubes with tubes: radius. Each vertex carries every point array interpolated, '<field> magnitude', 'integration time' (negative on the backward part, 0 at the seed), 'arc length' (signed the same way) and 'streamline' (the curve number), so it can be coloured. A curve ends where it leaves the volume, at near-zero speed, or at max_length / max_steps. With follow_walls: true, curves project onto boundary faces and slide tangentially along walls until an outlet or near-zero tangential speed. Seeds: {type: points, points}, {type: line, a, b, count}, {type: disc, center, normal, radius, count}, {type: rect, center, u, v, nu, nv} (u and v are the full edge vectors), {type: inlet, max_count, patch?} (inward boundary faces, or centroids of the named boundary patch mesh when patch is given), {type: patch, patch, max_count} (named boundary surface patch), or {type: magnitude, count, seed}. Seeds outside the volume are skipped and counted. For field lines of B or E, see field_lines.",
            params: obj(
                trace_props(
                    "forward",
                    json!({"field": {"type": "string", "description": "Name of a 3-component point array."}}),
                ),
                &["field", "seeds"],
            ),
        },
        CommandSpec {
            name: "field_lines",
            summary: "Field lines of a 3-component vector field of a volume, for example magnetic B or electric E, with the streamlines integrator (RK4 with an arc-length step), added as one mesh of line segments or tubes. A cell-data field is averaged to the points first (each source cell once) and the result says so in note. Defaults differ from streamlines: both directions, and closed-loop detection: a line that comes back within closed_tolerance of its seed after min_loop_length of arc length ends on its seed with stop reason 'closed' (the backward part is then skipped). Seeds as for streamlines; {type: magnitude, count, seed} makes line density follow field strength. Each vertex carries every point array interpolated, '<field> magnitude', 'arc length' (signed: negative on the backward part, 0 at the seed), 'integration time' and 'streamline' (the line number). stops counts the reasons the lines ended (closed, left_volume, zero_speed, max_length, max_steps).",
            params: obj(
                trace_props(
                    "both",
                    json!({
                        "field": {"type": "string", "description": "Name of a 3-component point or cell array (cell data is averaged to the points)."},
                        "closed": {"type": "boolean", "default": true, "description": "Detect closed loops."},
                        "closed_tolerance": {"type": "number", "exclusiveMinimum": 0, "description": "Distance from the seed that counts as returning, in source units. Default: half the size of the seed's cell."},
                        "min_loop_length": {"type": "number", "minimum": 0, "description": "Arc length before a return counts, in source units. Default: four times the tolerance."},
                    }),
                ),
                &["field", "seeds"],
            ),
        },
        crate::pathlines::spec(&vec3),
        CommandSpec {
            name: "lic",
            summary: "Line integral convolution (LIC) of a vector field on a planar mesh, such as a slice: white noise smeared along the streamlines of the field projected onto the plane, which shows the flow's direction everywhere as streaks. The mesh is rasterised in its plane at resolution pixels along its longer side; each pixel averages the noise along its streamline over kernel_length pixels (half each way, Hann window), so longer kernels give longer streaks. Point data is interpolated, cell data is constant per triangle; only the direction matters. The result is a copy of the mesh with plane UVs and an unlit material whose base colour texture is the grey LIC image; with scalar colouring on, the colour map is multiplied by it (modulate_scalars), so e.g. colouring by U shows speed and direction together. The source mesh's instances are hidden (hide_source) to avoid z-fighting. The same seed gives the same texture. Non-planar meshes are an error.",
            params: obj(
                json!({
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index or name (the last mesh of that name) of a planar mesh with triangles, e.g. a named slice."},
                    "field": {"type": "string", "description": "Name of a 2- or 3-component point or cell array."},
                    "resolution": {"type": "integer", "minimum": 16, "maximum": igv_scene::lic::MAX_RESOLUTION, "default": 512, "description": "Pixels along the longer side of the mesh."},
                    "kernel_length": {"type": "number", "minimum": 1, "default": 30, "description": "Convolution length along the streamline, in pixels."},
                    "seed": {"type": "integer", "minimum": 0, "default": 0, "description": "Seed of the white noise."},
                    "hide_source": {"type": "boolean", "default": true, "description": "Hide the instances of the source mesh."},
                    "name": {"type": "string"},
                }),
                &["mesh", "field"],
            ),
        },
        CommandSpec {
            name: "probe",
            summary: "Read fields at a point. A volume probe samples the containing tetrahedron. A mesh probe interpolates on the closest triangle or line segment and returns its position and distance from the query.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index into the scene's meshes, or a mesh name (the last mesh of that name, such as a named slice), instead of a volume."},
                    "point": vec3.clone(),
                }),
                &["point"],
            ),
        },
        CommandSpec {
            name: "line_plot",
            summary: "Sample a field at evenly spaced points along the straight path from a to b, including both endpoints. Volume samples must lie inside a cell. Mesh samples use the nearest triangle or line segment within max_distance. Vector fields are plotted by magnitude.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index into the scene's meshes, or a mesh name (the last mesh of that name, such as a named slice), instead of a volume."},
                    "a": vec3.clone(),
                    "b": vec3.clone(),
                    "samples": {"type": "integer", "minimum": 2, "maximum": 100000, "default": 50},
                    "field": {"type": "string", "description": "Name of an array."},
                    "max_distance": {"type": "number", "minimum": 0, "description": "Maximum distance to a triangle or line segment for a mesh sample. Defaults to 0.1% of the mesh bounds diagonal."},
                }),
                &["a", "b", "field"],
            ),
        },
        CommandSpec {
            name: "boundary_plot",
            summary: "Sample a point field at equal arc-length intervals along a connected line path. Returns the path length, closure, sample coordinates and values. Both endpoints are included. Vector fields are plotted by magnitude.",
            params: obj(
                json!({
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "default": 0, "description": "Index or name (the last mesh of that name) of the boundary or streamline mesh."},
                    "path": {"type": "integer", "minimum": 0, "default": 0, "description": "Zero-based path index. Junctions split the mesh into separate paths."},
                    "samples": {"type": "integer", "minimum": 2, "maximum": 100000, "default": 50},
                    "field": {"type": "string", "description": "Name of a point array."},
                }),
                &["field"],
            ),
        },
        CommandSpec {
            name: "calculate",
            summary: "Field calculator: evaluate an expression per point (or per cell) of a volume or mesh and add the result as a new array named result_name (a scalar, or a 3-vector when the expression is one), so it can be coloured and used by the other passes. Expressions: numbers; array names, bare (p, U) or quoted for names with spaces (\"p\", 'U magnitude'); components U.x U.y U.z or U[0]; coordinates x y z; + - * / ^ (right-associative, binds tighter than unary minus), unary minus, parentheses; functions sqrt abs min max sin cos tan exp log pow mag dot cross and vec(a, b, c); on a volume, vector calculus: grad(s) (a vector), div(v), curl(v) (vorticity), Q(v) (Q criterion, 0.5 * (|Omega|^2 - |S|^2)), lambda2(v) (middle eigenvalue of S^2 + Omega^2) and helicity(v) (v . curl v). The derivative functions take the linear gradient per tetrahedron of their argument evaluated at the points (cell arrays averaged to the points first); per cell the result is per tetrahedron, per point it is averaged once per source cell; degenerate tetrahedra are skipped (NaN where nothing is left). There is no tensor value: grad of a vector is an error (use grad(U.x) for a row). They are errors on surface meshes. Vortex cores: contour Q(U) > 0 or lambda2(U) < 0. Example: 0.5 * 1.2 * dot(U, U). Point and cell arrays cannot be mixed unless location says which: cell arrays are then averaged to the points, or point arrays to the cells. Errors give the position in the expression. A result with the same name and location replaces the old array.",
            params: obj(
                json!({
                    "volume": {"type": "integer", "minimum": 0, "description": "Index into the scene's volumes. Default: volume 0, or mesh 0 when there are no volumes."},
                    "mesh": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}], "description": "Index into the scene's meshes, or a mesh name (the last mesh of that name, such as a named slice), instead of a volume."},
                    "expression": {"type": "string"},
                    "result_name": {"type": "string", "description": "Name of the new array."},
                    "location": {"type": "string", "enum": ["point", "cell"], "description": "Where to evaluate. Default: where the arrays in the expression live (point when there are none); required to mix point and cell arrays."},
                }),
                &["expression", "result_name"],
            ),
        },
        CommandSpec {
            name: "report",
            summary: "Per-patch report: each surface mesh is a patch (igv loads each named mesh of a file separately; a name given as a string covers every mesh of that name). For each patch: area, area-weighted centroid, and for each requested field the area-weighted mean, min and max (of the magnitude for a vector), and for a 3-component field the mean vector and the flux, the integral of U.n over the patch with n the triangle normal as wound (reversed winding flips the sign). Point data is integrated exactly as linear on each triangle (mean of the vertex values times the area); cell data is constant per triangle. difference gives mean(from) - mean(to) for each field, for example the pressure drop from inlet to outlet. Returns data and adds nothing to the scene.",
            params: obj(
                json!({
                    "meshes": {"type": "array", "items": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}]}, "description": "Patches: mesh indices or mesh names. Default: every mesh with triangles."},
                    "fields": {"type": "array", "items": {"type": "string"}, "description": "Names of point or cell arrays (scalars or 3-vectors) to report."},
                    "difference": {"type": "object", "properties": {"from": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}]}, "to": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "string"}]}}, "required": ["from", "to"], "description": "Two patches (index or name); needs fields."},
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

pub(crate) fn index(p: &Value, k: &str) -> Result<Option<usize>, CommandError> {
    match p.get(k) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|i| Some(i as usize))
            .ok_or_else(|| CommandError::params(format!("{k} must be a non-negative integer"))),
    }
}

impl Session {
    /// The `mesh` param: an index, or a mesh name (the last mesh of that name, so a re-run filter's newest result).
    pub(crate) fn mesh_param(&self, p: &Value) -> Result<Option<usize>, CommandError> {
        match p.get("mesh") {
            Some(Value::String(name)) => {
                self.scene.meshes.iter().rposition(|m| m.name == *name).map(Some).ok_or_else(|| {
                    let names: Vec<&str> = self.scene.meshes.iter().map(|m| m.name.as_str()).collect();
                    CommandError::new("not_found", format!("no mesh named '{name}' (meshes: {})", names.join(", ")))
                })
            }
            _ => index(p, "mesh"),
        }
    }

    fn cfd_source(&self, p: &Value) -> Result<Source, CommandError> {
        match (index(p, "volume")?, self.mesh_param(p)?) {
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
            "boundary_plot" => return self.boundary_plot_command(p),
            "streamlines" => return self.trace_command(p, false),
            "field_lines" => return self.trace_command(p, true),
            "pathlines" => return self.pathlines_command(p),
            "contour" => return self.contour_command(p),
            "calculate" => return self.calculate_command(p),
            "report" => return self.report_command(p),
            "lic" => return self.lic_command(p),
            _ => {}
        }
        let (mesh, from) = if name == "glyphs" {
            let opts = glyph_options(p)?;
            let normals = p.get("normals").and_then(Value::as_bool).unwrap_or(false);
            let src = if normals && index(p, "volume")?.is_none() && p.get("mesh").is_none() {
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
                CommandError::new(
                    "not_found",
                    format!("no volume {i} (the scene has {} volumes)", self.scene.volumes.len()),
                )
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
    pub(crate) fn add_result(&mut self, mut mesh: MeshData, from: String, p: &Value) -> Value {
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

fn mesh_probe_method(mesh: &MeshData) -> &'static str {
    match (mesh.indices.len() >= 3, mesh.lines.len() >= 2) {
        (true, true) => "closest_primitive",
        (false, true) => igv_scene::ProbeMethod::ClosestSegment.name(),
        _ => igv_scene::ProbeMethod::ClosestTriangle.name(),
    }
}

fn plot_sample_count(p: &Value) -> Result<usize, CommandError> {
    let samples = index(p, "samples")?.unwrap_or(50);
    if !(2..=100_000).contains(&samples) {
        return Err(CommandError::params("samples must be between 2 and 100000"));
    }
    Ok(samples)
}

fn plot_range(values: impl Iterator<Item = f32>) -> Value {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for value in values.filter(|v| v.is_finite()) {
        lo = lo.min(value);
        hi = hi.max(value);
    }
    if lo <= hi { json!([lo, hi]) } else { Value::Null }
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
        let (method, missing, probe) = match src {
            Source::Volume(i) => (
                igv_scene::ProbeMethod::TetContainment.name(),
                "the point is outside every cell of the volume",
                igv_scene::probe_volume(&self.scene.volumes[i], point),
            ),
            Source::Mesh(i) => {
                let mesh = &self.scene.meshes[i];
                (
                    mesh_probe_method(mesh),
                    "mesh probes require valid triangles or line segments",
                    igv_scene::probe_mesh(mesh, point),
                )
            }
        };
        let Some(probe) = probe else {
            return Ok(
                json!({"found": false, "inside": false, "source": from, "point": point, "method": method, "fields": [], "message": missing}),
            );
        };
        Ok(json!({
            "found": true,
            "inside": probe.method == igv_scene::ProbeMethod::TetContainment,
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
        let samples = plot_sample_count(p)?;
        let src = self.cfd_source(p)?;
        let from = Self::source_label(&src);
        let (method, result) = match src {
            Source::Volume(i) => (
                igv_scene::ProbeMethod::TetContainment.name(),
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
                (mesh_probe_method(mesh), igv_scene::line_plot_mesh(mesh, a, b, samples, field, max_distance))
            }
        };
        let plot = result.map_err(|e| CommandError::new("invalid_params", e))?;
        let inside = plot.iter().filter(|s| s.inside).count();
        Ok(json!({
            "source": from,
            "field": field,
            "method": method,
            "samples": plot
                .iter()
                .map(|s| json!({"t": s.t, "x": s.point[0], "y": s.point[1], "z": s.point[2], "value": s.value, "inside": s.inside}))
                .collect::<Vec<_>>(),
            "count": plot.len(),
            "inside_count": inside,
            "range": plot_range(plot.iter().filter_map(|s| s.value)),
        }))
    }

    fn boundary_plot_command(&self, p: &Value) -> Result<Value, CommandError> {
        let field = str_param(p, "field")?;
        let samples = plot_sample_count(p)?;
        let path = index(p, "path")?.unwrap_or(0);
        let mesh_index = self.mesh_param(p)?.unwrap_or(0);
        let mesh = self.scene.meshes.get(mesh_index).ok_or_else(|| {
            CommandError::new(
                "not_found",
                format!("no mesh {mesh_index} (the scene has {} meshes)", self.scene.meshes.len()),
            )
        })?;
        let profile = igv_scene::boundary_plot(mesh, path, samples, field).map_err(CommandError::params)?;
        Ok(json!({
            "source": format!("mesh {mesh_index}"),
            "field": field,
            "field_units": profile.units,
            "path": path,
            "path_count": profile.path_count,
            "closed": profile.closed,
            "length": profile.length,
            "count": profile.samples.len(),
            "range": plot_range(profile.samples.iter().filter_map(|s| s.value)),
            "samples": profile.samples.iter().map(|s| json!({
                "distance": s.distance, "x": s.point[0], "y": s.point[1], "z": s.point[2], "value": s.value,
            })).collect::<Vec<_>>(),
        }))
    }
}

impl Session {
    /// `streamlines`, or `field_lines` when `field_lines` is set.
    fn trace_command(&mut self, p: &Value, field_lines: bool) -> Result<Value, CommandError> {
        let i = index(p, "volume")?.unwrap_or(0);
        let from = format!("volume {i}");
        let field = str_param(p, "field")?;
        let o = stream_options(p, field_lines)?;
        let seeds = self.resolve_seeds(p, i)?;
        let vol = self.scene.volumes.get(i).ok_or_else(|| {
            CommandError::new(
                "not_found",
                format!("no volume {i} (the scene has {} volumes)", self.scene.volumes.len()),
            )
        })?;
        let r = if field_lines {
            igv_scene::field_lines(vol, field, &seeds, &o)
        } else {
            igv_scene::streamlines(vol, field, &seeds, &o)
        }
        .map_err(|e| CommandError::new("invalid_params", e))?;
        let averaged = r.averaged_from_cells;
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
        if field_lines {
            out["closed"] = json!(
                r.lines
                    .iter()
                    .filter(|l| l.forward == Some(StopReason::Closed) || l.backward == Some(StopReason::Closed))
                    .count()
            );
            out["averaged_from_cells"] = json!(averaged);
            if averaged {
                out["note"] = json!(format!(
                    "'{field}' is cell data; it was averaged to the points (each source cell once) before integrating"
                ));
            }
        }
        Ok(out)
    }
}

impl Session {
    /// Hide the visible instances of mesh `i`; returns their indices.
    pub(crate) fn hide_mesh_instances(&mut self, i: usize) -> Vec<usize> {
        let mut hidden = Vec::new();
        for (k, inst) in self.scene.instances.iter_mut().enumerate() {
            if inst.visible && inst.geometry == igv_scene::Geometry::Mesh(i) {
                inst.visible = false;
                hidden.push(k);
            }
        }
        if !hidden.is_empty() {
            self.scene.touch();
        }
        hidden
    }

    fn lic_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let field = str_param(p, "field")?;
        let i = self
            .mesh_param(p)?
            .ok_or_else(|| CommandError::params("mesh is required: an index or a name, such as a slice's"))?;
        let mesh = self.scene.meshes.get(i).ok_or_else(|| {
            CommandError::new("not_found", format!("no mesh {i} (the scene has {} meshes)", self.scene.meshes.len()))
        })?;
        let mut o = igv_scene::LicOptions::default();
        if let Some(r) = index(p, "resolution")? {
            if !(16..=igv_scene::lic::MAX_RESOLUTION as usize).contains(&r) {
                return Err(CommandError::params(format!(
                    "resolution must be between 16 and {}",
                    igv_scene::lic::MAX_RESOLUTION
                )));
            }
            o.resolution = r as u32;
        }
        if let Some(v) = p.get("kernel_length") {
            o.kernel_length = v
                .as_f64()
                .filter(|x| x.is_finite() && *x >= 1.0)
                .ok_or_else(|| CommandError::params("kernel_length must be a number of at least 1 (pixels)"))?;
        }
        if let Some(v) = p.get("seed") {
            o.seed = v.as_u64().ok_or_else(|| CommandError::params("seed must be a non-negative integer"))?;
        }
        let hide = match p.get("hide_source") {
            None => true,
            Some(v) => v.as_bool().ok_or_else(|| CommandError::params("hide_source must be a boolean"))?,
        };
        let l = igv_scene::lic_mesh(mesh, field, &o).map_err(|e| CommandError::new("invalid_params", e))?;
        let texture = self.scene.textures.len();
        let material = igv_scene::PbrMaterial {
            name: l.texture.name.clone(),
            unlit: true,
            double_sided: true,
            base_color_texture: Some(texture),
            modulate_scalars: true,
            ..Default::default()
        };
        self.scene.textures.push(l.texture);
        self.scene.materials.push(material);
        let mut mesh = l.mesh;
        if let Some(n) = p.get("name").and_then(Value::as_str) {
            mesh.name = n.to_string();
        }
        let mut out = summarize(&mesh);
        let instance = self.scene.add_mesh(mesh, Some(self.scene.materials.len() - 1));
        out["added"] = json!(true);
        out["source"] = json!(format!("mesh {i}"));
        out["instance"] = json!(instance);
        out["mesh"] = json!(self.scene.meshes.len() - 1);
        out["texture"] = json!({"width": l.width, "height": l.height, "pixel_size": l.pixel_size});
        out["normal"] = json!(l.normal);
        out["axes"] = json!(l.axes);
        out["coverage"] = json!(l.inside.iter().filter(|&&b| b).count() as f64 / l.inside.len() as f64);
        if hide {
            out["hide_mesh"] = json!(i);
            out["hidden_instances"] = json!(self.hide_mesh_instances(i));
        }
        Ok(out)
    }

    fn contour_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let field = str_param(p, "field")?;
        let levels = match (p.get("values"), p.get("count")) {
            (Some(_), Some(_)) => return Err(CommandError::params("give values or count, not both")),
            (None, None) => {
                return Err(CommandError::params("give values (explicit levels) or count (evenly spaced levels)"));
            }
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

impl Session {
    /// Resolve `seeds`, including named boundary-patch seeds (`type: "patch"` or `type: "inlet"` with `patch`/`mesh`).
    pub(crate) fn resolve_seeds(&self, p: &Value, volume_index: usize) -> Result<Seeds, CommandError> {
        let s = p.get("seeds").filter(|s| s.is_object()).ok_or_else(|| {
            CommandError::params("seeds is required: {type: points|line|disc|rect|inlet|patch|magnitude, ...}")
        })?;
        let kind = str_param(s, "type")?;
        let patch_val = s.get("patch").or_else(|| s.get("mesh")).filter(|v| !v.is_null());
        if kind == "patch" || (kind == "inlet" && patch_val.is_some()) {
            let pv = patch_val
                .ok_or_else(|| CommandError::params("seeds.patch (mesh name or index) is required for patch seeds"))?;
            let pref = patch_ref(pv)?;
            let (_, ids) = self.resolve_patch(&pref)?;
            let vol = self.scene.volumes.get(volume_index).ok_or_else(|| {
                CommandError::new(
                    "not_found",
                    format!("no volume {volume_index} (the scene has {} volumes)", self.scene.volumes.len()),
                )
            })?;
            let max_count = match index(s, "max_count")? {
                Some(n) if n >= 1 => n,
                Some(_) => return Err(CommandError::params("seeds.max_count must be at least 1")),
                None => 100,
            };
            let meshes: Vec<&MeshData> = ids.iter().map(|&mi| self.scene.meshes[mi].as_ref()).collect();
            let pts = igv_scene::patch_seeds(&meshes, vol, max_count).map_err(CommandError::params)?;
            return Ok(Seeds::Points(pts));
        }
        seeds_param(p)
    }
}

pub(crate) fn seeds_param(p: &Value) -> Result<Seeds, CommandError> {
    let s = p
        .get("seeds")
        .filter(|s| s.is_object())
        .ok_or_else(|| CommandError::params("seeds is required: {type: points|line|disc|rect|inlet|magnitude, ...}"))?;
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
        "magnitude" => {
            let seed = match s.get("seed") {
                None => 0,
                Some(v) => {
                    v.as_u64().ok_or_else(|| CommandError::params("seeds.seed must be a non-negative integer"))?
                }
            };
            Ok(Seeds::Magnitude { count: count("count", None)?, seed })
        }
        other => Err(CommandError::params(format!(
            "seeds.type must be points, line, disc, rect, inlet or magnitude, not '{other}'"
        ))),
    }
}

/// Integration options; `field_lines` starts from the field-line defaults (both directions, closed loops).
pub(crate) fn stream_options(p: &Value, field_lines: bool) -> Result<StreamOptions, CommandError> {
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
    let mut o = if field_lines { StreamOptions::field_lines() } else { StreamOptions::default() };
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
    if let Some(fw) = p.get("follow_walls") {
        o.follow_walls = fw.as_bool().ok_or_else(|| CommandError::params("follow_walls must be true or false"))?;
    }
    if field_lines {
        if let Some(c) = p.get("closed") {
            o.closed_loops = c.as_bool().ok_or_else(|| CommandError::params("closed must be true or false"))?;
        }
        o.closed_tolerance = positive("closed_tolerance")?;
        if let Some(v) = p.get("min_loop_length") {
            o.min_loop_length = Some(
                v.as_f64()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .ok_or_else(|| CommandError::params("min_loop_length must be a non-negative number"))?,
            );
        }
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
    let at_least_one = |k: &str| -> Result<Option<usize>, CommandError> {
        match index(p, k)? {
            Some(0) => Err(CommandError::params(format!("{k} must be at least 1"))),
            n => Ok(n),
        }
    };
    if let Some(n) = at_least_one("max_count")? {
        o.max_count = n;
    }
    if let Some(n) = at_least_one("stride")? {
        o.stride = n;
    }
    match (at_least_one("count")?, p.get("max_count")) {
        (Some(_), Some(_)) => return Err(CommandError::params("give count (a random sample) or max_count, not both")),
        (Some(count), None) => {
            let seed = match p.get("seed") {
                None => 0,
                Some(v) => v.as_u64().ok_or_else(|| CommandError::params("seed must be a non-negative integer"))?,
            };
            o.sample = Some(GlyphSample { count, seed });
        }
        (None, _) if p.get("seed").is_some() => return Err(CommandError::params("seed needs count")),
        (None, _) => {}
    }
    if let Some(m) = p.get("mode") {
        o.shape =
            m.as_str().and_then(GlyphShape::parse).ok_or_else(|| CommandError::params("mode must be arrow or cone"))?;
    }
    Ok(o)
}

fn calc_error(e: igv_scene::CalcError) -> CommandError {
    CommandError::params(e.to_string())
}

/// A patch named by a mesh index or by a mesh name (every mesh of that name).
enum PatchRef {
    Index(usize),
    Name(String),
}

fn patch_ref(v: &Value) -> Result<PatchRef, CommandError> {
    if let Some(i) = v.as_u64() {
        Ok(PatchRef::Index(i as usize))
    } else if let Some(s) = v.as_str() {
        Ok(PatchRef::Name(s.to_string()))
    } else {
        Err(CommandError::params("a patch is a mesh index (integer) or a mesh name (string)"))
    }
}

fn location_name(l: igv_scene::ScalarLocation) -> &'static str {
    match l {
        igv_scene::ScalarLocation::Point => "point",
        igv_scene::ScalarLocation::Cell => "cell",
    }
}

impl Session {
    fn calculate_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let expression = str_param(p, "expression")?;
        let result_name = str_param(p, "result_name")?;
        let location = match p.get("location") {
            None | Some(Value::Null) => None,
            Some(v) => match v.as_str() {
                Some("point") => Some(igv_scene::ScalarLocation::Point),
                Some("cell") => Some(igv_scene::ScalarLocation::Cell),
                _ => return Err(CommandError::params("location must be 'point' or 'cell'")),
            },
        };
        let src = self.cfd_source(p)?;
        let from = Self::source_label(&src);
        let (info, arrays) = match src {
            Source::Volume(i) => {
                let v = std::sync::Arc::make_mut(&mut self.scene.volumes[i]);
                let info = igv_scene::calculate_volume(v, expression, result_name, location).map_err(calc_error)?;
                (info, v.scalars.iter().map(|a| a.name.clone()).collect::<Vec<_>>())
            }
            Source::Mesh(i) => {
                let m = std::sync::Arc::make_mut(&mut self.scene.meshes[i]);
                let info = igv_scene::calculate_mesh(m, expression, result_name, location).map_err(calc_error)?;
                (info, m.scalars.iter().map(|a| a.name.clone()).collect::<Vec<_>>())
            }
        };
        self.scene.touch();
        Ok(json!({
            "source": from,
            "name": info.name,
            "location": location_name(info.location),
            "components": info.components,
            "count": info.count,
            "range": info.range.map_or(Value::Null, |(lo, hi)| json!([lo, hi])),
            "arrays": arrays,
        }))
    }

    /// The label and mesh indices of a patch.
    fn resolve_patch(&self, r: &PatchRef) -> Result<(String, Vec<usize>), CommandError> {
        match r {
            PatchRef::Index(i) => match self.scene.meshes.get(*i) {
                Some(m) => Ok((m.name.clone(), vec![*i])),
                None => Err(CommandError::new(
                    "not_found",
                    format!("no mesh {i} (the scene has {} meshes)", self.scene.meshes.len()),
                )),
            },
            PatchRef::Name(n) => {
                let ids: Vec<usize> =
                    self.scene.meshes.iter().enumerate().filter(|(_, m)| m.name == *n).map(|(i, _)| i).collect();
                if ids.is_empty() {
                    let names: Vec<&str> = self.scene.meshes.iter().map(|m| m.name.as_str()).collect();
                    return Err(CommandError::new(
                        "not_found",
                        format!("no mesh named '{n}' (meshes: {})", names.join(", ")),
                    ));
                }
                Ok((n.clone(), ids))
            }
        }
    }

    fn patch(&self, r: &PatchRef, fields: &[String]) -> Result<(igv_scene::PatchReport, Vec<usize>), CommandError> {
        let (name, ids) = self.resolve_patch(r)?;
        let meshes: Vec<&MeshData> = ids.iter().map(|&i| self.scene.meshes[i].as_ref()).collect();
        let rep = igv_scene::patch_report(&name, &meshes, fields).map_err(CommandError::params)?;
        Ok((rep, ids))
    }

    fn report_command(&mut self, p: &Value) -> Result<Value, CommandError> {
        let fields: Vec<String> = match p.get("fields") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| v.as_str().map(str::to_string).ok_or_else(|| CommandError::params("fields must be strings")))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(CommandError::params("fields must be an array of array names")),
        };
        let refs: Vec<PatchRef> = match p.get("meshes") {
            None | Some(Value::Null) => (0..self.scene.meshes.len())
                .filter(|&i| !self.scene.meshes[i].indices.is_empty())
                .map(PatchRef::Index)
                .collect(),
            Some(Value::Array(a)) => a.iter().map(patch_ref).collect::<Result<_, _>>()?,
            Some(_) => return Err(CommandError::params("meshes must be an array of mesh indices or names")),
        };
        if refs.is_empty() {
            return Err(CommandError::new("not_found", "the scene has no meshes with triangles to report"));
        }
        let mut patches = Vec::new();
        for r in &refs {
            let (rep, ids) = self.patch(r, &fields)?;
            patches.push(patch_json(&rep, &ids));
        }
        let mut out = json!({"patches": patches});
        if let Some(d) = p.get("difference").filter(|d| !d.is_null()) {
            if fields.is_empty() {
                return Err(CommandError::params("difference needs fields"));
            }
            let get = |k: &str| {
                d.get(k).ok_or_else(|| CommandError::params(format!("difference.{k} is required"))).and_then(patch_ref)
            };
            let (a, _) = self.patch(&get("from")?, &fields)?;
            let (b, _) = self.patch(&get("to")?, &fields)?;
            out["difference"] = json!({
                "from": a.name,
                "to": b.name,
                "fields": igv_scene::mean_difference(&a, &b)
                    .into_iter()
                    .map(|(name, d)| json!({"name": name, "difference": d}))
                    .collect::<Vec<_>>(),
            });
        }
        Ok(out)
    }
}

fn patch_json(r: &igv_scene::PatchReport, ids: &[usize]) -> Value {
    json!({
        "name": r.name,
        "meshes": ids,
        "triangles": r.triangles,
        "area": r.area,
        "centroid": r.centroid,
        "fields": r.fields.iter().map(|f| {
            let mut v = json!({
                "name": f.name,
                "location": location_name(f.location),
                "components": f.components,
                "mean": f.mean,
                "min": f.min,
                "max": f.max,
            });
            if let Some(mv) = f.mean_vector {
                v["mean_vector"] = json!(mv);
            }
            if let Some(fl) = f.flux {
                v["flux"] = json!(fl);
            }
            v
        }).collect::<Vec<_>>(),
    })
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
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let p = |i: u32| glam::DVec3::from(m.positions[i as usize].map(f64::from));
                0.5 * (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length()
            })
            .sum()
    }

    #[test]
    fn slice_clip_and_iso_add_meshes() {
        let mut s = session();
        s.scene.add_volume(cube());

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
        s.scene.add_volume(cube());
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
        s.scene.add_volume(v);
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
        std::sync::Arc::make_mut(&mut s.scene.volumes[0]).scalars[1].values.fill(0.0);
        let r = s.execute("glyphs", json!({"field": "U"})).unwrap();
        assert_eq!(r["empty"], true);
        assert_eq!(s.scene.meshes.len(), n);
    }

    #[test]
    fn glyphs_on_a_named_slice_with_subsets() {
        let mut s = session();
        let mut v = cube();
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: v.positions.iter().flat_map(|p| [1.0 - p[1], p[0], 0.0]).collect(),
            units: None,
        });
        s.scene.add_volume(v);
        s.execute("slice", json!({"origin": [0.5, 0.5, 0.5], "normal": [0, 0, 1], "name": "mid"})).unwrap();
        let slice_points = s.scene.meshes[0].positions.len();
        assert!(slice_points >= 4);
        let per = igv_scene::GlyphShape::Arrow.vertex_count();
        // by name; the slice carries the interpolated point field
        let r = s.execute("glyphs", json!({"mesh": "mid", "field": "U"})).unwrap();
        assert_eq!(r["source"], "mesh 0");
        let all = r["vertices"].as_u64().unwrap() as usize / per;
        assert!(all >= 3, "{all} arrows on the slice");
        // the arrows lie in the slice plane
        assert!(s.scene.meshes[1].positions.iter().all(|p| (p[2] - 0.5).abs() < 0.1));
        let r = s.execute("glyphs", json!({"mesh": "mid", "field": "U", "stride": 2})).unwrap();
        assert!((r["vertices"].as_u64().unwrap() as usize / per) < all);
        let a = s.execute("glyphs", json!({"mesh": "mid", "field": "U", "count": 2, "seed": 5})).unwrap();
        assert_eq!(a["vertices"].as_u64().unwrap() as usize, 2 * per);
        let i = a["mesh"].as_u64().unwrap() as usize;
        let b = s.execute("glyphs", json!({"mesh": "mid", "field": "U", "count": 2, "seed": 5})).unwrap();
        let j = b["mesh"].as_u64().unwrap() as usize;
        assert_eq!(s.scene.meshes[i].positions, s.scene.meshes[j].positions, "same seed, same sample");
        // a name resolves to the last mesh of that name
        s.execute("slice", json!({"origin": [0.5, 0.5, 0.25], "normal": [0, 0, 1], "name": "mid"})).unwrap();
        let r = s.execute("glyphs", json!({"mesh": "mid", "field": "U"})).unwrap();
        assert_eq!(r["source"], format!("mesh {}", s.scene.meshes.len() - 2));

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("glyphs", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({"mesh": "nope", "field": "U"})), "not_found");
        assert_eq!(code(&mut s, json!({"mesh": "mid", "field": "U", "count": 3, "max_count": 3})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": "mid", "field": "U", "seed": 3})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": "mid", "field": "U", "stride": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": "mid", "field": "U", "count": 0})), "invalid_params");
    }

    #[test]
    fn lic_textures_a_named_slice() {
        let mut s = session();
        let mut v = cube();
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: v.positions.iter().flat_map(|p| [0.5 - p[1], p[0] - 0.5, 0.0]).collect(),
            units: None,
        });
        s.scene.add_volume(v);
        assert_eq!(s.execute("lic", json!({"mesh": "mid", "field": "U"})).unwrap_err().code, "not_found");
        s.execute("slice", json!({"origin": [0.5, 0.5, 0.5], "normal": [0, 0, 1], "name": "mid"})).unwrap();
        let r = s.execute("lic", json!({"mesh": "mid", "field": "U", "resolution": 64, "seed": 2})).unwrap();
        assert_eq!(r["added"], true);
        assert_eq!(r["name"], "mid lic");
        assert_eq!(r["source"], "mesh 0");
        assert_eq!(r["texture"]["width"], 64);
        assert_eq!(r["hidden_instances"], json!([0]));
        assert!(!s.scene.instances[0].visible && s.scene.instances[1].visible);
        let inst = &s.scene.instances[r["instance"].as_u64().unwrap() as usize];
        let mat = &s.scene.materials[inst.material.unwrap()];
        assert!(mat.unlit && mat.modulate_scalars);
        let tex = &s.scene.textures[mat.base_color_texture.unwrap()];
        assert_eq!((tex.width, tex.height), (64, 64));
        let lic = &s.scene.meshes[1];
        assert!(lic.uvs.is_some());
        assert!(lic.scalars.iter().any(|a| a.name == "U"), "the slice's arrays stay for colouring");

        // hide_source false keeps the source visible; the same seed gives the same texture
        s.execute("set_visibility", json!({"instances": [0], "visible": true})).unwrap();
        let r2 = s
            .execute("lic", json!({"mesh": 0, "field": "U", "resolution": 64, "seed": 2, "hide_source": false}))
            .unwrap();
        assert!(r2.get("hidden_instances").is_none() && s.scene.instances[0].visible);
        assert_eq!(s.scene.textures[0].rgba8, s.scene.textures[1].rgba8);

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("lic", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({"field": "U"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": 0, "field": "p"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": 0, "field": "U", "resolution": 8})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": 0, "field": "U", "kernel_length": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"mesh": 9, "field": "U"})), "not_found");
        // the outer surface of a clip is not planar
        s.execute("clip", json!({"normal": [1, 0, 0], "name": "half"})).unwrap();
        let e = s.execute("lic", json!({"mesh": "half", "field": "U"})).unwrap_err();
        assert!(e.message.contains("planar"), "{}", e.message);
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
        s.scene.add_volume(linear_cube());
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
        assert_eq!(
            s.execute("history", json!({})).unwrap()["commands"].as_array().unwrap().len(),
            0,
            "read-only commands are not replayed"
        );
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
    fn cfd_commands_sample_boundary_segments() {
        let mut s = session();
        s.scene.add_mesh(
            MeshData {
                name: "boundary".into(),
                positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                lines: vec![0, 1],
                scalars: vec![ScalarArray {
                    name: "Pressure".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![10.0, 30.0],
                    units: None,
                }],
                ..Default::default()
            },
            None,
        );
        let probe = s.execute("probe", json!({"mesh": 0, "point": [1.0, 0.25, 0.0]})).unwrap();
        assert_eq!(probe["method"], "closest_segment");
        assert_eq!(probe["position"], json!([1.0, 0.0, 0.0]));
        assert_eq!(probe["distance"], 0.25);
        assert_eq!(probe["fields"][0]["values"], json!([20.0]));
        let plot = s
            .execute(
                "line_plot",
                json!({
                    "mesh": 0, "a": [0.0, 0.25, 0.0], "b": [2.0, 0.25, 0.0],
                    "field": "Pressure", "samples": 3, "max_distance": 0.3,
                }),
            )
            .unwrap();
        assert_eq!(plot["method"], "closest_segment");
        assert_eq!(plot["inside_count"], 3);
        assert_eq!(plot["samples"][1]["value"], 20.0);
        assert_eq!(plot["range"], json!([10.0, 30.0]));
        assert_eq!(s.scene.meshes.len(), 1);
    }

    #[test]
    fn boundary_plot_command_returns_closed_path_samples_without_history() {
        let mut s = session();
        s.scene.add_mesh(
            MeshData {
                positions: vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 4.0, 0.0]],
                lines: vec![0, 1, 1, 2, 2, 0],
                scalars: vec![ScalarArray {
                    name: "Pressure".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![10.0, 13.0, 17.0],
                    units: Some("Pa".into()),
                }],
                ..Default::default()
            },
            None,
        );
        let plot = s.execute("boundary_plot", json!({"mesh": 0, "field": "Pressure", "samples": 5})).unwrap();
        assert_eq!(plot["length"], 12.0);
        assert_eq!(plot["closed"], true);
        assert_eq!(plot["path_count"], 1);
        assert_eq!(plot["samples"][1], json!({"distance": 3.0, "x": 3.0, "y": 0.0, "z": 0.0, "value": 13.0}));
        assert_eq!(plot["samples"][4]["value"], 10.0);
        assert_eq!(plot["field_units"], "Pa");
        assert_eq!(s.execute("history", json!({})).unwrap()["commands"], json!([]));
    }

    #[test]
    fn line_plot_command() {
        let mut s = session();
        s.scene.add_volume(linear_cube());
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
        s.scene.add_volume(flow_cube());

        let r = s.execute("streamlines", json!({"field": "U", "name": "sl", "seeds": {"type": "line", "a": [0.1, 0.2, 0.5], "b": [0.1, 0.8, 0.5], "count": 3}})).unwrap();
        assert_eq!(r["added"], true);
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["name"], "sl");
        assert_eq!(
            (r["seeds"].clone(), r["seeds_outside"].clone(), r["curves"].clone()),
            (json!(3), json!(0), json!(3))
        );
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
        let r = s
            .execute("streamlines", json!({"field": "U", "seeds": {"type": "points", "points": [[5, 5, 5]]}}))
            .unwrap();
        assert_eq!(
            (r["added"].clone(), r["empty"].clone(), r["seeds_outside"].clone()),
            (json!(false), json!(true), json!(1))
        );
        assert_eq!(s.scene.meshes.len(), n);

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("streamlines", p).unwrap_err().code;
        assert_eq!(code(&mut s, json!({"field": "U"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"seeds": {"type": "inlet"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "nope", "seeds": {"type": "inlet"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "p", "seeds": {"type": "inlet"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "spiral"}})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "line", "a": [0, 0, 0]}})), "invalid_params");
        assert_eq!(
            code(&mut s, json!({"field": "U", "seeds": {"type": "points", "points": [[1, 2]]}})),
            "invalid_params"
        );
        assert_eq!(
            code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "direction": "up"})),
            "invalid_params"
        );
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "max_steps": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "tubes": -1})), "invalid_params");
        assert_eq!(
            code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "tubes": 1, "tube_sides": 2})),
            "invalid_params"
        );
        assert_eq!(code(&mut s, json!({"field": "U", "seeds": {"type": "inlet"}, "volume": 4})), "not_found");

        // recorded for replay: the history rebuilds the same meshes in a fresh session
        let h = s.execute("history", json!({})).unwrap();
        let mut s2 = session();
        s2.scene.add_volume(flow_cube());
        s2.execute("replay", h.clone()).unwrap();
        assert_eq!(s2.scene.meshes.len(), s.scene.meshes.len());
        assert_eq!(s2.scene.meshes[0].positions, s.scene.meshes[0].positions);
        assert!(h["commands"].as_array().unwrap().iter().all(|c| c["name"] == "streamlines"));
    }

    #[test]
    fn contour_command() {
        let mut s = session();
        assert_eq!(s.execute("contour", json!({"field": "p", "count": 3})).unwrap_err().code, "not_found");
        s.scene.add_volume(cube());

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
        s2.scene.add_volume(cube());
        s2.execute("replay", json!({"commands": h["commands"].as_array().unwrap()[..3]})).unwrap();
        assert_eq!(s2.scene.meshes.len(), 2);
    }

    fn patch(name: &str, z: f32, flip: bool, p: f32) -> MeshData {
        let positions = vec![[0.0, 0.0, z], [1.0, 0.0, z], [1.0, 1.0, z], [0.0, 1.0, z]];
        MeshData {
            name: name.into(),
            scalars: vec![
                ScalarArray {
                    name: "p".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![p; 4],
                    units: None,
                },
                ScalarArray {
                    name: "U".into(),
                    location: ScalarLocation::Point,
                    components: 3,
                    values: [0.0, 0.0, 2.0].repeat(4),
                    units: None,
                },
            ],
            positions,
            indices: if flip { vec![0, 2, 1, 0, 3, 2] } else { vec![0, 1, 2, 0, 2, 3] },
            ..Default::default()
        }
    }

    #[test]
    fn calculate_command() {
        let mut s = session();
        s.scene.add_volume(linear_cube());
        let r = s.execute("calculate", json!({"expression": "p * 2 + x", "result_name": "q"})).unwrap();
        assert_eq!(r["source"], "volume 0");
        assert_eq!(r["name"], "q");
        assert_eq!(r["location"], "point");
        assert_eq!(r["components"], 1);
        assert_eq!(r["count"], 8);
        let v = &s.scene.volumes[0];
        let q = v.scalars.iter().find(|a| a.name == "q").unwrap();
        for (i, pos) in v.positions.iter().enumerate() {
            let p = pos[0] + 2.0 * pos[1] + 3.0 * pos[2];
            assert!((q.values[i] - (2.0 * p + pos[0])).abs() < 1e-5);
        }
        // a vector result, on a mesh
        s.scene.add_mesh(patch("a", 0.0, false, 1.0), None);
        let r = s
            .execute("calculate", json!({"mesh": 0, "expression": "U * 2", "result_name": "V", "location": "point"}))
            .unwrap();
        assert_eq!((r["components"].as_u64(), r["source"].as_str()), (Some(3), Some("mesh 0")));
        assert_eq!(r["range"], json!([4.0, 4.0]));
        assert!(r["arrays"].as_array().unwrap().iter().any(|n| n == "V"));
        // the new array is visible to the other passes
        let r = s.execute("probe", json!({"mesh": 0, "point": [0.5, 0.5, 0.0]})).unwrap();
        assert!(r["fields"].as_array().unwrap().iter().any(|f| f["name"] == "V"));
        // recorded for replay (the probe is not)
        let h = s.execute("history", json!({})).unwrap();
        assert_eq!(h["commands"].as_array().unwrap().len(), 2);
        assert_eq!(h["commands"][0]["name"], "calculate");
    }

    #[test]
    fn calculate_command_errors() {
        let mut s = session();
        let e = s.execute("calculate", json!({"expression": "1", "result_name": "q"})).unwrap_err();
        assert_eq!(e.code, "not_found");
        s.scene.add_mesh(patch("a", 0.0, false, 1.0), None);
        let e = s.execute("calculate", json!({"expression": "p +", "result_name": "q"})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert!(e.message.contains("at position 4"), "{}", e.message);
        let e = s.execute("calculate", json!({"expression": "nope", "result_name": "q"})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert!(e.message.contains("no array named 'nope'"));
        let e = s.execute("calculate", json!({"expression": "1", "result_name": "q", "location": "edge"})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert_eq!(s.execute("calculate", json!({"expression": "1"})).unwrap_err().code, "invalid_params");
        assert_eq!(
            s.execute("calculate", json!({"mesh": 4, "expression": "1", "result_name": "q"})).unwrap_err().code,
            "not_found"
        );
        // failed commands are not recorded and change nothing
        assert!(s.execute("history", json!({})).unwrap()["commands"].as_array().unwrap().is_empty());
        assert_eq!(s.scene.meshes[0].scalars.len(), 2);
        // mixing locations
        std::sync::Arc::make_mut(&mut s.scene.meshes[0]).scalars.push(ScalarArray {
            name: "c".into(),
            location: ScalarLocation::Cell,
            components: 1,
            values: vec![1.0, 3.0],
            units: None,
        });
        let e = s.execute("calculate", json!({"expression": "p + c", "result_name": "q"})).unwrap_err();
        assert!(e.message.contains("location"), "{}", e.message);
        let r = s.execute("calculate", json!({"expression": "p + c", "result_name": "q", "location": "cell"})).unwrap();
        assert_eq!((r["location"].as_str(), r["count"].as_u64()), (Some("cell"), Some(2)));
        assert_eq!(s.scene.meshes[0].scalars.last().unwrap().values, vec![2.0, 4.0]);
    }

    #[test]
    fn report_command() {
        let mut s = session();
        s.scene.add_mesh(patch("inlet", 0.0, false, 105.0), None);
        s.scene.add_mesh(patch("outlet", 1.0, true, 40.0), None);
        s.scene.add_mesh(patch("wall", 2.0, false, 1.0), None);
        let r = s.execute("report", json!({"fields": ["p", "U"]})).unwrap();
        let ps = r["patches"].as_array().unwrap();
        assert_eq!(ps.len(), 3);
        assert_eq!(ps[0]["name"], "inlet");
        assert!((ps[0]["area"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(ps[1]["centroid"][2], 1.0);
        let f = |p: usize, name: &str| {
            ps[p]["fields"].as_array().unwrap().iter().find(|f| f["name"] == name).unwrap().clone()
        };
        assert!((f(0, "p")["mean"].as_f64().unwrap() - 105.0).abs() < 1e-9);
        assert!((f(0, "U")["flux"].as_f64().unwrap() - 2.0).abs() < 1e-9);
        assert!((f(1, "U")["flux"].as_f64().unwrap() + 2.0).abs() < 1e-9, "reversed winding flips the sign");
        assert_eq!(f(0, "U")["components"], 3);
        // select by name and index, with a difference
        let r = s
            .execute(
                "report",
                json!({"meshes": ["inlet", 1], "fields": ["p"], "difference": {"from": "inlet", "to": "outlet"}}),
            )
            .unwrap();
        assert_eq!(r["patches"].as_array().unwrap().len(), 2);
        assert_eq!(r["patches"][1]["name"], "outlet");
        assert_eq!(r["difference"]["from"], "inlet");
        assert!((r["difference"]["fields"][0]["difference"].as_f64().unwrap() - 65.0).abs() < 1e-9);
        // data only: nothing added, nothing recorded
        assert_eq!(s.scene.meshes.len(), 3);
        assert!(s.execute("history", json!({})).unwrap()["commands"].as_array().unwrap().is_empty());
    }

    #[test]
    fn report_command_cell_fields_and_errors() {
        let mut s = session();
        assert_eq!(s.execute("report", json!({})).unwrap_err().code, "not_found");
        let mut m = patch("a", 0.0, false, 1.0);
        m.scalars.push(ScalarArray {
            name: "c".into(),
            location: ScalarLocation::Cell,
            components: 1,
            values: vec![1.0, 3.0],
            units: None,
        });
        s.scene.add_mesh(m, None);
        let r = s.execute("report", json!({"fields": ["c"]})).unwrap();
        assert_eq!(r["patches"][0]["fields"][0]["location"], "cell");
        assert!((r["patches"][0]["fields"][0]["mean"].as_f64().unwrap() - 2.0).abs() < 1e-9);
        assert_eq!(s.execute("report", json!({"meshes": ["nope"]})).unwrap_err().code, "not_found");
        assert_eq!(s.execute("report", json!({"meshes": [5]})).unwrap_err().code, "not_found");
        assert_eq!(s.execute("report", json!({"fields": ["zzz"]})).unwrap_err().code, "invalid_params");
        assert_eq!(s.execute("report", json!({"meshes": [true]})).unwrap_err().code, "invalid_params");
        let e = s.execute("report", json!({"difference": {"from": 0, "to": 0}})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert_eq!(
            s.execute("report", json!({"fields": ["c"], "difference": {"from": 0}})).unwrap_err().code,
            "invalid_params"
        );
    }

    /// `n`^3 hexahedra on `[-1, 1]^3` with the circular point field "B" = (-y, x, 0) and its per-cell copy "Bc".
    fn swirl_box(n: u32) -> VolumeMesh {
        let m = n + 1;
        let id = |i: u32, j: u32, k: u32| i + m * (j + m * k);
        let mut v = VolumeMesh { name: "swirl".into(), ..Default::default() };
        let at = |i: u32| -1.0 + 2.0 * i as f32 / n as f32;
        for k in 0..m {
            for j in 0..m {
                for i in 0..m {
                    v.positions.push([at(i), at(j), at(k)]);
                }
            }
        }
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let c = [
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i + 1, j + 1, k + 1),
                        id(i, j + 1, k + 1),
                    ];
                    v.add_cell(12, &c).unwrap();
                }
            }
        }
        let b: Vec<f32> = v.positions.iter().flat_map(|p| [-p[1], p[0], 0.0]).collect();
        let bc: Vec<f32> = v
            .tets
            .iter()
            .flat_map(|t| {
                let (x, y) = t.iter().fold((0.0, 0.0), |(x, y), &i| {
                    let p = v.positions[i as usize];
                    (x + p[0] / 4.0, y + p[1] / 4.0)
                });
                [-y, x, 0.0]
            })
            .collect();
        v.scalars.push(ScalarArray {
            name: "B".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: b,
            units: Some("T".into()),
        });
        v.scalars.push(ScalarArray {
            name: "Bc".into(),
            location: ScalarLocation::Cell,
            components: 3,
            values: bc,
            units: None,
        });
        v
    }

    #[test]
    fn field_lines_command() {
        let mut s = session();
        let p = json!({"field": "B", "seeds": {"type": "points", "points": [[0.5, 0.0, 0.0]]}});
        assert_eq!(s.execute("field_lines", p.clone()).unwrap_err().code, "not_found");
        s.scene.add_volume(swirl_box(6));

        // both directions and closed loops by default
        let r = s.execute("field_lines", json!({"field": "B", "name": "fl", "seeds": {"type": "points", "points": [[0.5, 0.0, 0.0], [0.0, 0.7, 0.2]]}})).unwrap();
        assert_eq!((r["added"].clone(), r["name"].clone()), (json!(true), json!("fl")));
        assert_eq!((r["curves"].clone(), r["closed"].clone()), (json!(2), json!(2)));
        assert_eq!(r["stops"], json!({"closed": 2}));
        assert_eq!(r["averaged_from_cells"], false);
        assert!(r.get("note").is_none());
        let want = std::f64::consts::TAU * (0.5 + 0.7);
        assert!((r["total_length"].as_f64().unwrap() - want).abs() < 0.05, "{}", r["total_length"]);
        let arrays = r["arrays"].as_array().unwrap();
        for n in ["B", "B magnitude", "arc length", "integration time", "streamline"] {
            assert!(arrays.iter().any(|a| a == n), "{n}");
        }

        // closed: false runs on to the caps; both directions are integrated
        let r = s.execute("field_lines", json!({"field": "B", "closed": false, "max_length": 5, "seeds": {"type": "points", "points": [[0.5, 0.0, 0.0]]}})).unwrap();
        assert_eq!(r["stops"], json!({"max_length": 2}));
        // a single direction, and explicit loop options
        let r = s.execute("field_lines", json!({"field": "B", "direction": "forward", "closed_tolerance": 0.05, "min_loop_length": 1.0, "seeds": {"type": "points", "points": [[0.5, 0.0, 0.0]]}})).unwrap();
        assert_eq!(r["stops"], json!({"closed": 1}));

        // a cell-data field is averaged to the points, with a note
        let r = s
            .execute("field_lines", json!({"field": "Bc", "seeds": {"type": "points", "points": [[0.5, 0.0, 0.0]]}}))
            .unwrap();
        assert_eq!(r["averaged_from_cells"], true);
        assert!(r["note"].as_str().unwrap().contains("averaged to the points"), "{}", r["note"]);
        assert_eq!(r["stops"], json!({"closed": 1}));

        // magnitude seeds: deterministic for a seed
        let mag = json!({"field": "B", "max_length": 1, "seeds": {"type": "magnitude", "count": 12, "seed": 42}});
        let a = s.execute("field_lines", mag.clone()).unwrap();
        let b = s.execute("field_lines", mag).unwrap();
        assert_eq!((a["seeds"].clone(), a["seeds_outside"].clone()), (json!(12), json!(0)));
        let (ma, mb) = (a["mesh"].as_u64().unwrap() as usize, b["mesh"].as_u64().unwrap() as usize);
        assert_eq!(s.scene.meshes[ma].positions, s.scene.meshes[mb].positions);
        // streamlines take magnitude seeds too
        let r = s
            .execute(
                "streamlines",
                json!({"field": "B", "max_length": 0.5, "seeds": {"type": "magnitude", "count": 3}}),
            )
            .unwrap();
        assert_eq!(r["curves"], 3);
        assert!(r.get("closed").is_none());

        let code = |s: &mut crate::Session, p: serde_json::Value| s.execute("field_lines", p).unwrap_err().code;
        let pt = json!({"type": "points", "points": [[0.5, 0.0, 0.0]]});
        assert_eq!(code(&mut s, json!({"seeds": pt.clone()})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "nope", "seeds": pt.clone()})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "B", "seeds": pt.clone(), "closed": "yes"})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "B", "seeds": pt.clone(), "closed_tolerance": 0})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "B", "seeds": pt.clone(), "min_loop_length": -1})), "invalid_params");
        assert_eq!(code(&mut s, json!({"field": "B", "seeds": {"type": "magnitude"}})), "invalid_params");
        assert_eq!(
            code(&mut s, json!({"field": "B", "seeds": {"type": "magnitude", "count": 3, "seed": -1}})),
            "invalid_params"
        );
        assert_eq!(code(&mut s, json!({"field": "B", "seeds": pt, "volume": 3})), "not_found");

        // recorded for replay
        let h = s.execute("history", json!({})).unwrap();
        let mut s2 = session();
        s2.scene.add_volume(swirl_box(6));
        s2.execute("replay", h.clone()).unwrap();
        assert_eq!(s2.scene.meshes.len(), s.scene.meshes.len());
        assert_eq!(s2.scene.meshes[0].positions, s.scene.meshes[0].positions);
        // and it runs as a background job
        assert!(crate::cfd_job::CfdJob::supports("field_lines"));
    }

    #[test]
    fn calculate_command_vector_calculus() {
        let mut s = session();
        s.scene.add_volume(swirl_box(2));
        let r = s.execute("calculate", json!({"expression": "curl(B)", "result_name": "w"})).unwrap();
        assert_eq!((r["components"].as_u64(), r["location"].as_str()), (Some(3), Some("point")));
        assert_eq!(r["range"], json!([2.0, 2.0]));
        let r = s.execute("calculate", json!({"expression": "Q(B)", "result_name": "q", "location": "cell"})).unwrap();
        assert_eq!((r["location"].as_str(), r["count"].as_u64()), (Some("cell"), Some(48)));
        assert_eq!(r["range"], json!([1.0, 1.0]));
        let r = s.execute("calculate", json!({"expression": "lambda2(B)", "result_name": "l2"})).unwrap();
        assert_eq!(r["range"], json!([-1.0, -1.0]));
        let r = s.execute("calculate", json!({"expression": "div(Bc)", "result_name": "d"})).unwrap();
        assert_eq!(r["location"], "cell");

        let e = s.execute("calculate", json!({"expression": "1 + grad(B)", "result_name": "g"})).unwrap_err();
        assert_eq!(e.code, "invalid_params");
        assert!(e.message.contains("tensor") && e.message.contains("at position 5"), "{}", e.message);
        // surface meshes have no volume derivatives
        s.scene.add_mesh(patch("a", 0.0, false, 1.0), None);
        let e = s.execute("calculate", json!({"mesh": 0, "expression": "curl(U)", "result_name": "w"})).unwrap_err();
        assert!(e.message.contains("needs a volume") && e.message.contains("at position 1"), "{}", e.message);
    }

    #[test]
    fn streamlines_command_follow_walls_and_named_patch_seeds() {
        let mut s = session();
        let mut v = VolumeMesh { name: "chan".into(), ..Default::default() };
        let n = 4usize;
        for k in 0..=n {
            for j in 0..=n {
                for i in 0..=n {
                    v.positions.push([i as f32 / n as f32, j as f32 / n as f32, k as f32 / n as f32]);
                }
            }
        }
        let idx = |i: usize, j: usize, k: usize| ((k * (n + 1) + j) * (n + 1) + i) as u32;
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    v.add_cell(
                        12,
                        &[
                            idx(i, j, k),
                            idx(i + 1, j, k),
                            idx(i + 1, j + 1, k),
                            idx(i, j + 1, k),
                            idx(i, j, k + 1),
                            idx(i + 1, j, k + 1),
                            idx(i + 1, j + 1, k + 1),
                            idx(i, j + 1, k + 1),
                        ],
                    )
                    .unwrap();
                }
            }
        }
        let uvals: Vec<f32> = v.positions.iter().flat_map(|_| [1.0f32, -0.5, 0.0]).collect();
        v.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: uvals,
            units: None,
        });
        s.scene.add_volume(v);
        // Add named boundary patch on x = 0 face.
        let inlet_mesh = MeshData {
            name: "inlet".into(),
            positions: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Default::default()
        };
        s.scene.add_mesh(inlet_mesh, None);

        // Named patch via type=inlet + patch="inlet" AND follow_walls=true.
        let r = s
            .execute(
                "streamlines",
                json!({
                    "field": "U",
                    "seeds": {"type": "inlet", "patch": "inlet", "max_count": 10},
                    "follow_walls": true
                }),
            )
            .unwrap();
        assert_eq!(r["seeds"].as_u64(), Some(2));
        assert_eq!(r["seeds_outside"].as_u64(), Some(0));
        assert_eq!(r["curves"].as_u64(), Some(2));
        let len_slide = r["total_length"].as_f64().unwrap();

        // Same patch via type=patch without follow_walls: curves exit bottom wall early, so shorter total length.
        let r2 = s
            .execute(
                "streamlines",
                json!({
                    "field": "U",
                    "seeds": {"type": "patch", "patch": "inlet", "max_count": 10},
                    "follow_walls": false
                }),
            )
            .unwrap();
        assert_eq!(r2["curves"].as_u64(), Some(2));
        assert!(len_slide > r2["total_length"].as_f64().unwrap() + 0.3);

        // Unknown patch name returns not_found.
        let err = s
            .execute("streamlines", json!({"field": "U", "seeds": {"type": "patch", "patch": "missing"}}))
            .unwrap_err();
        assert_eq!(err.code, "not_found");
    }
}
