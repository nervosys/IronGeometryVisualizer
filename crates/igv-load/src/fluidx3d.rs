//! Import the binary legacy VTK field snapshots produced by FluidX3D.

use igv_scene::{MeshData, ScalarArray, ScalarLocation, Scene, VolumeMesh};
use std::path::Path;

pub(crate) fn load(mut bytes: &[u8], path: &Path) -> Option<Result<Scene, String>> {
    if !bytes.starts_with(b"# vtk DataFile Version ") {
        return None;
    }
    let _ = line(&mut bytes).ok()?;
    let title = line(&mut bytes).ok()?.strip_prefix("FluidX3D ")?;
    let encoding = line(&mut bytes).ok()?;
    if line(&mut bytes).ok()? != "DATASET STRUCTURED_POINTS" {
        // FluidX3D also exports STL-derived meshes as VTK POLYDATA.
        return None;
    }
    Some(load_field(bytes, title, encoding, path))
}

fn line<'a>(bytes: &mut &'a [u8]) -> Result<&'a str, String> {
    let end = bytes.iter().position(|&b| b == b'\n').ok_or("incomplete VTK header")?;
    let (header, rest) = bytes.split_at(end);
    *bytes = &rest[1..];
    std::str::from_utf8(header).map(str::trim).map_err(|_| "invalid UTF-8 in VTK header".into())
}

fn header<'a>(bytes: &mut &'a [u8], keyword: &str) -> Result<impl Iterator<Item = &'a str>, String> {
    let mut words = line(bytes)?.split_ascii_whitespace();
    if words.next() != Some(keyword) {
        return Err(format!("expected {keyword} in VTK header"));
    }
    Ok(words)
}

fn values<T: std::str::FromStr, const N: usize>(bytes: &mut &[u8], keyword: &str) -> Result<[T; N], String> {
    let fields = header(bytes, keyword)?.map(str::parse).collect::<Result<Vec<T>, _>>();
    fields.ok().and_then(|v| v.try_into().ok()).ok_or_else(|| format!("invalid {keyword} in VTK header"))
}

fn load_field(mut bytes: &[u8], title: &str, encoding: &str, path: &Path) -> Result<Scene, String> {
    if encoding != "BINARY" {
        return Err("expected binary FluidX3D VTK field data".into());
    }
    let dims = values::<usize, 3>(&mut bytes, "DIMENSIONS")?;
    let first = values::<f64, 3>(&mut bytes, "ORIGIN")?;
    let spacing = values::<f64, 3>(&mut bytes, "SPACING")?;
    let [n] = values::<usize, 1>(&mut bytes, "POINT_DATA")?;
    let points = dims.into_iter().try_fold(1usize, usize::checked_mul);
    if dims.contains(&0) || points != Some(n) || u32::try_from(n).is_err() {
        return Err("VTK dimensions and point count must agree and fit in 32-bit indices".into());
    }
    let grid = Grid::new(dims, first, spacing)?;
    let (name, step) = field_name(title);
    let field = read_field(bytes, n, name)?;
    let scene_name = path.file_stem().and_then(|s| s.to_str()).unwrap_or(title);
    let mut scene = Scene::new(scene_name);
    scene.metadata.insert("format".into(), "FluidX3D binary VTK".into());
    scene.metadata.insert("solver".into(), "FluidX3D".into());
    scene.metadata.insert("grid_dimensions".into(), format!("{} {} {}", dims[0], dims[1], dims[2]));
    if let Some(step) = step {
        scene.metadata.insert("solver_step".into(), step.to_string());
    }
    scene.provenance.push(format!("loaded {} as a FluidX3D field snapshot ({name})", path.display()));

    match dims.iter().position(|&d| d == 1) {
        Some(axis) => {
            scene.add_mesh(grid.face(axis, 0, name.to_string(), &field)?, None);
        }
        None => {
            for (axis, label) in ["x", "y", "z"].into_iter().enumerate() {
                scene.add_mesh(grid.face(axis, 0, format!("{label}-min"), &field)?, None);
                scene.add_mesh(grid.face(axis, dims[axis] - 1, format!("{label}-max"), &field)?, None);
            }
            scene.add_volume(grid.volume(n, name, field)?);
        }
    }
    Ok(scene)
}

fn field_name(title: &str) -> (&str, Option<u64>) {
    if let Some((field, step)) = title.strip_suffix(".vtk").and_then(|s| s.rsplit_once('-'))
        && !field.is_empty()
        && !step.is_empty()
        && step.bytes().all(|b| b.is_ascii_digit())
    {
        return (field, step.parse().ok());
    }
    ("data", None)
}

fn read_field(mut bytes: &[u8], n: usize, name: &str) -> Result<ScalarArray, String> {
    let fields: Vec<_> = header(&mut bytes, "SCALARS")?.collect();
    let [_, kind, components] = fields.as_slice() else {
        return Err("expected a FluidX3D SCALARS name, type and component count".into());
    };
    let components: u32 = components.parse().ok().filter(|c| (1..=4).contains(c)).ok_or("invalid component count")?;
    if line(&mut bytes)? != "LOOKUP_TABLE default" {
        return Err("expected LOOKUP_TABLE default in VTK header".into());
    }
    let (width, decode): (usize, fn(&[u8]) -> f32) = match *kind {
        "float" => (4, |b| f32::from_be_bytes(b.try_into().unwrap())),
        "double" => (8, |b| f64::from_be_bytes(b.try_into().unwrap()) as f32),
        "unsigned_char" => (1, |b| f32::from(b[0])),
        other => return Err(format!("unsupported FluidX3D VTK field type '{other}'")),
    };
    let count = n.checked_mul(components as usize).ok_or("VTK field value count overflows")?;
    let size = count.checked_mul(width).ok_or("VTK field byte count overflows")?;
    let payload = bytes.get(..size).ok_or("truncated FluidX3D VTK field data")?;
    if !bytes[size..].iter().all(u8::is_ascii_whitespace) {
        return Err("unexpected bytes after FluidX3D VTK field data".into());
    }
    let mut values = Vec::new();
    reserve(&mut values, count)?;
    values.extend(payload.chunks_exact(width).map(decode));
    Ok(ScalarArray { name: name.into(), components, location: ScalarLocation::Point, values, units: None })
}

fn reserve<T>(vec: &mut Vec<T>, count: usize) -> Result<(), String> {
    vec.try_reserve_exact(count).map_err(|e| format!("cannot allocate FluidX3D grid data: {e}"))
}

struct Grid {
    dims: [usize; 3],
    spacing: [f64; 3],
    half_span: [f64; 3],
    center: [f64; 3],
}

impl Grid {
    fn new(dims: [usize; 3], first: [f64; 3], spacing: [f64; 3]) -> Result<Self, String> {
        if dims.iter().filter(|&&d| d > 1).count() < 2 {
            return Err("FluidX3D VTK fields need at least two non-singleton dimensions".into());
        }
        let half_span = std::array::from_fn(|a| 0.5 * (dims[a] - 1) as f64 * spacing[a]);
        let center = std::array::from_fn(|a| first[a] + half_span[a]);
        for a in 0..3 {
            if !spacing[a].is_finite()
                || spacing[a] <= 0.0
                || !(half_span[a] as f32).is_finite()
                || (dims[a] > 1 && half_span[a] as f32 == 0.0)
                || !(center[a] + half_span[a]).is_finite()
            {
                return Err("invalid FluidX3D VTK origin or spacing".into());
            }
        }
        Ok(Self { dims, spacing, half_span, center })
    }

    fn position(&self, ijk: [usize; 3]) -> [f32; 3] {
        std::array::from_fn(|a| (ijk[a] as f64 * self.spacing[a] - self.half_span[a]) as f32)
    }

    fn point_index(&self, [x, y, z]: [usize; 3]) -> usize {
        x + self.dims[0] * (y + self.dims[1] * z)
    }

    fn volume(&self, points: usize, name: &str, field: ScalarArray) -> Result<VolumeMesh, String> {
        let [nx, ny, nz] = self.dims;
        let mut volume =
            VolumeMesh { name: name.into(), origin: self.center, scalars: vec![field], ..Default::default() };
        let tets = ((nx - 1) * (ny - 1) * (nz - 1)).checked_mul(6).ok_or("VTK grid cell count overflows")?;
        reserve(&mut volume.positions, points)?;
        reserve(&mut volume.tets, tets)?;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    volume.positions.push(self.position([x, y, z]));
                }
            }
        }
        for z in 0..nz - 1 {
            for y in 0..ny - 1 {
                for x in 0..nx - 1 {
                    let corners = [
                        [x, y, z],
                        [x + 1, y, z],
                        [x + 1, y + 1, z],
                        [x, y + 1, z],
                        [x, y, z + 1],
                        [x + 1, y, z + 1],
                        [x + 1, y + 1, z + 1],
                        [x, y + 1, z + 1],
                    ];
                    volume.add_cell(12, &corners.map(|p| self.point_index(p) as u32));
                }
            }
        }
        Ok(volume)
    }

    fn face(&self, axis: usize, index: usize, name: String, field: &ScalarArray) -> Result<MeshData, String> {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        let (nu, nv) = (self.dims[u], self.dims[v]);
        let comps = field.components as usize;
        let mut mesh = MeshData { name, origin: self.center, ..Default::default() };
        let mut data = Vec::new();
        reserve(&mut mesh.positions, nu * nv)?;
        reserve(&mut data, nu * nv * comps)?;
        let triangles = ((nu - 1) * (nv - 1)).checked_mul(6).ok_or("VTK grid face index count overflows")?;
        reserve(&mut mesh.indices, triangles)?;
        for j in 0..nv {
            for i in 0..nu {
                let mut p = [0; 3];
                (p[axis], p[u], p[v]) = (index, i, j);
                mesh.positions.push(self.position(p));
                let src = self.point_index(p) * comps;
                data.extend_from_slice(&field.values[src..src + comps]);
            }
        }
        let min_face = index == 0 && self.dims[axis] > 1;
        let mut normal = [0.0; 3];
        normal[axis] = if min_face { -1.0 } else { 1.0 };
        mesh.normals = Some(vec![normal; nu * nv]);
        for j in 0..nv - 1 {
            for i in 0..nu - 1 {
                let a = (i + nu * j) as u32;
                let b = a + 1;
                let c = b + nu as u32;
                let d = c - 1;
                let tris = if min_face { [a, d, c, a, c, b] } else { [a, b, c, a, c, d] };
                mesh.indices.extend_from_slice(&tris);
            }
        }
        mesh.scalars.push(ScalarArray {
            name: field.name.clone(),
            components: field.components,
            location: field.location,
            values: data,
            units: None,
        });
        Ok(mesh)
    }
}
