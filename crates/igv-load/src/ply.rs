//! Fast path for binary little-endian PLY with plain numbers per vertex and triangles alone, which is what scanners,
//! Open3D and MeshLab write. The converter reads every value as `f64` and keeps a list per face; here the large arrays
//! are read in parallel straight from the file.
//!
//! The converter still reads a four-vertex stand-in with the same header, so names, notes, metadata and the choice of
//! arrays stay its own; [`Ply::fill`] then puts the real values in. [`Ply::parse`] says `None` for every file it does
//! not cover, damaged ones included, and the converter reads those and reports what is wrong.

use crate::mesh::srgb_to_linear;
use igv_scene::{ScalarArray, Scene};
use rayon::prelude::*;

/// Rows a thread takes at least.
const ROWS: usize = 8192;
/// Vertices in the stand-in: more than its one triangle has corners, so it is not taken for a triangle soup.
const STAND_IN: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Kind {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    #[inline(always)]
    fn read(self, b: &[u8]) -> f64 {
        match self {
            Self::I8 => f64::from(b[0] as i8),
            Self::U8 => f64::from(b[0]),
            Self::I16 => f64::from(i16::from_le_bytes([b[0], b[1]])),
            Self::U16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
            Self::I32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Self::U32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Self::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Self::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        }
    }
}

/// One number of every vertex.
#[derive(Clone, Copy)]
struct Column {
    kind: Kind,
    offset: usize,
}

impl Column {
    #[inline(always)]
    fn at(self, row: &[u8]) -> f64 {
        self.kind.read(&row[self.offset..])
    }
}

pub(crate) struct Ply<'a> {
    header: &'a str,
    vertices: &'a [u8],
    stride: usize,
    columns: Vec<(&'a str, Column)>,
    /// The triangles' corners; `None` for a point cloud.
    indices: Option<Vec<u32>>,
    origin: [f64; 3],
}

impl<'a> Ply<'a> {
    pub(crate) fn parse(bytes: &'a [u8]) -> Option<Self> {
        const END: &[u8] = b"\nend_header\n";
        let end = bytes[..bytes.len().min(1 << 16)].windows(END.len()).position(|w| w == END)? + END.len();
        let header = std::str::from_utf8(&bytes[..end]).ok()?;
        let mut lines = header.lines().map(str::trim_end);
        if lines.next()? != "ply" || lines.next()? != "format binary_little_endian 1.0" {
            return None;
        }
        let (mut count, mut faces, mut listed) = (None, None, false);
        let mut columns: Vec<(&str, Column)> = Vec::new();
        let mut stride = 0;
        for l in lines {
            match l.split(' ').collect::<Vec<_>>()[..] {
                ["comment" | "obj_info", ..] | ["end_header"] => {}
                ["element", "vertex", n] if count.is_none() => count = Some(n.parse::<usize>().ok()?),
                ["element", "face", n] if count.is_some() && faces.is_none() => faces = Some(n.parse::<usize>().ok()?),
                ["property", kind, name] if count.is_some() && faces.is_none() => {
                    let kind = Kind::parse(kind)?;
                    if columns.iter().any(|c| c.0 == name) || !covered(name) {
                        return None;
                    }
                    columns.push((name, Column { kind, offset: stride }));
                    stride += kind.size();
                }
                [
                    "property",
                    "list",
                    "uchar" | "uint8",
                    "int" | "int32" | "uint" | "uint32",
                    "vertex_indices" | "vertex_index",
                ] if faces.is_some() && !listed => listed = true,
                _ => return None,
            }
        }
        let (count, faces) = (count?, faces.unwrap_or(0));
        let has = |n: &str| columns.iter().any(|c| c.0 == n);
        let all_or_none = |n: [&str; 3]| n.iter().all(|n| has(n)) || !n.iter().any(|n| has(n));
        if !["x", "y", "z"].iter().all(|n| has(n))
            || !all_or_none(["nx", "ny", "nz"])
            || !all_or_none(["red", "green", "blue"])
            || count == 0
            || u32::try_from(count).is_err()
            // The converter welds a triangle soup, and paints a cloud without colours by its intensity.
            || (faces > 0 && (!listed || (columns.len() == 3 && Some(count) == faces.checked_mul(3))))
            || (faces == 0 && has("intensity") && !has("red"))
        {
            return None;
        }
        let (vertices, rest) = bytes[end..].split_at_checked(count.checked_mul(stride)?)?;
        let indices =
            if faces > 0 { Some(triangles(rest.get(..faces.checked_mul(13)?)?, count as u32)?) } else { None };
        let mut ply = Self { header, vertices, stride, columns, indices, origin: [0.0; 3] };
        ply.origin = ply.centre()?;
        Some(ply)
    }

    /// The same header with four vertices and at most one triangle, for the converter.
    pub(crate) fn stand_in(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for l in self.header.lines() {
            if l.starts_with("element vertex ") {
                out.extend_from_slice(format!("element vertex {STAND_IN}\n").as_bytes());
            } else if l.starts_with("element face ") {
                out.extend_from_slice(format!("element face {}\n", u8::from(self.indices.is_some())).as_bytes());
            } else {
                out.extend_from_slice(l.as_bytes());
                out.push(b'\n');
            }
        }
        out.resize(out.len() + STAND_IN * self.stride, 0);
        if self.indices.is_some() {
            out.extend_from_slice(&[3, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
        }
        out
    }

    /// Replaces the stand-in's values by the file's. False when the scene is not what the stand-in should have become.
    pub(crate) fn fill(self, scene: &mut Scene, file_len: usize, stand_in_len: usize) -> bool {
        let (read, really) = (format!("read {stand_in_len} bytes"), format!("read {file_len} bytes"));
        for p in &mut scene.provenance {
            if p.starts_with("import: ") {
                *p = p.replace(&read, &really);
            }
        }
        let normals = self.three(["nx", "ny", "nz"]);
        match (self.indices.is_some(), &mut scene.meshes[..], &mut scene.points[..]) {
            (true, [mesh], []) => {
                let mut m = (**mesh).clone();
                (m.origin, m.positions, m.normals) = (self.origin, self.positions(), normals);
                m.colors = self.colors(false);
                if !self.scalars(&mut m.scalars) {
                    return false;
                }
                m.indices = self.indices.unwrap_or_default();
                *mesh = m.into();
            }
            (false, [], [p]) => {
                (p.origin, p.positions, p.normals) = (self.origin, self.positions(), normals);
                p.colors = self.colors(true);
                return self.scalars(&mut p.scalars);
            }
            _ => return false,
        }
        true
    }

    fn column(&self, name: &str) -> Option<Column> {
        self.columns.iter().find(|c| c.0 == name).map(|c| c.1)
    }

    fn columns3(&self, names: [&str; 3]) -> Option<[Column; 3]> {
        Some([self.column(names[0])?, self.column(names[1])?, self.column(names[2])?])
    }

    fn rows(&self) -> impl IndexedParallelIterator<Item = &'a [u8]> {
        self.vertices.par_chunks_exact(self.stride).with_min_len(ROWS)
    }

    /// The middle of the bounding box; `None` when a position is not finite, which the converter refuses.
    fn centre(&self) -> Option<[f64; 3]> {
        let c = self.columns3(["x", "y", "z"])?;
        let none = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], true);
        let (lo, hi, finite) = self
            .rows()
            .fold(
                || none,
                |(mut lo, mut hi, mut ok), row| {
                    for k in 0..3 {
                        let v = c[k].at(row);
                        ok &= v.is_finite();
                        lo[k] = lo[k].min(v);
                        hi[k] = hi[k].max(v);
                    }
                    (lo, hi, ok)
                },
            )
            .reduce(
                || none,
                |a, b| {
                    (
                        std::array::from_fn(|k| a.0[k].min(b.0[k])),
                        std::array::from_fn(|k| a.1[k].max(b.1[k])),
                        a.2 && b.2,
                    )
                },
            );
        finite.then(|| std::array::from_fn(|k| 0.5 * (lo[k] + hi[k])))
    }

    fn positions(&self) -> Vec<[f32; 3]> {
        let Some(c) = self.columns3(["x", "y", "z"]) else { return Vec::new() };
        let o = self.origin;
        let one = |row: &[u8]| {
            let p: [f32; 3] = std::array::from_fn(|k| (c[k].at(row) - o[k]) as f32);
            if p.iter().all(|v| v.is_finite()) { p } else { [0.0; 3] }
        };
        self.rows().map(one).collect()
    }

    fn three(&self, names: [&str; 3]) -> Option<Vec<[f32; 3]>> {
        let c = self.columns3(names)?;
        Some(self.rows().map(|row| std::array::from_fn(|k| c[k].at(row) as f32)).collect())
    }

    /// As the converter has it: a channel with any value above 1 counts from 0 to 255. A cloud's colours are sRGB.
    fn colors(&self, srgb: bool) -> Option<Vec<[f32; 4]>> {
        let c = self.columns3(["red", "green", "blue"])?;
        let scale = c.map(|c| if self.rows().any(|row| c.at(row) > 1.0) { 1.0 / 255.0 } else { 1.0 });
        let value = |v: f64, k: usize| {
            let v = (v * scale[k]) as f32;
            if srgb { srgb_to_linear(v) } else { v }
        };
        Some(if c.iter().all(|c| c.kind == Kind::U8) {
            let table: [[f32; 256]; 3] = std::array::from_fn(|k| std::array::from_fn(|v| value(v as f64, k)));
            let at = |row: &[u8], k: usize| table[k][usize::from(row[c[k].offset])];
            self.rows().map(|row| [at(row, 0), at(row, 1), at(row, 2), 1.0]).collect()
        } else {
            let at = |row: &[u8], k: usize| value(c[k].at(row), k);
            self.rows().map(|row| [at(row, 0), at(row, 1), at(row, 2), 1.0]).collect()
        })
    }

    fn scalars(&self, arrays: &mut [ScalarArray]) -> bool {
        for a in arrays {
            let Some(c) = self.column(&a.name) else { return false };
            a.values = self.rows().map(|row| c.at(row) as f32).collect();
        }
        true
    }
}

/// Whether [`Ply`] reads a vertex property of this name as the converter does.
fn covered(name: &str) -> bool {
    let texture = matches!(name, "s" | "t" | "u" | "v" | "texture_u" | "texture_v");
    // Names that mean something to the scene, and Gaussian splats, which have readers of their own.
    let special = matches!(name, "normal" | "uv" | "color" | "tangent" | "material" | "opacity");
    !texture && !special && !["f_dc_", "f_rest_", "scale_", "rot_"].iter().any(|p| name.starts_with(p))
}

/// The corners of `faces`, 13 bytes each. `None` unless all are triangles with vertices below `count`.
fn triangles(faces: &[u8], count: u32) -> Option<Vec<u32>> {
    let faces = faces.as_chunks::<13>().0;
    let mut out = vec![[0u32; 3]; faces.len()];
    let good = out
        .par_iter_mut()
        .zip(faces)
        .with_min_len(ROWS)
        .map(|(t, f)| {
            *t = std::array::from_fn(|k| {
                let o = 1 + k * 4;
                u32::from_le_bytes([f[o], f[o + 1], f[o + 2], f[o + 3]])
            });
            f[0] == 3 && t.iter().all(|&i| i < count)
        })
        .reduce(|| true, |a, b| a && b);
    good.then(|| out.into_flattened())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConverterLoader;
    use igv_scene::Loader;

    const FACES: &str = "element face 2\nproperty list uchar int vertex_indices\n";

    fn file(properties: &str, faces: &str, row: impl Fn(usize) -> Vec<u8>, tail: &[u8]) -> Vec<u8> {
        let mut out = format!(
            "ply\nformat binary_little_endian 1.0\ncomment made here\nelement vertex 5\n{properties}{faces}end_header\n"
        )
        .into_bytes();
        (0..5).for_each(|i| out.extend(row(i)));
        out.extend_from_slice(tail);
        out
    }

    fn faces(corners: [[i32; 3]; 2]) -> Vec<u8> {
        corners.iter().flat_map(|t| [vec![3], t.iter().flat_map(|i| i.to_le_bytes()).collect()].concat()).collect()
    }

    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Loads `bytes` as they are, and with a header line the fast path does not know but the converter ignores.
    fn both_ways(name: &str, bytes: &[u8]) -> [Scene; 2] {
        let dir = std::env::temp_dir().join(format!("igv-ply-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shape.ply");
        let marked = String::from_utf8_lossy(&bytes[..44]).replacen("comment ", "remarks ", 1).into_bytes();
        let slow = [&marked[..], &bytes[44..]].concat();
        assert!(Ply::parse(bytes).is_some(), "{name}: the fast path takes it");
        assert!(Ply::parse(&slow).is_none(), "{name}: the converter takes it");
        let scenes = [bytes, &slow[..]].map(|b| {
            std::fs::write(&path, b).unwrap();
            ConverterLoader::new().load(&path).unwrap()
        });
        let _ = std::fs::remove_dir_all(&dir);
        scenes
    }

    fn same(name: &str, bytes: &[u8]) -> Scene {
        let [fast, slow] = both_ways(name, bytes);
        assert_eq!(format!("{:?}", fast.meshes), format!("{:?}", slow.meshes), "{name}");
        assert_eq!(format!("{:?}", fast.points), format!("{:?}", slow.points), "{name}");
        assert_eq!(format!("{:?}", fast.instances), format!("{:?}", slow.instances), "{name}");
        assert_eq!((&fast.provenance, &fast.metadata), (&slow.provenance, &slow.metadata), "{name}");
        fast
    }

    #[test]
    fn it_reads_what_the_converter_reads() {
        let xyz = "property float x\nproperty float y\nproperty float z\n";
        let at = |i: usize| [i as f32 * 1.1 + 100.0, (i * i) as f32 * 0.3, -(i as f32)];
        let two = faces([[0, 1, 2], [2, 3, 4]]);

        let s = same("bare", &file(xyz, FACES, |i| floats(&at(i)), &two));
        assert_eq!((s.meshes[0].positions.len(), &s.meshes[0].indices[..]), (5, &[0, 1, 2, 2, 3, 4][..]));

        let doubles = "property double x\nproperty double y\nproperty double z\nproperty double nx\nproperty double ny\n\
                       property double nz\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n\
                       property uchar alpha\nproperty short label\n";
        let row = |i: usize| {
            let mut r: Vec<u8> = [5e6 + i as f64, 0.1 * (i * i) as f64, 3.0, 0.0, 0.6, 0.8]
                .iter()
                .flat_map(|v: &f64| v.to_le_bytes())
                .collect();
            r.extend_from_slice(&[(i * 60) as u8, 1, 255, 9]);
            r.extend_from_slice(&(-(i as i16)).to_le_bytes());
            r
        };
        let s = same("all", &file(doubles, FACES, row, &two));
        assert_eq!(s.meshes[0].scalars.len(), 2);
        assert!(s.meshes[0].normals.is_some() && s.meshes[0].colors.is_some());
        let s = same("cloud", &file(doubles, "", row, &[]));
        assert_eq!(s.points[0].positions.len(), 5);

        let light =
            format!("{xyz}property float red\nproperty float green\nproperty float blue\nproperty float intensity\n");
        let row = |i: usize| floats(&[&at(i)[..], &[0.2 * i as f32, 0.5, 200.0, 7.0]].concat());
        same("float colours", &file(&light, "", row, &[]));
        same("float colours on a mesh", &file(&light, FACES, row, &two));
    }

    #[test]
    fn it_leaves_the_rest_to_the_converter() {
        let xyz = "property float x\nproperty float y\nproperty float z\n";
        let row = |i: usize| floats(&[i as f32, 1.0, 2.0]);
        let good = file(xyz, FACES, row, &faces([[0, 1, 2], [2, 3, 4]]));
        assert!(Ply::parse(&good).is_some());
        for cut in 0..good.len() {
            assert!(Ply::parse(&good[..cut]).is_none(), "cut at {cut}");
        }
        for bad in [[[0, 1, 2], [2, 3, 5]], [[0, 1, 2], [2, 3, -1]]] {
            assert!(Ply::parse(&file(xyz, FACES, row, &faces(bad))).is_none());
        }
        let mut quad = good.clone();
        let at = quad.len() - 26;
        quad[at] = 4;
        assert!(Ply::parse(&quad).is_none(), "a quad");
        let nan = file(xyz, "", |i| floats(&[i as f32, f32::NAN, 2.0]), &[]);
        assert!(Ply::parse(&nan).is_none(), "a position that is not a number");
        let grey = file(&format!("{xyz}property float intensity\n"), "", |_| floats(&[0.0; 4]), &[]);
        assert!(Ply::parse(&grey).is_none(), "a cloud painted by its intensity");
        let huge = String::from_utf8_lossy(&good).replace("vertex 5", "vertex 18446744073709551615");
        assert!(Ply::parse(huge.as_bytes()).is_none());
    }
}
