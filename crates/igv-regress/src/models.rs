//! Procedural models so the golden suite needs nothing from the (gitignored) `reference/` directory.

use igv_scene::{Camera, Light, LightKind, MeshData, PbrMaterial, Projection, Scene, SplatData};
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};

/// Paths of the generated model files.
pub struct Models {
    pub dir: PathBuf,
    pub sphere_stl: PathBuf,
    pub cube_obj: PathBuf,
    pub floor_obj: PathBuf,
    pub cloud_ply: PathBuf,
    pub sky_hdr: PathBuf,
    /// `.series` manifest of an unsteady vortex (legacy VTK snapshots; see [`write_cfd_series`]).
    pub cfd_series: PathBuf,
    /// Static two-wire magnetic field `B` on the same grid (see [`write_cfd_field`]).
    pub cfd_field: PathBuf,
    /// A 3D cube volume with a gyroid field (see [`write_gyroid_volume`]).
    pub gyroid_vtk: PathBuf,
}

/// Write all procedural files into `<temp>/igv-regress-models`.
pub fn generate() -> Result<Models, String> {
    let dir = std::env::temp_dir().join("igv-regress-models");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let m = Models {
        sphere_stl: dir.join("sphere.stl"),
        cube_obj: dir.join("cube.obj"),
        floor_obj: dir.join("floor.obj"),
        cloud_ply: dir.join("cloud.ply"),
        sky_hdr: dir.join("sky.hdr"),
        cfd_series: dir.join("cfd").join("vortex.series"),
        cfd_field: dir.join("cfd").join("wires.vtk"),
        gyroid_vtk: dir.join("cfd").join("gyroid.vtk"),
        dir,
    };
    write_sphere_stl(&m.sphere_stl)?;
    write_cube_obj(&m.dir, &m.cube_obj)?;
    std::fs::write(
        &m.floor_obj,
        "o floor\nv -2.5 -1.2 -2.5\nv 2.5 -1.2 -2.5\nv 2.5 -1.2 2.5\nv -2.5 -1.2 2.5\nf 1 4 3 2\n",
    )
    .map_err(|e| e.to_string())?;
    write_cloud_ply(&m.cloud_ply)?;
    write_sky_hdr(&m.sky_hdr, false)?;
    write_cfd_series(&m.cfd_series)?;
    write_cfd_field(&m.cfd_field)?;
    write_gyroid_volume(&m.gyroid_vtk)?;
    Ok(m)
}

fn e(err: impl std::fmt::Display) -> String {
    err.to_string()
}

/// Binary STL of a UV sphere (radius 1, 24 x 48), flat facet normals, outward winding.
fn write_sphere_stl(path: &Path) -> Result<(), String> {
    let (n_lat, n_lon) = (24u32, 48u32);
    let p = |i: u32, j: u32| {
        let (th, ph) = (i as f32 / n_lat as f32 * PI, j as f32 / n_lon as f32 * TAU);
        [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()]
    };
    let mut tris: Vec<[[f32; 3]; 3]> = Vec::new();
    for i in 0..n_lat {
        for j in 0..n_lon {
            let (a, b, c, d) = (p(i, j), p(i, j + 1), p(i + 1, j), p(i + 1, j + 1));
            for t in [[a, b, c], [b, d, c]] {
                let (u, v) = (sub(t[1], t[0]), sub(t[2], t[0]));
                let n = cross(u, v);
                if dot(n, n) < 1e-12 {
                    continue;
                }
                let centre = [
                    (t[0][0] + t[1][0] + t[2][0]) / 3.0,
                    (t[0][1] + t[1][1] + t[2][1]) / 3.0,
                    (t[0][2] + t[1][2] + t[2][2]) / 3.0,
                ];
                tris.push(if dot(n, centre) >= 0.0 { t } else { [t[0], t[2], t[1]] });
            }
        }
    }
    let mut buf = vec![0u8; 80];
    buf.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for t in &tris {
        let n = normalize(cross(sub(t[1], t[0]), sub(t[2], t[0])));
        for v in n.iter().chain(t.iter().flatten()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&[0, 0]);
    }
    std::fs::write(path, buf).map_err(e)
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt().max(1e-20);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Cube OBJ (side 1.4) with an MTL diffuse colour.
fn write_cube_obj(dir: &Path, path: &Path) -> Result<(), String> {
    std::fs::write(
        dir.join("cube.mtl"),
        "newmtl orange\nKd 0.90 0.45 0.10\nKa 0.0 0.0 0.0\nKs 0.1 0.1 0.1\nNs 20\nd 1.0\n",
    )
    .map_err(e)?;
    let mut s = String::from("mtllib cube.mtl\no cube\n");
    for z in [-0.7, 0.7] {
        for y in [-0.7, 0.7] {
            for x in [-0.7, 0.7] {
                s += &format!("v {x} {y} {z}\n");
            }
        }
    }
    // Vertex index = 1 + x + 2y + 4z (0/1 bits). Faces listed counter-clockwise seen from outside.
    s += "usemtl orange\nf 1 3 4 2\nf 5 6 8 7\nf 1 2 6 5\nf 3 7 8 4\nf 1 5 7 3\nf 2 4 8 6\n";
    std::fs::write(path, s).map_err(e)
}

/// ASCII PLY point cloud: 3000 points on a Fibonacci spiral over a sphere shell, with RGB colours.
fn write_cloud_ply(path: &Path) -> Result<(), String> {
    let n = 3000;
    let mut s = format!(
        "ply\nformat ascii 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    );
    let golden = PI * (3.0 - 5f32.sqrt());
    for i in 0..n {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let r = (1.0 - y * y).sqrt();
        let th = golden * i as f32;
        let c = |v: f32| ((v * 0.5 + 0.5) * 255.0) as u8;
        s += &format!(
            "{:.5} {:.5} {:.5} {} {} {}\n",
            r * th.cos(),
            y,
            r * th.sin(),
            c(th.cos() * r),
            c(y),
            c(th.sin() * r)
        );
    }
    std::fs::write(path, s).map_err(e)
}

/// Tiny equirectangular HDR environment: blue sky gradient, warm ground and a bright sun (`flat` = constant grey).
pub fn write_sky_hdr(path: &Path, flat: bool) -> Result<(), String> {
    let (w, h) = (64u32, 32u32);
    let mut img = image::Rgb32FImage::new(w, h);
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32; // 0 = zenith
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let mut c = if flat {
                [0.5, 0.5, 0.5]
            } else if v < 0.5 {
                let t = v * 2.0;
                [0.25 + 0.6 * t, 0.45 + 0.4 * t, 1.0 - 0.2 * t]
            } else {
                [0.35, 0.28, 0.2]
            };
            if !flat && ((u - 0.3).abs() < 0.04) && ((v - 0.25).abs() < 0.06) {
                c = [20.0, 18.0, 14.0];
            }
            img.put_pixel(x, y, image::Rgb(c));
        }
    }
    image::DynamicImage::ImageRgb32F(img).save_with_format(path, image::ImageFormat::Hdr).map_err(e)
}

// ---------------------------------------------------------------------------------------------------------------
// CFD fixtures: legacy VTK unstructured grids of hexahedra over the slab [-1, 1]^2 x [0, CFD_DEPTH].

/// Grid points along x, y and z.
pub const CFD_GRID: [usize; 3] = [21, 21, 3];
/// Thickness of the slab in z.
pub const CFD_DEPTH: f32 = 0.3;
/// Solver times of the vortex snapshots.
pub const CFD_TIMES: [f64; 3] = [0.0, 1.0, 2.0];

/// A point array's values at a position.
type PointFn = dyn Fn([f32; 3]) -> Vec<f32>;

/// The slab: `[-1, 1]^2 x [0, CFD_DEPTH]`.
const CFD_BOUNDS: ([f32; 3], [f32; 3]) = ([-1.0, -1.0, 0.0], [1.0, 1.0, CFD_DEPTH]);

/// Point positions of a regular `dims` grid over the box `lo..hi`, x fastest.
fn grid_points(dims: [usize; 3], (lo, hi): ([f32; 3], [f32; 3])) -> Vec<[f32; 3]> {
    let [nx, ny, nz] = dims;
    let at = |a: usize, i: usize, n: usize| lo[a] + (hi[a] - lo[a]) * i as f32 / (n - 1) as f32;
    let mut pts = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                pts.push([at(0, i, nx), at(1, j, ny), at(2, k, nz)]);
            }
        }
    }
    pts
}

/// ASCII legacy VTK `UNSTRUCTURED_GRID` of the slab's hexahedra (see [`write_hex_grid`]).
fn write_cfd_grid(path: &Path, title: &str, arrays: &[(&str, usize, &PointFn)]) -> Result<(), String> {
    write_hex_grid(path, title, CFD_GRID, CFD_BOUNDS, arrays)
}

/// ASCII legacy VTK `UNSTRUCTURED_GRID` of the hexahedra (VTK type 12) of a regular `dims` grid over `bounds`, with
/// point arrays: `(name, components, values per point)`.
fn write_hex_grid(
    path: &Path,
    title: &str,
    dims: [usize; 3],
    bounds: ([f32; 3], [f32; 3]),
    arrays: &[(&str, usize, &PointFn)],
) -> Result<(), String> {
    use std::fmt::Write;
    let [nx, ny, nz] = dims;
    let pts = grid_points(dims, bounds);
    let mut s =
        format!("# vtk DataFile Version 3.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS {} float\n", pts.len());
    for p in &pts {
        let _ = writeln!(s, "{} {} {}", p[0], p[1], p[2]);
    }
    let id = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
    let cells = (nx - 1) * (ny - 1) * (nz - 1);
    let _ = writeln!(s, "CELLS {cells} {}", cells * 9);
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let _ = writeln!(
                    s,
                    "8 {} {} {} {} {} {} {} {}",
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1)
                );
            }
        }
    }
    let _ = writeln!(s, "CELL_TYPES {cells}");
    s += &"12\n".repeat(cells);
    let _ = writeln!(s, "POINT_DATA {}", pts.len());
    for (name, components, f) in arrays {
        if *components == 3 {
            let _ = writeln!(s, "VECTORS {name} float");
        } else {
            let _ = writeln!(s, "SCALARS {name} float {components}\nLOOKUP_TABLE default");
        }
        for p in &pts {
            let v = f(*p);
            let line: Vec<String> = v.iter().map(|x| format!("{x:.6}")).collect();
            s += &line.join(" ");
            s.push('\n');
        }
    }
    std::fs::write(path, s).map_err(e)
}

/// Lamb-Oseen vortex at time `t`: circulation `2 (1 + 0.5 t)`, core radius 0.35, centre `(-0.3 + 0.3 t, 0)` moving
/// with a uniform drift `(0.3, 0.05)`. Returns the velocity `U` (no z component) and a pressure-like `p`.
pub fn cfd_vortex(p: [f32; 3], t: f32) -> ([f32; 3], f32) {
    let (gamma, rc, drift) = (2.0 * (1.0 + 0.5 * t), 0.35f32, [0.3f32, 0.05]);
    let (dx, dy) = (p[0] - (-0.3 + drift[0] * t), p[1] - drift[1] * t);
    let r2 = dx * dx + dy * dy;
    let core = (-r2 / (rc * rc)).exp();
    // u_theta / r, finite at the centre (the limit is gamma / (2 pi rc^2)).
    let w = if r2 < 1e-10 { gamma / (TAU * rc * rc) } else { gamma * (1.0 - core) / (TAU * r2) };
    ([drift[0] - w * dy, drift[1] + w * dx, 0.0], -0.5 * gamma * core)
}

/// Snapshots `vortex_<k>.vtk` of [`cfd_vortex`] at [`CFD_TIMES`] and the ParaView `.series` manifest listing them.
pub fn write_cfd_series(manifest: &Path) -> Result<(), String> {
    let dir = manifest.parent().ok_or("manifest has no folder")?;
    std::fs::create_dir_all(dir).map_err(e)?;
    let mut files = Vec::new();
    for (k, t) in CFD_TIMES.iter().enumerate() {
        let name = format!("vortex_{k}.vtk");
        let tf = *t as f32;
        write_cfd_grid(
            &dir.join(&name),
            &format!("igv regress vortex t={t}"),
            &[("U", 3, &move |p| cfd_vortex(p, tf).0.to_vec()), ("p", 1, &move |p| vec![cfd_vortex(p, tf).1])],
        )?;
        files.push(format!("{{\"name\": \"{name}\", \"time\": {t:?}}}"));
    }
    let json = format!("{{\"file-series-version\": \"1.0\", \"files\": [{}]}}\n", files.join(", "));
    std::fs::write(manifest, json).map_err(e)
}

/// Two parallel wires along z at `(+-0.45, 0)` carrying the same current, with a smoothed core (radius 0.15): the field
/// lines are closed loops around each wire inside a figure-eight separatrix through the origin and loops around both
/// outside it.
pub fn cfd_wires(p: [f32; 3]) -> [f32; 3] {
    let mut b = [0.0f32; 3];
    for cx in [-0.45f32, 0.45] {
        let (dx, dy) = (p[0] - cx, p[1]);
        let r2 = dx * dx + dy * dy;
        let w = if r2 < 1e-10 { 1.0 / (0.15 * 0.15) } else { (1.0 - (-r2 / (0.15 * 0.15)).exp()) / r2 };
        b[0] -= 0.2 * w * dy;
        b[1] += 0.2 * w * dx;
    }
    b
}

/// The static field [`cfd_wires`] as the point vector `B` of one legacy VTK file.
pub fn write_cfd_field(path: &Path) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(e)?;
    }
    write_cfd_grid(path, "igv regress two wires", &[("B", 3, &|p| cfd_wires(p).to_vec())])
}

// ---------------------------------------------------------------------------------------------------------------
// A 3D volume for the slice, clip and contour goldens: hexahedra over the cube [-1, 1]^3.

/// Grid points along each axis of the cube volume.
pub const GYROID_GRID: usize = 25;

/// A gyroid, `sin x cos y + sin y cos z + sin z cos x` at 1.25 periods across the cube, so its zero level is a
/// labyrinth of two interleaved tunnel networks. Range about `-1.5..1.5`.
pub fn gyroid(p: [f32; 3]) -> f32 {
    let [x, y, z] = p.map(|c| c * 1.25 * PI);
    x.sin() * y.cos() + y.sin() * z.cos() + z.sin() * x.cos()
}

/// The cube volume with point arrays `g` ([`gyroid`]), `r` (distance from the centre) and `U` (a swirl about z
/// rising with height: `(-y, x, z)`).
pub fn write_gyroid_volume(path: &Path) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(e)?;
    }
    write_hex_grid(
        path,
        "igv regress gyroid volume",
        [GYROID_GRID; 3],
        ([-1.0; 3], [1.0; 3]),
        &[
            ("g", 1, &|p| vec![gyroid(p)]),
            ("r", 1, &|p| vec![dot(p, p).sqrt()]),
            ("U", 3, &|p| vec![-p[1], p[0], p[2]]),
        ],
    )
}

// ---------------------------------------------------------------------------------------------------------------
// In-memory geometry for the path-tracer scenes.

pub fn uv_sphere(radius: f32, centre: [f32; 3], segments: u32, rings: u32) -> MeshData {
    let (mut pos, mut nrm) = (Vec::new(), Vec::new());
    for r in 0..=rings {
        let th = r as f32 / rings as f32 * PI;
        for s in 0..=segments {
            let ph = s as f32 / segments as f32 * TAU;
            let n = [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()];
            pos.push([centre[0] + n[0] * radius, centre[1] + n[1] * radius, centre[2] + n[2] * radius]);
            nrm.push(n);
        }
    }
    let stride = segments + 1;
    let mut idx = Vec::new();
    for r in 0..rings {
        for s in 0..segments {
            let a = r * stride + s;
            let b = a + stride;
            idx.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    MeshData { name: "sphere".into(), positions: pos, normals: Some(nrm), indices: idx, ..Default::default() }
}

/// Outward-facing axis-aligned box with flat normals.
pub fn box_mesh(c: [f32; 3], half: [f32; 3]) -> MeshData {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let (mut pos, mut nrm, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for (n, u, v) in faces {
        let base = pos.len() as u32;
        for (su, sv) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let mut p = [0.0f32; 3];
            for k in 0..3 {
                p[k] = c[k] + half[k] * (n[k] + su * u[k] + sv * v[k]);
            }
            pos.push(p);
            nrm.push(n);
        }
        if dot(cross(u, v), n) > 0.0 {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }
    MeshData { name: "box".into(), positions: pos, normals: Some(nrm), indices: idx, ..Default::default() }
}

/// Quad from `corner` spanned by `e1`, `e2`; faces `e1 x e2`.
pub fn quad(corner: [f32; 3], e1: [f32; 3], e2: [f32; 3]) -> MeshData {
    let p = |a: f32, b: f32| {
        [corner[0] + e1[0] * a + e2[0] * b, corner[1] + e1[1] * a + e2[1] * b, corner[2] + e1[2] * a + e2[2] * b]
    };
    let n = normalize(cross(e1, e2));
    MeshData {
        name: "quad".into(),
        positions: vec![p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)],
        normals: Some(vec![n; 4]),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

fn flip(mut m: MeshData) -> MeshData {
    for t in m.indices.chunks_exact_mut(3) {
        t.swap(1, 2);
    }
    if let Some(n) = &mut m.normals {
        n.iter_mut().for_each(|v| *v = [-v[0], -v[1], -v[2]]);
    }
    m
}

pub fn mat(color: [f32; 3], roughness: f32, metallic: f32) -> PbrMaterial {
    PbrMaterial { base_color: [color[0], color[1], color[2], 1.0], roughness, metallic, ..Default::default() }
}

/// Cornell-like box spanning [-1,1]^3, open towards +z, with an emissive ceiling quad.
pub fn cornell_box() -> Scene {
    let mut s = Scene::new("cornell");
    let light = PbrMaterial { emissive: [18.0, 15.0, 10.0], base_color: [0.0, 0.0, 0.0, 1.0], ..Default::default() };
    s.materials =
        vec![mat([0.73; 3], 1.0, 0.0), mat([0.65, 0.05, 0.05], 1.0, 0.0), mat([0.12, 0.45, 0.15], 1.0, 0.0), light];
    s.add_mesh(quad([-1.0, -1.0, 1.0], [2.0, 0.0, 0.0], [0.0, 0.0, -2.0]), Some(0));
    s.add_mesh(quad([-1.0, 1.0, -1.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]), Some(0));
    s.add_mesh(quad([-1.0, -1.0, -1.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]), Some(0));
    s.add_mesh(quad([-1.0, -1.0, -1.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]), Some(1));
    s.add_mesh(quad([1.0, -1.0, 1.0], [0.0, 2.0, 0.0], [0.0, 0.0, -2.0]), Some(2));
    s.add_mesh(box_mesh([-0.4, -0.55, -0.3], [0.35, 0.45, 0.35]), Some(0));
    s.add_mesh(box_mesh([0.45, -0.75, 0.25], [0.25, 0.25, 0.25]), Some(0));
    s.add_mesh(flip(quad([-0.3, 0.995, -0.3], [0.6, 0.0, 0.0], [0.0, 0.0, 0.6])), Some(3));
    s
}

pub fn cornell_camera() -> Camera {
    Camera {
        eye: [0.0, 0.0, 4.2],
        target: [0.0; 3],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    }
}

/// A sphere (`transmission` > 0 makes it glass) on a floor, in front of a red and a blue box; lit by a point light
/// and the sky HDRI.
pub fn sphere_on_floor(glass: bool) -> Scene {
    let mut s = Scene::new(if glass { "glass" } else { "sphere" });
    let sphere_mat = if glass {
        PbrMaterial {
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.0,
            transmission: 1.0,
            ior: 1.5,
            ..Default::default()
        }
    } else {
        mat([0.8, 0.3, 0.2], 0.4, 0.0)
    };
    s.materials = vec![
        sphere_mat,
        mat([0.6, 0.6, 0.6], 0.9, 0.0),
        mat([0.8, 0.1, 0.1], 0.8, 0.0),
        mat([0.1, 0.2, 0.8], 0.8, 0.0),
    ];
    s.add_mesh(uv_sphere(0.8, [0.0, -0.2, 0.0], 64, 32), Some(0));
    s.add_mesh(quad([-4.0, -1.0, 4.0], [8.0, 0.0, 0.0], [0.0, 0.0, -8.0]), Some(1));
    s.add_mesh(box_mesh([-1.3, -0.6, -1.6], [0.4, 0.4, 0.4]), Some(2));
    s.add_mesh(box_mesh([1.2, -0.6, -2.0], [0.4, 0.4, 0.4]), Some(3));
    s.lights.push(Light {
        kind: LightKind::Point,
        color: [1.0, 0.95, 0.9],
        intensity: 60.0,
        position: [2.0, 3.0, 3.0],
        direction: [0.0, -1.0, 0.0],
        cone: 0.0,
    });
    s
}

pub fn sphere_camera() -> Camera {
    Camera {
        eye: [0.0, 0.6, 4.0],
        target: [0.0, -0.2, 0.0],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    }
}

/// Three coloured Gaussian splats hovering over a split mirror/matte floor, exercising primary EWA compositing
/// alongside ray-traced secondary reflections (left) and soft Gaussian shadows (right).
pub fn splats_on_mirror() -> Scene {
    let mut s = Scene::new("splats_mirror");
    s.materials = vec![
        mat([0.85, 0.88, 0.92], 0.03, 1.0), // mirror left
        mat([0.45, 0.45, 0.45], 0.95, 0.0), // matte right
    ];
    // Split floor at y = -0.7, facing +Y, extending deep into -Z so its edge sits near the horizon.
    s.add_mesh(quad([-5.0, -0.7, 4.0], [5.25, 0.0, 0.0], [0.0, 0.0, -16.0]), Some(0));
    s.add_mesh(quad([0.25, -0.7, 4.0], [4.75, 0.0, 0.0], [0.0, 0.0, -16.0]), Some(1));
    let ang = 25.0f32.to_radians() * 0.5;
    s.add_splats(SplatData {
        name: "splats".into(),
        positions: vec![[-0.85, 0.08, 0.0], [-0.15, 0.22, -0.35], [0.95, 0.05, 0.0]],
        scales: vec![[0.28, 0.17, 0.24], [0.20, 0.28, 0.20], [0.34, 0.20, 0.34]],
        rotations: vec![[ang.cos(), 0.0, 0.0, ang.sin()], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        opacities: vec![0.96, 0.94, 0.99],
        colors: vec![[0.98, 0.22, 0.08], [0.10, 0.55, 0.98], [0.28, 0.90, 0.22]],
        ..Default::default()
    });
    let d = normalize([-0.15, -1.0, -0.15]);
    s.lights.push(Light {
        kind: LightKind::Directional,
        color: [1.0, 0.97, 0.92],
        intensity: 2.4,
        position: [0.0; 3],
        direction: [f64::from(d[0]), f64::from(d[1]), f64::from(d[2])],
        cone: 0.0,
    });
    s
}

pub fn splats_mirror_camera() -> Camera {
    Camera {
        eye: [0.0, 0.55, 3.8],
        target: [0.0, -0.35, 0.0],
        up: [0.0, 1.0, 0.0],
        projection: Projection::Perspective { fov_y_deg: 40.0 },
    }
}
