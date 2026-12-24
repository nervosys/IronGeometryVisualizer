//! Line integral convolution (LIC) of a vector field on a planar surface mesh, such as a slice.
//!
//! The mesh is rasterised into a square-pixel grid in its own plane: each pixel centre inside a triangle gets the
//! vector interpolated there (barycentric for point data, the triangle's value for cell data), projected onto the
//! plane. A white-noise image (SplitMix64, so the same seed gives the same picture) is then averaged along the
//! streamline of the projected field through each pixel, in both directions, with a Hann window over `kernel_length`
//! pixels (RK2 with half-pixel steps on the bilinearly interpolated unit direction, the noise read at the nearest
//! pixel). The field's magnitude does not matter, only its direction. A streamline stops at the edge of the mesh and at
//! zero vectors. The result is stretched to mean 0.5 and +-2.5 standard deviations over the pixels inside the mesh.
//!
//! The output is a copy of the mesh with plane UVs (u along the first in-plane axis, v along the second, both over
//! the raster) and a grey RGBA8 texture of the convolution, to be drawn with an unlit material whose base colour
//! texture it is. Pixels outside the mesh are mid-grey.

use crate::scene::{MeshData, ScalarArray, ScalarLocation, Texture};
use glam::DVec3;

/// Largest raster side, in pixels.
pub const MAX_RESOLUTION: u32 = 4096;
/// Step along the streamlines, in pixels.
const STEP: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LicOptions {
    /// Pixels along the longer side of the raster (16 to [`MAX_RESOLUTION`]).
    pub resolution: u32,
    /// Total length of the convolution kernel, in pixels (half of it each way along the streamline).
    pub kernel_length: f64,
    /// Seed of the white noise.
    pub seed: u64,
}

impl Default for LicOptions {
    fn default() -> Self {
        LicOptions { resolution: 512, kernel_length: 30.0, seed: 0 }
    }
}

/// The convolution and the textured mesh.
#[derive(Debug, Clone)]
pub struct Lic {
    /// The source mesh with plane UVs.
    pub mesh: MeshData,
    /// Grey RGBA8 texture of `intensity` (sRGB-encoded).
    pub texture: Texture,
    /// Raster size; row `j` is v = (j + 0.5) / height.
    pub width: u32,
    pub height: u32,
    /// Contrast-stretched convolution per pixel in [0, 1], row-major (0.5 outside the mesh).
    pub intensity: Vec<f32>,
    /// Whether each pixel centre lies on the mesh.
    pub inside: Vec<bool>,
    /// Unit normal of the mesh plane and the in-plane axes of u and v.
    pub normal: [f64; 3],
    pub axes: [[f64; 3]; 2],
    /// Pixel size in source units.
    pub pixel_size: f64,
}

/// The plane of a mesh: the area-weighted normal (each triangle's turned to agree with the largest one, so the
/// winding does not matter) through the vertex centroid, with in-plane axes chosen from the world axes least aligned
/// with the normal (so a z-normal slice gets u = x, v = y). An error when the mesh has no area or a vertex lies off
/// the plane by more than 1e-3 of the bounds diagonal.
fn mesh_plane(mesh: &MeshData) -> Result<(DVec3, DVec3, DVec3, DVec3), String> {
    let p = |i: u32| DVec3::from(mesh.positions.get(i as usize).map_or([0.0; 3], |q| q.map(f64::from)));
    let crosses: Vec<DVec3> =
        mesh.indices.as_chunks::<3>().0.iter().map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]))).collect();
    let largest = crosses.iter().copied().fold(DVec3::ZERO, |a, c| if c.length() > a.length() { c } else { a });
    let n: DVec3 = crosses.iter().map(|&c| if c.dot(largest) < 0.0 { -c } else { c }).sum();
    let n = n.try_normalize().ok_or_else(|| format!("mesh '{}' has no triangle area for LIC", mesh.name))?;
    let o = mesh.positions.iter().map(|q| DVec3::from(q.map(f64::from))).sum::<DVec3>() / mesh.positions.len() as f64;
    let diag = mesh.bounds().diagonal().max(f64::MIN_POSITIVE);
    let off = mesh.positions.iter().map(|q| (DVec3::from(q.map(f64::from)) - o).dot(n).abs()).fold(0.0, f64::max);
    if off > 1e-3 * diag {
        return Err(format!(
            "LIC needs a planar mesh: '{}' has a vertex {off:.3e} off its mean plane (more than 1e-3 of its size); \
             use a slice",
            mesh.name
        ));
    }
    let axes = [DVec3::X, DVec3::Y, DVec3::Z];
    let a = axes.into_iter().fold(DVec3::X, |best, a| if a.dot(n).abs() < best.dot(n).abs() - 1e-9 { a } else { best });
    let u = (a - n * a.dot(n)).normalize();
    let v = n.cross(u);
    Ok((o, n, u, v))
}

/// The vector array `field` as 3-vectors, with its location.
fn vectors(mesh: &MeshData, field: &str) -> Result<(ScalarLocation, Vec<DVec3>), String> {
    let a: &ScalarArray = mesh
        .scalars
        .iter()
        .find(|a| a.name == field && a.location == ScalarLocation::Point)
        .or_else(|| mesh.scalars.iter().find(|a| a.name == field))
        .ok_or_else(|| format!("mesh '{}' has no array '{field}'", mesh.name))?;
    let k = a.components as usize;
    if k != 2 && k != 3 {
        return Err(format!("array '{field}' has {k} components; LIC needs a vector of 2 or 3"));
    }
    let want = match a.location {
        ScalarLocation::Point => mesh.positions.len(),
        ScalarLocation::Cell => mesh.triangle_count(),
    };
    if a.values.len() != want * k {
        return Err(format!(
            "array '{field}' does not have one tuple per {}",
            match a.location {
                ScalarLocation::Point => "point",
                ScalarLocation::Cell => "triangle",
            }
        ));
    }
    let v = a
        .values
        .chunks_exact(k)
        .map(|t| DVec3::new(f64::from(t[0]), f64::from(t[1]), if k > 2 { f64::from(t[2]) } else { 0.0 }))
        .collect();
    Ok((a.location, v))
}

/// The in-plane field on the raster: a unit direction per pixel (zero where the field vanishes) and the inside mask.
struct Raster {
    w: usize,
    h: usize,
    dir: Vec<[f32; 2]>,
    inside: Vec<bool>,
}

impl Raster {
    /// Bilinear unit direction at pixel coordinates (pixel `i` spans [i, i + 1)), from the inside neighbours only.
    fn sample(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let mut acc = [0.0; 2];
        let mut wsum = 0.0;
        for (dx, dy, w) in
            [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)]
        {
            let (i, j) = (x0 as i64 + dx, y0 as i64 + dy);
            if i < 0 || j < 0 || i >= self.w as i64 || j >= self.h as i64 {
                continue;
            }
            let k = j as usize * self.w + i as usize;
            if self.inside[k] && w > 0.0 {
                acc[0] += w * f64::from(self.dir[k][0]);
                acc[1] += w * f64::from(self.dir[k][1]);
                wsum += w;
            }
        }
        if wsum <= 0.0 {
            return None;
        }
        let len = (acc[0] * acc[0] + acc[1] * acc[1]).sqrt();
        (len > 1e-9).then(|| [acc[0] / len, acc[1] / len])
    }

    /// The pixel under a point, when it is on the mesh.
    fn pixel(&self, x: f64, y: f64) -> Option<usize> {
        if x < 0.0 || y < 0.0 {
            return None;
        }
        let (i, j) = (x as usize, y as usize);
        (i < self.w && j < self.h && self.inside[j * self.w + i]).then_some(j * self.w + i)
    }
}

/// Convolve the noise along the streamline through the centre of pixel `k`.
fn convolve(r: &Raster, noise: &[f32], k: usize, half: f64) -> f32 {
    let (x0, y0) = ((k % r.w) as f64 + 0.5, (k / r.w) as f64 + 0.5);
    let mut sum = f64::from(noise[k]);
    let mut wsum = 1.0;
    let steps = (half / STEP).ceil() as usize;
    for sign in [1.0, -1.0] {
        let (mut x, mut y) = (x0, y0);
        for s in 1..=steps {
            let Some(d0) = r.sample(x, y) else { break };
            let (mx, my) = (x + sign * 0.5 * STEP * d0[0], y + sign * 0.5 * STEP * d0[1]);
            let Some(d1) = r.sample(mx, my) else { break };
            // keep the orientation of the first direction, so a sign flip of the interpolated field does not reverse
            let flip = if d1[0] * d0[0] + d1[1] * d0[1] < 0.0 { -1.0 } else { 1.0 };
            x += sign * STEP * flip * d1[0];
            y += sign * STEP * flip * d1[1];
            let Some(p) = r.pixel(x, y) else { break };
            let t = s as f64 * STEP / half;
            let w = 0.5 * (1.0 + (std::f64::consts::PI * t.min(1.0)).cos());
            sum += w * f64::from(noise[p]);
            wsum += w;
        }
    }
    (sum / wsum) as f32
}

/// LIC of the vector array `field` over a planar surface mesh. See the module documentation.
pub fn lic_mesh(mesh: &MeshData, field: &str, opts: &LicOptions) -> Result<Lic, String> {
    if mesh.triangle_count() == 0 {
        return Err(format!("mesh '{}' has no triangles; LIC needs a planar surface such as a slice", mesh.name));
    }
    if !(16..=MAX_RESOLUTION).contains(&opts.resolution) {
        return Err(format!("resolution must be between 16 and {MAX_RESOLUTION}"));
    }
    if !(opts.kernel_length.is_finite() && opts.kernel_length >= 1.0) {
        return Err("kernel_length must be at least 1 pixel".into());
    }
    let (location, vecs) = vectors(mesh, field)?;
    let (o, n, u, v) = mesh_plane(mesh)?;
    let st: Vec<[f64; 2]> = mesh
        .positions
        .iter()
        .map(|q| {
            let d = DVec3::from(q.map(f64::from)) - o;
            [d.dot(u), d.dot(v)]
        })
        .collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in &st {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let ext = [hi[0] - lo[0], hi[1] - lo[1]];
    let px = ext[0].max(ext[1]) / f64::from(opts.resolution);
    if !(px > 0.0 && px.is_finite()) {
        return Err(format!("mesh '{}' has no extent in its plane", mesh.name));
    }
    let w = ((ext[0] / px).ceil() as usize).clamp(1, MAX_RESOLUTION as usize);
    let h = ((ext[1] / px).ceil() as usize).clamp(1, MAX_RESOLUTION as usize);
    // pixel coordinates of each vertex (pixel i spans [i, i + 1))
    let pc: Vec<[f64; 2]> = st.iter().map(|p| [(p[0] - lo[0]) / px, (p[1] - lo[1]) / px]).collect();

    let mut r = Raster { w, h, dir: vec![[0.0; 2]; w * h], inside: vec![false; w * h] };
    for (t, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (Some(pa), Some(pb), Some(pcc)) = (pc.get(a), pc.get(b), pc.get(c)) else { continue };
        let det = (pb[0] - pa[0]) * (pcc[1] - pa[1]) - (pcc[0] - pa[0]) * (pb[1] - pa[1]);
        if det.abs() < 1e-12 {
            continue;
        }
        let i0 = (pa[0].min(pb[0]).min(pcc[0]) - 0.5).floor().max(0.0) as usize;
        let i1 = ((pa[0].max(pb[0]).max(pcc[0]) - 0.5).ceil().max(0.0) as usize).min(w - 1);
        let j0 = (pa[1].min(pb[1]).min(pcc[1]) - 0.5).floor().max(0.0) as usize;
        let j1 = ((pa[1].max(pb[1]).max(pcc[1]) - 0.5).ceil().max(0.0) as usize).min(h - 1);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let (x, y) = (i as f64 + 0.5, j as f64 + 0.5);
                let l1 = ((pb[0] - x) * (pcc[1] - y) - (pcc[0] - x) * (pb[1] - y)) / det;
                let l2 = ((pcc[0] - x) * (pa[1] - y) - (pa[0] - x) * (pcc[1] - y)) / det;
                let l3 = 1.0 - l1 - l2;
                if l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9 {
                    continue;
                }
                let f = match location {
                    ScalarLocation::Point => vecs[a] * l1 + vecs[b] * l2 + vecs[c] * l3,
                    ScalarLocation::Cell => vecs[t],
                };
                let k = j * w + i;
                r.inside[k] = true;
                let d = [f.dot(u), f.dot(v)];
                let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
                r.dir[k] =
                    if len > 0.0 && len.is_finite() { [(d[0] / len) as f32, (d[1] / len) as f32] } else { [0.0; 2] };
            }
        }
    }
    if !r.inside.iter().any(|&b| b) {
        return Err(format!("mesh '{}' covers no pixel at resolution {}", mesh.name, opts.resolution));
    }

    let mut rng = crate::streamlines::SplitMix64(opts.seed);
    let noise: Vec<f32> = (0..w * h).map(|_| rng.unit() as f32).collect();
    let half = 0.5 * opts.kernel_length;
    let mut raw = vec![0.5f32; w * h];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 16);
    let rows_per = h.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk, out) in raw.chunks_mut(rows_per * w).enumerate() {
            let (r, noise) = (&r, &noise);
            scope.spawn(move || {
                let first = chunk * rows_per * w;
                for (o, val) in out.iter_mut().enumerate() {
                    let k = first + o;
                    if r.inside[k] {
                        *val = convolve(r, noise, k, half);
                    }
                }
            });
        }
    });

    // contrast stretch over the inside pixels
    let ins: Vec<f64> = raw.iter().zip(&r.inside).filter(|(_, i)| **i).map(|(v, _)| f64::from(*v)).collect();
    let mean = ins.iter().sum::<f64>() / ins.len() as f64;
    let sd = (ins.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ins.len() as f64).sqrt().max(1e-6);
    let intensity: Vec<f32> = raw
        .iter()
        .zip(&r.inside)
        .map(|(v, i)| if *i { (0.5 + (f64::from(*v) - mean) / (5.0 * sd)).clamp(0.0, 1.0) as f32 } else { 0.5 })
        .collect();
    let mut rgba8 = Vec::with_capacity(w * h * 4);
    for g in &intensity {
        let b = (g * 255.0).round() as u8;
        rgba8.extend_from_slice(&[b, b, b, 255]);
    }

    let mut out = mesh.clone();
    out.name = format!("{} lic", mesh.name);
    out.uvs = Some(pc.iter().map(|p| [(p[0] / w as f64) as f32, (p[1] / h as f64) as f32]).collect());
    Ok(Lic {
        texture: Texture {
            name: format!("{} lic {field}", mesh.name),
            width: w as u32,
            height: h as u32,
            srgb: true,
            rgba8,
        },
        mesh: out,
        width: w as u32,
        height: h as u32,
        intensity,
        inside: r.inside,
        normal: n.to_array(),
        axes: [u.to_array(), v.to_array()],
        pixel_size: px,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square [-1, 1]^2 at height z, split into an n x n grid of quads, with a point field from `f(x, y)`.
    fn square(n: usize, z: f32, f: impl Fn(f32, f32) -> [f32; 3]) -> MeshData {
        let mut m = MeshData { name: "sq".into(), ..Default::default() };
        let mut vals = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                let (x, y) = (-1.0 + 2.0 * i as f32 / n as f32, -1.0 + 2.0 * j as f32 / n as f32);
                m.positions.push([x, y, z]);
                vals.extend_from_slice(&f(x, y));
            }
        }
        let id = |i: usize, j: usize| (j * (n + 1) + i) as u32;
        for j in 0..n {
            for i in 0..n {
                m.indices.extend_from_slice(&[id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                m.indices.extend_from_slice(&[id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
        m.scalars.push(ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Point,
            components: 3,
            values: vals,
            units: None,
        });
        m
    }

    /// Pearson correlation of the intensity between pixel pairs (p, p + offset(p)) over pixels selected by `keep`.
    fn correlation(l: &Lic, keep: impl Fn(f64, f64) -> Option<[f64; 2]>) -> f64 {
        let (w, h) = (l.width as usize, l.height as usize);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for j in 0..h {
            for i in 0..w {
                let (x, y) = (i as f64 + 0.5, j as f64 + 0.5);
                let Some(d) = keep(x, y) else { continue };
                let (i2, j2) = ((x + d[0]).floor(), (y + d[1]).floor());
                if i2 < 0.0 || j2 < 0.0 || i2 >= w as f64 || j2 >= h as f64 {
                    continue;
                }
                let (k, k2) = (j * w + i, j2 as usize * w + i2 as usize);
                if l.inside[k] && l.inside[k2] {
                    a.push(f64::from(l.intensity[k]));
                    b.push(f64::from(l.intensity[k2]));
                }
            }
        }
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let cov: f64 = a.iter().zip(&b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / n;
        let va = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>() / n;
        let vb = b.iter().map(|y| (y - mb).powi(2)).sum::<f64>() / n;
        cov / (va * vb).sqrt()
    }

    #[test]
    fn rotation_field_gives_circular_streaks() {
        let m = square(8, 0.25, |x, y| [-y, x, 0.0]);
        let l = lic_mesh(&m, "U", &LicOptions { resolution: 128, kernel_length: 24.0, seed: 3 }).unwrap();
        assert_eq!((l.width, l.height), (128, 128));
        assert!(l.inside.iter().all(|&b| b), "the square covers the raster");
        assert_eq!(l.normal, [0.0, 0.0, 1.0]);
        assert_eq!(l.axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let c = 64.0;
        // pixels in an annulus, offset 3 px along the circle (tangent) or across it (radial)
        let along = correlation(&l, |x, y| {
            let (dx, dy) = (x - c, y - c);
            let r = (dx * dx + dy * dy).sqrt();
            (20.0..56.0).contains(&r).then_some([-dy / r * 3.0, dx / r * 3.0])
        });
        let across = correlation(&l, |x, y| {
            let (dx, dy) = (x - c, y - c);
            let r = (dx * dx + dy * dy).sqrt();
            (20.0..56.0).contains(&r).then_some([dx / r * 3.0, dy / r * 3.0])
        });
        assert!(along > 0.6, "correlation along the flow {along}");
        assert!(across < 0.25, "correlation across the flow {across}");
        // a uniform field streaks along x: correlation along x beats along y
        let m = square(4, 0.0, |_, _| [1.0, 0.0, 0.0]);
        let l = lic_mesh(&m, "U", &LicOptions { resolution: 96, ..Default::default() }).unwrap();
        let ax = correlation(&l, |_, _| Some([3.0, 0.0]));
        let ay = correlation(&l, |_, _| Some([0.0, 3.0]));
        assert!(ax > 0.6 && ay < 0.25, "uniform field: along x {ax}, along y {ay}");
    }

    #[test]
    fn uvs_texture_and_determinism() {
        let m = square(4, 2.0, |x, y| [-y, x, 0.3]);
        let o = LicOptions { resolution: 64, kernel_length: 12.0, seed: 9 };
        let l = lic_mesh(&m, "U", &o).unwrap();
        assert_eq!(l.mesh.name, "sq lic");
        assert_eq!(l.mesh.positions, m.positions);
        assert_eq!(l.mesh.indices, m.indices);
        let uvs = l.mesh.uvs.as_ref().unwrap();
        // u follows x and v follows y over the raster
        for (p, uv) in m.positions.iter().zip(uvs) {
            assert!((uv[0] - (p[0] + 1.0) / 2.0).abs() < 1e-6 && (uv[1] - (p[1] + 1.0) / 2.0).abs() < 1e-6);
        }
        assert_eq!(l.texture.rgba8.len(), 64 * 64 * 4);
        assert!(l.texture.srgb);
        assert!(l.texture.rgba8.as_chunks::<4>().0.iter().all(|p| p[0] == p[1] && p[1] == p[2] && p[3] == 255));
        // contrast: mean near 0.5 and a real spread
        let mean = l.intensity.iter().sum::<f32>() / l.intensity.len() as f32;
        assert!((mean - 0.5).abs() < 0.05, "mean {mean}");
        assert!(l.intensity.iter().any(|&v| v < 0.2) && l.intensity.iter().any(|&v| v > 0.8));
        let again = lic_mesh(&m, "U", &o).unwrap();
        assert_eq!(l.texture.rgba8, again.texture.rgba8, "same seed, same texture");
        let other = lic_mesh(&m, "U", &LicOptions { seed: 10, ..o }).unwrap();
        assert_ne!(l.texture.rgba8, other.texture.rgba8);
        // a non-square mesh keeps square pixels: 2 x 1 gives a 64 x 32 raster
        let mut wide = m.clone();
        for p in &mut wide.positions {
            p[1] *= 0.5;
        }
        let l = lic_mesh(&wide, "U", &o).unwrap();
        assert_eq!((l.width, l.height), (64, 32));
    }

    #[test]
    fn tilted_planes_cell_data_and_errors() {
        // a plane with normal x: u = y, v = z
        let mut m = square(2, 0.0, |x, y| [0.0, x, y]);
        for p in &mut m.positions {
            *p = [0.5, p[0], p[1]];
        }
        let l = lic_mesh(&m, "U", &LicOptions { resolution: 32, ..Default::default() }).unwrap();
        assert_eq!(l.normal.map(f64::abs), [1.0, 0.0, 0.0]);
        assert_eq!(l.axes[0], [0.0, 1.0, 0.0]);
        // cell data is constant per triangle
        let mut c = square(2, 0.0, |_, _| [0.0; 3]);
        c.scalars[0] = ScalarArray {
            name: "U".into(),
            location: ScalarLocation::Cell,
            components: 2,
            values: [1.0, 0.0].repeat(c.triangle_count()),
            units: None,
        };
        assert!(lic_mesh(&c, "U", &LicOptions { resolution: 32, ..Default::default() }).is_ok());

        let mut bent = square(2, 0.0, |x, y| [-y, x, 0.0]);
        bent.positions[4][2] = 0.5;
        assert!(lic_mesh(&bent, "U", &LicOptions::default()).unwrap_err().contains("planar"));
        let m = square(2, 0.0, |x, y| [-y, x, 0.0]);
        assert!(lic_mesh(&m, "nope", &LicOptions::default()).unwrap_err().contains("no array"));
        assert!(lic_mesh(&m, "U", &LicOptions { resolution: 8, ..Default::default() }).is_err());
        assert!(lic_mesh(&m, "U", &LicOptions { kernel_length: 0.0, ..Default::default() }).is_err());
        let lines =
            MeshData { name: "l".into(), positions: vec![[0.0; 3]; 2], lines: vec![0, 1], ..Default::default() };
        assert!(lic_mesh(&lines, "U", &LicOptions::default()).unwrap_err().contains("no triangles"));
    }
}
