//! Neural radiance fields of the hash-grid kind (Müller et al., "Instant Neural Graphics Primitives", 2022): a position
//! picks trained features from grids of rising resolution, a small network turns them into a density and 15 more
//! numbers, and a second network turns those and the view direction into a colour.

use crate::Aabb;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Cells along each edge of an occupancy grid.
pub const OCCUPANCY_RES: u32 = 128;
/// Words of one occupancy grid, a bit per cell.
pub const OCCUPANCY_WORDS: usize = (OCCUPANCY_RES * OCCUPANCY_RES * OCCUPANCY_RES / 32) as usize;
/// Numbers the density network puts out; the first is the logarithm of the density.
pub const FEATURES: usize = 16;

/// One resolution of the feature grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FieldLevel {
    /// Cells along the unit cube.
    pub scale: f32,
    /// First entry in [`RadianceField::grid`], and how many there are.
    pub offset: u32,
    pub len: u32,
    /// Vertices along each edge when every vertex has its own entry; 0 when entries are found by hash.
    pub dense: u32,
}

/// A fully connected layer without bias; `weights` holds one row per output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub inputs: u32,
    pub outputs: u32,
    pub weights: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadianceField {
    pub name: String,
    pub levels: Vec<FieldLevel>,
    /// Numbers per grid entry: 2, 4 or 8.
    pub width: u32,
    /// Half-float bits, `width` per entry.
    pub grid: Vec<u16>,
    /// ReLU between layers, none after the last.
    pub density: Vec<Layer>,
    pub color: Vec<Layer>,
    /// The cube the grid spans.
    pub min: [f32; 3],
    pub size: f32,
    /// Where there is anything to draw.
    pub clip: Aabb,
    /// Occupancy grids around (0.5, 0.5, 0.5), the first of size 1 and each twice the one before. Bit `x + 128 (y + 128 z)`.
    pub occupancy: Vec<u32>,
    /// Growth of the sampling step with distance; 0 keeps it fixed.
    pub cone: f32,
    /// Colours are exponentials (high dynamic range) instead of logistic values.
    pub hdr: bool,
    /// What a camera should frame: the part that was photographed.
    pub focus: Aabb,
}

/// The value of half-float bits.
pub fn half_to_f32(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => return f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if h >> 15 == 1 { -v } else { v }
}

/// The first four bands of the real spherical harmonics, with the Condon-Shortley phase.
fn harmonics(d: Vec3) -> [f32; 16] {
    let (x, y, z) = (d.x, d.y, d.z);
    let (a, b, c, e, f) = (0.488_602_5, 1.092_548_4, 0.590_043_6, 1.445_305_7, 0.457_045_8);
    [
        0.282_094_8,
        -a * y,
        a * z,
        -a * x,
        b * x * y,
        -b * y * z,
        0.946_174_7 * z * z - 0.315_391_57,
        -b * x * z,
        0.5 * b * (x * x - y * y),
        c * y * (y * y - 3.0 * x * x),
        2.0 * e * x * y * z,
        f * y * (1.0 - 5.0 * z * z),
        0.373_176_34 * z * (5.0 * z * z - 3.0),
        f * x * (1.0 - 5.0 * z * z),
        e * z * (x * x - y * y),
        c * x * (3.0 * y * y - x * x),
    ]
}

fn run(layers: &[Layer], mut x: Vec<f32>) -> Vec<f32> {
    for (i, l) in layers.iter().enumerate() {
        let rows = l.weights.chunks_exact(l.inputs as usize);
        x = rows.map(|r| r.iter().zip(&x).map(|(w, v)| w * v).sum::<f32>()).collect();
        if i + 1 < layers.len() {
            x.iter_mut().for_each(|v| *v = v.max(0.0));
        }
    }
    x
}

impl RadianceField {
    /// Occupancy grids after the first.
    pub fn cascades(&self) -> u32 {
        (self.occupancy.len() / OCCUPANCY_WORDS).saturating_sub(1) as u32
    }

    pub fn bytes(&self) -> usize {
        self.grid.len() * 2 + self.occupancy.len() * 4
    }

    /// Density per unit length and the colour seen looking along `dir` (unit length). The reference for the shader.
    pub fn sample(&self, p: Vec3, dir: Vec3) -> (f32, [f32; 3]) {
        let p = (p - Vec3::from(self.min)) / self.size;
        let w = self.width as usize;
        let mut x = vec![0.0; self.density[0].inputs as usize];
        for (l, out) in self.levels.iter().zip(x.chunks_exact_mut(w)) {
            let q = p * l.scale + 0.5;
            let (cell, f) = (q.floor().as_ivec3().as_uvec3(), q - q.floor());
            for corner in 0..8u32 {
                let o = glam::UVec3::new(corner & 1, corner >> 1 & 1, corner >> 2);
                let (c, o) = (cell.wrapping_add(o), o.as_vec3());
                let k = (Vec3::ONE - f) * (Vec3::ONE - o) + f * o;
                let i = if l.dense > 0 {
                    c.x.wrapping_add(l.dense.wrapping_mul(c.y.wrapping_add(l.dense.wrapping_mul(c.z))))
                } else {
                    c.x ^ c.y.wrapping_mul(2_654_435_761) ^ c.z.wrapping_mul(805_459_861)
                };
                let at = (l.offset + i % l.len) as usize * w;
                for (v, h) in out.iter_mut().zip(&self.grid[at..at + w]) {
                    *v += k.element_product() * half_to_f32(*h);
                }
            }
        }
        let mut features = run(&self.density, x);
        let density = features[0].exp();
        features.extend(harmonics(dir));
        let c = run(&self.color, features);
        let light = |v: f32| if self.hdr { v.clamp(-10.0, 10.0).exp() } else { 1.0 / (1.0 + (-v).exp()) };
        (density, [light(c[0]), light(c[1]), light(c[2])])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_convert() {
        for (h, v) in [(0x3c00, 1.0), (0xc000, -2.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0, 0.0)] {
            assert_eq!(half_to_f32(h), v);
        }
    }

    #[test]
    fn harmonics_are_orthonormal() {
        // Over a fine even spread of directions, the products average to 1 / 4 pi on the diagonal and 0 elsewhere.
        let n = 20_000;
        let mut m = [[0.0f64; 16]; 16];
        for i in 0..n {
            let z = 1.0 - (2.0 * i as f32 + 1.0) / n as f32;
            let (s, c) = (i as f32 * 2.399_963_2).sin_cos();
            let r = (1.0 - z * z).sqrt();
            let y = harmonics(Vec3::new(r * c, r * s, z));
            for (row, a) in m.iter_mut().zip(y) {
                for (sum, b) in row.iter_mut().zip(y) {
                    *sum += f64::from(a * b) * 4.0 * std::f64::consts::PI / f64::from(n);
                }
            }
        }
        for (i, row) in m.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                assert!((v - f64::from(u8::from(i == j))).abs() < 0.01, "{i} {j}: {v}");
            }
        }
    }
}
