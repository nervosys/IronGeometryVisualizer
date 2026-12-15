//! Per-patch report: area, centroid and area-weighted statistics of fields over surface meshes treated as patches
//! (inlet, outlet, wall and so on).
//!
//! Integration is exact per triangle for linearly interpolated point data: the integral of the field over a
//! triangle is the mean of its three vertex values times its area. Cell data is constant on each triangle. So:
//!
//! - `area` is the sum of triangle areas, and `centroid` is the area-weighted mean of triangle centroids;
//! - a scalar field has the area-weighted `mean` (integral over area), and `min` and `max` over the vertex values of
//!   the triangles (point data) or the triangle values (cell data);
//! - a 3-component field has the area-weighted `mean_vector`; its `mean`, `min` and `max` are of the magnitude (the
//!   magnitude is not linear, so for point data the mean uses the mean of the three vertex magnitudes, which is exact
//!   only for a constant field);
//! - a vector field also has the flux, the integral of `U . n` over the patch with `n` the unit triangle normal as
//!   wound (counter-clockwise seen from the normal's side). For point data that is exact. Reverse the winding and the
//!   flux changes sign.
//!
//! Positions are summed in `f64`. Triangles with an out-of-range index or zero area are skipped. A patch of zero
//! area has NaN means and centroid. Several meshes can make up one patch (for example a face split by material);
//! each must carry every requested field.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};

/// Statistics of one field over a patch.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldReport {
    pub name: String,
    pub location: ScalarLocation,
    pub components: u32,
    /// Area-weighted mean of a scalar, or of the magnitude of a vector.
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    /// Area-weighted mean of each component (3-component fields only).
    pub mean_vector: Option<[f64; 3]>,
    /// Integral of `U . n` over the patch (3-component fields only).
    pub flux: Option<f64>,
}

/// One patch.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchReport {
    pub name: String,
    /// How many meshes make up the patch.
    pub meshes: usize,
    pub triangles: usize,
    pub area: f64,
    /// Area-weighted centroid in the mesh's coordinates (origin included).
    pub centroid: [f64; 3],
    pub fields: Vec<FieldReport>,
}

fn field_of<'a>(m: &'a MeshData, name: &str) -> Result<&'a ScalarArray, String> {
    let mut found: Option<&ScalarArray> = None;
    for a in m.scalars.iter().filter(|a| a.name == name) {
        // A name that exists at both locations reports the point array.
        if found.is_none() || a.location == ScalarLocation::Point {
            found = Some(a);
        }
    }
    let a = found.ok_or_else(|| format!("mesh '{}' has no array named '{name}'", m.name))?;
    let comps = a.components.max(1) as usize;
    if comps != 1 && comps != 3 {
        return Err(format!("array '{name}' has {comps} components; only scalars and 3-vectors can be reported"));
    }
    let n = match a.location {
        ScalarLocation::Point => m.positions.len(),
        ScalarLocation::Cell => m.indices.len() / 3,
    };
    if a.values.len() != n * comps {
        return Err(format!(
            "array '{name}' of mesh '{}' has {} values, expected {}",
            m.name,
            a.values.len(),
            n * comps
        ));
    }
    Ok(a)
}

#[derive(Clone, Copy)]
struct Acc {
    sum: f64,
    min: f64,
    max: f64,
    vsum: [f64; 3],
    flux: f64,
}

impl Acc {
    const NEW: Acc = Acc { sum: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, vsum: [0.0; 3], flux: 0.0 };
    fn see(&mut self, v: f64) {
        self.min = self.min.min(v);
        self.max = self.max.max(v);
    }
}

/// Report the patch made of `meshes` (all treated as surface triangles), for the named `fields`.
pub fn patch_report(name: &str, meshes: &[&MeshData], fields: &[String]) -> Result<PatchReport, String> {
    let mut accs = vec![Acc::NEW; fields.len()];
    let mut area = 0.0f64;
    let mut moment = [0.0f64; 3];
    let mut triangles = 0usize;
    let mut meta: Vec<Option<(ScalarLocation, u32)>> = vec![None; fields.len()];

    for m in meshes {
        let arrays: Vec<&ScalarArray> = fields.iter().map(|f| field_of(m, f)).collect::<Result<_, _>>()?;
        for (k, a) in arrays.iter().enumerate() {
            if meta[k].is_none() {
                meta[k] = Some((a.location, a.components.max(1)));
            } else if meta[k].map(|x| x.1) != Some(a.components.max(1)) {
                return Err(format!(
                    "array '{}' has different component counts across the meshes of patch '{name}'",
                    fields[k]
                ));
            }
        }
        let pos = |i: u32| {
            let p = m.positions[i as usize];
            [m.origin[0] + f64::from(p[0]), m.origin[1] + f64::from(p[1]), m.origin[2] + f64::from(p[2])]
        };
        for (ti, t) in m.indices.as_chunks::<3>().0.iter().enumerate() {
            if t.iter().any(|&i| i as usize >= m.positions.len()) {
                continue;
            }
            let (a, b, c) = (pos(t[0]), pos(t[1]), pos(t[2]));
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            // Twice the area vector: its length is 2A and it points along the wound normal.
            let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            let area_t = 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
            if area_t == 0.0 || !area_t.is_finite() {
                continue;
            }
            triangles += 1;
            area += area_t;
            for k in 0..3 {
                moment[k] += area_t * (a[k] + b[k] + c[k]) / 3.0;
            }
            for (k, arr) in arrays.iter().enumerate() {
                let acc = &mut accs[k];
                let comps = arr.components.max(1) as usize;
                // The value at each of the triangle's three vertices (cell data: the same value three times).
                let at = |corner: usize| -> &[f32] {
                    let tuple = if arr.location == ScalarLocation::Point { t[corner] as usize } else { ti };
                    &arr.values[tuple * comps..(tuple + 1) * comps]
                };
                if comps == 1 {
                    let vs = [f64::from(at(0)[0]), f64::from(at(1)[0]), f64::from(at(2)[0])];
                    let mean = (vs[0] + vs[1] + vs[2]) / 3.0;
                    acc.sum += mean * area_t;
                    vs.iter().for_each(|v| acc.see(*v));
                } else {
                    let mut mean = [0.0f64; 3];
                    let mut mag = 0.0;
                    for corner in 0..3 {
                        let v = at(corner);
                        let v = [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
                        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                        acc.see(l);
                        mag += l / 3.0;
                        for c in 0..3 {
                            mean[c] += v[c] / 3.0;
                        }
                    }
                    acc.sum += mag * area_t;
                    for c in 0..3 {
                        acc.vsum[c] += mean[c] * area_t;
                    }
                    // U_mean . (2A n) / 2 = U_mean . n A
                    acc.flux += 0.5 * (mean[0] * cr[0] + mean[1] * cr[1] + mean[2] * cr[2]);
                }
            }
        }
    }

    let centroid = if area > 0.0 { moment.map(|v| v / area) } else { [f64::NAN; 3] };
    let mut out = Vec::with_capacity(fields.len());
    for (k, f) in fields.iter().enumerate() {
        let acc = accs[k];
        let (location, components) = meta[k].unwrap_or((ScalarLocation::Point, 1));
        let w = |v: f64| if area > 0.0 { v / area } else { f64::NAN };
        out.push(FieldReport {
            name: f.clone(),
            location,
            components,
            mean: w(acc.sum),
            min: if acc.min.is_finite() { acc.min } else { f64::NAN },
            max: if acc.max.is_finite() { acc.max } else { f64::NAN },
            mean_vector: (components == 3).then(|| acc.vsum.map(w)),
            flux: (components == 3).then_some(acc.flux),
        });
    }
    Ok(PatchReport { name: name.to_string(), meshes: meshes.len(), triangles, area, centroid, fields: out })
}

/// `from.mean - to.mean` for every field both reports have (for a pressure drop: from inlet to outlet).
pub fn mean_difference(from: &PatchReport, to: &PatchReport) -> Vec<(String, f64)> {
    from.fields
        .iter()
        .filter_map(|a| to.fields.iter().find(|b| b.name == a.name).map(|b| (a.name.clone(), a.mean - b.mean)))
        .collect()
}

#[cfg(test)]
#[path = "report_tests.rs"]
mod tests;
