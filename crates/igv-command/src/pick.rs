//! CPU ray picking against scene meshes (Möller–Trumbore, f64, per-instance bounds rejection).

use glam::DVec3;
use igv_scene::{Geometry, Scene};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct PickHit {
    pub hit: bool,
    pub instance: usize,
    pub name: String,
    pub source_id: u64,
    pub triangle: usize,
    pub distance: f64,
    pub position: [f64; 3],
    pub normal: [f64; 3],
}

fn ray_box(o: DVec3, inv: DVec3, min: DVec3, max: DVec3) -> Option<f64> {
    let t1 = (min - o) * inv;
    let t2 = (max - o) * inv;
    let tmin = t1.min(t2).max_element();
    let tmax = t1.max(t2).min_element();
    (tmax >= tmin.max(0.0)).then_some(tmin.max(0.0))
}

/// Nearest visible mesh hit along the ray `origin + t * dir` (world space).
pub fn pick(scene: &Scene, origin: DVec3, dir: DVec3) -> Option<PickHit> {
    let mut best: Option<PickHit> = None;
    for (ii, inst) in scene.instances.iter().enumerate() {
        let Geometry::Mesh(mi) = inst.geometry else { continue };
        if !inst.visible {
            continue;
        }
        let Some(mesh) = scene.meshes.get(mi) else { continue };
        let m = inst.matrix();
        let Some(inv_m) = (m.determinant().abs() > 1e-300).then(|| m.inverse()) else { continue };
        // Ray into the instance's local space (relative to the mesh origin).
        let lo = inv_m.transform_point3(origin) - DVec3::from(mesh.origin);
        let ld = inv_m.transform_vector3(dir);
        let b = mesh.bounds();
        let org = DVec3::from(mesh.origin);
        let inv = DVec3::ONE / ld;
        let best_t = best.as_ref().map_or(f64::INFINITY, |h| h.distance);
        if ray_box(lo + org, inv, DVec3::from(b.min), DVec3::from(b.max)).is_none_or(|t| t > best_t) {
            continue;
        }
        let p = |i: u32| DVec3::from(mesh.positions[i as usize].map(f64::from));
        for (ti, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            if t.iter().any(|&i| i as usize >= mesh.positions.len()) {
                continue;
            }
            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
            let e1 = b - a;
            let e2 = c - a;
            let pv = ld.cross(e2);
            let det = e1.dot(pv);
            if det.abs() < 1e-18 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tv = lo - a;
            let u = tv.dot(pv) * inv_det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let qv = tv.cross(e1);
            let v = ld.dot(qv) * inv_det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let tl = e2.dot(qv) * inv_det;
            if tl <= 0.0 {
                continue;
            }
            let local_hit = lo + ld * tl + org;
            let world = m.transform_point3(local_hit);
            let dist = (world - origin).length();
            if best.as_ref().is_none_or(|h| dist < h.distance) {
                let n = inv_m.transpose().transform_vector3(e1.cross(e2)).normalize_or_zero();
                best = Some(PickHit {
                    hit: true,
                    instance: ii,
                    name: inst.name.clone(),
                    source_id: inst.source_id,
                    triangle: ti,
                    distance: dist,
                    position: world.to_array(),
                    normal: n.to_array(),
                });
            }
        }
    }
    best
}
