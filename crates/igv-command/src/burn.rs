//! `burn`: set the gaussian splats around a point on fire. They burn down to embers and come back
//! (`shaders/splat_burn.wgsl` in igv-render-wgpu draws it).

use crate::{CommandError, Session, vec3_param};
use glam::{DMat3, DQuat, DVec3};
use igv_scene::{Burn, Geometry, Scene, SplatData};
use serde_json::{Value, json};

/// Where the splats along a ray become half opaque, as a distance along it in units of `dir`.
fn splat_depth(scene: &Scene, origin: DVec3, dir: DVec3) -> Option<f64> {
    let mut met: Vec<(f64, f64)> = Vec::new();
    for inst in scene.instances.iter().filter(|i| i.visible) {
        let Geometry::Splats(si) = inst.geometry else { continue };
        let Some(sd) = scene.splats.get(si) else { continue };
        let m = inst.matrix();
        if m.determinant().abs() < 1e-300 {
            continue;
        }
        let inv = m.inverse();
        meet(sd, inv.transform_point3(origin) - DVec3::from(sd.origin), inv.transform_vector3(dir), &mut met);
    }
    met.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut open = 1.0;
    met.iter().find_map(|&(t, alpha)| {
        open *= 1.0 - alpha;
        (open <= 0.5).then_some(t)
    })
}

/// Add the (distance, opacity) of the splats that the ray passes within three standard deviations.
fn meet(sd: &SplatData, o: DVec3, d: DVec3, met: &mut Vec<(f64, f64)>) {
    let dd = d.length_squared();
    for (i, p) in sd.positions.iter().enumerate() {
        let (Some(s), Some(r), Some(&a)) = (sd.scales.get(i), sd.rotations.get(i), sd.opacities.get(i)) else { return };
        let to = DVec3::from(p.map(f64::from)) - o;
        let along = to.dot(d) / dd;
        let reach = 3.0 * f64::from(s[0].max(s[1]).max(s[2]));
        if along <= 0.0 || (to - d * along).length_squared() > reach * reach {
            continue;
        }
        // In the splat's own axes, in standard deviations.
        let [w, x, y, z] = r.map(f64::from);
        let turn = DMat3::from_quat(DQuat::from_xyzw(x, y, z, w).normalize()).transpose();
        let s = DVec3::from(s.map(|v| f64::from(v).max(1e-9)));
        let (lo, ld) = (turn * -to / s, turn * d / s);
        let t = -lo.dot(ld) / ld.length_squared();
        let off = (lo + ld * t).length_squared();
        if t > 0.0 && off < 9.0 {
            met.push((t, (f64::from(a) * (-0.5 * off).exp()).clamp(0.0, 0.99)));
        }
    }
}

/// How far a fire spreads when nothing is said: half the size of the scan without its outermost splats.
fn default_reach(scene: &Scene) -> f64 {
    let mut at: [Vec<f64>; 3] = Default::default();
    for inst in &scene.instances {
        let Geometry::Splats(si) = inst.geometry else { continue };
        let Some(sd) = scene.splats.get(si) else { continue };
        let m = inst.matrix();
        for p in sd.positions.iter().step_by((sd.len() / 4096).max(1)) {
            let p = m.transform_point3(DVec3::from(sd.origin) + DVec3::from(p.map(f64::from)));
            for (list, v) in at.iter_mut().zip(p.to_array()) {
                list.push(v);
            }
        }
    }
    let span = at.map(|mut v| {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n == 0 { 0.0 } else { v[(n * 9 / 10).min(n - 1)] - v[n / 10] }
    });
    let r = 0.5 * DVec3::from(span).length();
    if r > 0.0 { r } else { 1.0 }
}

impl Session {
    pub(crate) fn burn(&mut self, p: &Value) -> Result<Value, CommandError> {
        if self.scene.splats.is_empty() {
            return Err(CommandError::new("unsupported", "only gaussian splats burn, and the scene has none"));
        }
        let at = match (vec3_param(p, "at")?, p.get("u").and_then(Value::as_f64), p.get("v").and_then(Value::as_f64)) {
            (Some(at), None, None) => at,
            (None, Some(u), Some(v)) => {
                let (o, d) = self.camera.ray(u, v, self.aspect());
                match splat_depth(&self.scene, o, d) {
                    Some(t) => (o + d * t).to_array(),
                    None => return Ok(json!({"hit": false})),
                }
            }
            _ => return Err(CommandError::params("give either u and v, or at")),
        };
        let number = |name: &str| match p.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v
                .as_f64()
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(Some)
                .ok_or_else(|| CommandError::params(format!("{name} must be a number of 0 or more"))),
        };
        let reach = number("reach")?.filter(|r| *r > 0.0).unwrap_or_else(|| default_reach(&self.scene));
        let age = number("age")?.unwrap_or(0.0);
        // The camera of a walk knows which way is up in its scan better than the file's axes do.
        let up = match self.options.camera_index {
            Some(_) => self.camera.up,
            None => self.options.up.vector(),
        };
        let burns = &mut self.options.burns;
        burns.push(Burn { at, up, reach: reach as f32, age: age as f32 });
        let extra = burns.len().saturating_sub(Burn::MAX);
        burns.drain(..extra);
        Ok(json!({"hit": true, "at": at, "reach": reach}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_stop_where_splats_are_half_opaque() {
        let mut s = Scene::new("s");
        s.add_splats(SplatData {
            // A faint one in front, a flat solid one, and one behind; another is off the ray.
            positions: vec![[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0], [5.0, 0.0, 1.5]],
            scales: vec![[0.1; 3], [0.5, 0.5, 0.001], [0.1; 3], [0.1; 3]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0]; 4],
            opacities: vec![0.1, 0.95, 0.95, 0.95],
            colors: vec![[1.0; 3]; 4],
            ..Default::default()
        });
        let t = splat_depth(&s, DVec3::ZERO, DVec3::Z).unwrap();
        assert!((t - 2.0).abs() < 1e-6, "{t}");
        assert_eq!(splat_depth(&s, DVec3::ZERO, DVec3::NEG_Z), None);
        assert_eq!(splat_depth(&s, DVec3::ZERO, DVec3::Y), None);
        assert!(default_reach(&s) > 0.5);
    }
}
