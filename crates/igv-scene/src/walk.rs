//! A camera walk: waypoints and things to look at, turned into an animated [`SceneCamera`].
//!
//! The walk follows a smooth curve through the waypoints at an even speed, easing in and out of its stops. The view
//! leads a little along the path, turns to each `looks` target in its time, and moves with the steps of someone
//! walking. It becomes an ordinary animation clip, so the timeline, seeking and frame export work as for any other.

use glam::{DMat3, DQuat, DVec3};
use serde::Deserialize;

use crate::{AnimationChannel, AnimationClip, ChannelPath, Interpolation, Scene, SceneCamera, SceneNode};

/// Keyframes per second: enough for the steps to stay smooth between them.
const RATE: f64 = 60.0;

/// A walk as written in a JSON file. Lengths are in scene units, times in seconds.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Walk {
    /// Where the eye passes, in order; at least two.
    pub waypoints: Vec<[f64; 3]>,
    /// Things to look at on the way.
    #[serde(default)]
    pub looks: Vec<Look>,
    /// Units per second.
    #[serde(default = "Walk::default_speed")]
    pub speed: f64,
    /// Which way is up; the scene's up axis when absent.
    #[serde(default)]
    pub up: Option<[f64; 3]>,
    /// Vertical field of view in degrees.
    #[serde(default = "Walk::default_fov")]
    pub fov: f64,
    /// Seconds to stand still before and after.
    #[serde(default)]
    pub hold: [f64; 2],
    /// Strength of the movement of steps: 1 for a person in a scene measured in metres, 0 for a gliding camera.
    #[serde(default)]
    pub steps: f64,
}

/// Turn to `target` at `time`, hold it for `hold` seconds, and turn back. A turn takes `turn` seconds.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Look {
    pub time: f64,
    pub target: [f64; 3],
    #[serde(default = "Look::default_hold")]
    pub hold: f64,
    #[serde(default = "Look::default_turn")]
    pub turn: f64,
}

impl Look {
    fn default_hold() -> f64 {
        1.0
    }

    fn default_turn() -> f64 {
        0.9
    }

    /// How far the view has turned to the target, 0 to 1.
    fn weight(&self, t: f64) -> f64 {
        ease((t - self.time) / self.turn) * (1.0 - ease((t - self.time - self.turn - self.hold) / self.turn))
    }
}

/// 0 to 1 with no jump in speed or acceleration at either end.
fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// A curve through points, by distance along it.
struct Curve {
    /// (distance from the start, position), closely spaced.
    points: Vec<(f64, DVec3)>,
}

impl Curve {
    /// Centripetal Catmull-Rom, which neither overshoots nor loops at uneven spacing.
    fn new(way: &[DVec3]) -> Self {
        let n = way.len();
        let at = |i: isize| match i {
            -1 => way[0] * 2.0 - way[1],
            i if i as usize >= n => way[n - 1] * 2.0 - way[n - 2],
            i => way[i as usize],
        };
        let mut points = vec![(0.0, way[0])];
        for i in 0..n as isize - 1 {
            let p = [at(i - 1), at(i), at(i + 1), at(i + 2)];
            let mut k = [0.0; 4];
            for j in 1..4 {
                k[j] = k[j - 1] + p[j].distance(p[j - 1]).sqrt().max(1e-9);
            }
            for step in 1..=64 {
                let t = k[1] + (k[2] - k[1]) * f64::from(step) / 64.0;
                let mix = |a: DVec3, b: DVec3, ka: f64, kb: f64| a.lerp(b, (t - ka) / (kb - ka));
                let a = [0, 1, 2].map(|j| mix(p[j], p[j + 1], k[j], k[j + 1]));
                let b = [mix(a[0], a[1], k[0], k[2]), mix(a[1], a[2], k[1], k[3])];
                let here = mix(b[0], b[1], k[1], k[2]);
                let (d, last) = points[points.len() - 1];
                points.push((d + here.distance(last), here));
            }
        }
        Self { points }
    }

    fn length(&self) -> f64 {
        self.points[self.points.len() - 1].0
    }

    /// The position at a distance; beyond the end the curve goes straight on.
    fn at(&self, d: f64) -> DVec3 {
        let i = self.points.partition_point(|p| p.0 <= d).clamp(1, self.points.len() - 1);
        let (a, b) = (self.points[i - 1], self.points[i]);
        a.1 + (b.1 - a.1) * ((d - a.0) / (b.0 - a.0).max(1e-12))
    }
}

impl Walk {
    fn default_speed() -> f64 {
        1.2
    }

    fn default_fov() -> f64 {
        50.0
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let w: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        w.check()?;
        Ok(w)
    }

    fn check(&self) -> Result<(), String> {
        let fine = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if self.waypoints.len() < 2 || !self.waypoints.iter().all(|p| fine(p)) {
            return Err("waypoints: at least two points are needed".into());
        }
        if self.waypoints.windows(2).any(|w| DVec3::from(w[0]).distance(w[1].into()) < 1e-9) {
            return Err("waypoints: two points in a row are the same".into());
        }
        if !(self.speed.is_finite() && self.speed > 0.0) {
            return Err("speed must be positive".into());
        }
        if !(1.0..=179.0).contains(&self.fov) {
            return Err("fov must be between 1 and 179 degrees".into());
        }
        if !fine(&self.hold) || self.hold.iter().any(|h| *h < 0.0) || !(self.steps.is_finite() && self.steps >= 0.0) {
            return Err("hold and steps must not be negative".into());
        }
        if self.up.is_some_and(|u| !fine(&u) || DVec3::from(u).length() < 1e-9) {
            return Err("up must not be zero".into());
        }
        if self
            .looks
            .iter()
            .any(|l| !fine(&l.target) || !fine(&[l.time, l.hold, l.turn]) || l.hold < 0.0 || l.turn <= 0.0)
        {
            return Err("looks: each needs a time, a target, a hold of 0 or more and a turn above 0".into());
        }
        // An hour at 60 keyframes a second.
        let length: f64 = self.waypoints.windows(2).map(|w| DVec3::from(w[0]).distance(w[1].into())).sum();
        if length / self.speed + self.hold[0] + self.hold[1] > 3600.0 {
            return Err("the walk takes more than an hour".into());
        }
        Ok(())
    }

    /// Add the walk to `scene` as a camera and an animation clip. Returns their indices.
    pub fn add_to(&self, scene: &mut Scene, scene_up: [f64; 3]) -> Result<(usize, usize), String> {
        self.check()?;
        let up = DVec3::from(self.up.unwrap_or(scene_up)).normalize();
        let way: Vec<DVec3> = self.waypoints.iter().map(|p| DVec3::from(*p)).collect();
        let curve = Curve::new(&way);
        // Reaching full speed takes a second; easing covers half the distance an even pace would.
        let cruise = curve.length() / self.speed;
        let ramp = cruise.min(1.0);
        let walking = cruise + ramp;
        let total = self.hold[0] + walking + self.hold[1];
        // Integral of `ease`, for the distance covered while it runs.
        let eased = |x: f64| x.powi(4) * (x * (x - 3.0) + 2.5);
        let travel = |t: f64| {
            let t = (t - self.hold[0]).clamp(0.0, walking);
            let end = walking - t;
            let covered = if t < ramp {
                ramp * eased(t / ramp)
            } else if end < ramp {
                cruise - ramp * eased(end / ramp)
            } else {
                t - ramp * 0.5
            };
            // (distance, share of full speed)
            (covered * self.speed, ease(t / ramp) * ease(end / ramp))
        };

        let count = (total * RATE).ceil() as usize + 1;
        let (mut times, mut moves, mut turns) = (Vec::new(), Vec::new(), Vec::<f64>::new());
        let mut last: Option<(DQuat, DVec3)> = None;
        for k in 0..count {
            let t = (k as f64 / RATE).min(total);
            let (d, pace) = travel(t);
            let eye = curve.at(d);
            // Look where the path will be two seconds on, over the whole stretch rather than at one point of it.
            let ahead: DVec3 = (1..=4).map(|i| curve.at(d + self.speed * 0.5 * f64::from(i)) - eye).sum();
            let mut forward = ahead.try_normalize().or(last.map(|l| l.1)).unwrap_or(DVec3::X);
            for l in &self.looks {
                let w = l.weight(t);
                if let Some(to) = (DVec3::from(l.target) - eye).try_normalize().filter(|_| w > 0.0) {
                    forward = DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(forward, to), w) * forward;
                }
            }
            let right = forward.cross(up).try_normalize().or(last.map(|l| l.0 * DVec3::X));
            let right = right.unwrap_or_else(|| up.any_orthonormal_vector());
            let q = DQuat::from_mat3(&DMat3::from_cols(right, right.cross(forward), -forward)).normalize();
            // Steps: the head rises twice a stride and sways once, both in time with the distance walked. A step of
            // 0.7 m is usual at walking speed.
            let stride = d / 1.4 * std::f64::consts::TAU;
            let s = self.steps * pace;
            let level = right.cross(up).normalize_or_zero();
            let across = up.cross(level).normalize_or_zero();
            let shift = up * (0.018 * (2.0 * stride).cos()) + across * (0.014 * stride.sin());
            let sway = DQuat::from_euler(
                glam::EulerRot::XYZ,
                0.0035 * s * (2.0 * stride + 0.6).sin(),
                0.004 * s * (stride + 0.4).sin(),
                0.004 * s * (stride - 0.2).sin(),
            );
            let mut q = q * sway;
            // Stay on one side of the double cover, or interpolation would take the long way round.
            if last.is_some_and(|l| l.0.dot(q) < 0.0) {
                q = -q;
            }
            last = Some((q, forward));
            times.push(t);
            moves.extend((eye + shift * s).to_array());
            turns.extend(q.to_array());
        }

        let (camera, node, clip) = (scene.cameras.len(), scene.nodes.len(), scene.animations.len());
        scene.nodes.push(SceneNode { name: "walk".into(), camera: Some(camera), ..Default::default() });
        scene.cameras.push(SceneCamera {
            name: "walk".into(),
            node: Some(node),
            orthographic: false,
            fov_y_deg: self.fov,
            ortho_height: 1.0,
            znear: 0.01,
            zfar: None,
            world_transform: glam::DMat4::IDENTITY.to_cols_array(),
        });
        let track = |path, values| AnimationChannel {
            node,
            path,
            interpolation: Interpolation::Linear,
            times: times.clone(),
            values,
        };
        scene.animations.push(AnimationClip {
            name: "walk".into(),
            channels: vec![track(ChannelPath::Translation, moves), track(ChannelPath::Rotation, turns)],
            duration: total,
        });
        Ok((camera, clip))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(scene: &mut Scene, clip: usize, camera: usize, t: f64) -> (DVec3, DVec3, DVec3) {
        scene.evaluate_animation(&[clip], t);
        let m = glam::DMat4::from_cols_array(&scene.cameras[camera].world_transform);
        (m.w_axis.truncate(), -m.z_axis.truncate(), m.y_axis.truncate())
    }

    #[test]
    fn walk_follows_its_route_and_looks_where_told() {
        let w = Walk::from_json(
            r#"{"waypoints": [[0,0,0],[4,0,0],[8,0,3]], "speed": 1.0, "hold": [1, 2],
                "looks": [{"time": 3, "target": [2, 0, -50], "hold": 1, "turn": 0.5}]}"#,
        )
        .unwrap();
        let mut s = Scene::new("s");
        let before = s.revision;
        let (cam, clip) = w.add_to(&mut s, [0.0, 1.0, 0.0]).unwrap();
        let end = s.animations[clip].duration;
        // Nine units and a bit at one a second, a second lost to starting and stopping, and the holds.
        assert!((13.0..13.3).contains(&end), "{end}");
        let (p, f, u) = pose(&mut s, clip, cam, 0.5);
        assert!(p.length() < 1e-9 && f.x > 0.98 && u.y > 0.99, "{p} {f} {u}");
        // At full speed after the hold and the start: a unit a second.
        let (a, b) = (pose(&mut s, clip, cam, 3.0).0, pose(&mut s, clip, cam, 4.0).0);
        assert!(((b - a).length() - 1.0).abs() < 0.01, "{a} {b}");
        assert!(pose(&mut s, clip, cam, 4.0).1.z < -0.99, "looks at the target");
        assert!(pose(&mut s, clip, cam, 6.0).1.z > -0.1, "and back at the path");
        assert!((pose(&mut s, clip, cam, end).0 - DVec3::new(8.0, 0.0, 3.0)).length() < 1e-6);
        // Passes through the middle waypoint, and never jumps.
        let mut near = f64::MAX;
        let mut last = pose(&mut s, clip, cam, 0.0);
        for k in 1..(end * 50.0) as usize {
            let now = pose(&mut s, clip, cam, k as f64 / 50.0);
            near = near.min(now.0.distance(DVec3::new(4.0, 0.0, 0.0)));
            assert!(now.0.distance(last.0) < 0.022 && now.1.distance(last.1) < 0.2, "jump at {k}");
            last = now;
        }
        assert!(near < 0.02, "{near}");
        // Moving only the camera leaves the scene as it was, so nothing is uploaded again.
        assert_eq!(s.revision, before);
    }

    #[test]
    fn steps_move_the_eye_only_while_walking() {
        let walk = |steps: f64| {
            let json =
                format!(r#"{{"waypoints": [[0,0,0],[10,0,0]], "up": [0,-1,0], "hold": [1,1], "steps": {steps}}}"#);
            let mut s = Scene::new("s");
            let (cam, clip) = Walk::from_json(&json).unwrap().add_to(&mut s, [0.0, 0.0, 1.0]).unwrap();
            let height = |s: &mut Scene, t| pose(s, clip, cam, t).0.y;
            let still = height(&mut s, 0.9);
            let range = (0..100).map(|k| height(&mut s, 3.0 + f64::from(k) * 0.02).abs()).fold(0.0, f64::max);
            (still, range)
        };
        assert_eq!(walk(0.0), (0.0, 0.0));
        let (still, range) = walk(1.0);
        assert!(still.abs() < 1e-9 && (0.017..0.019).contains(&range), "{still} {range}");
    }

    #[test]
    fn bad_walks_are_refused() {
        for (json, why) in [
            (r#"{"waypoints": [[0,0,0]]}"#, "two"),
            (r#"{"waypoints": [[0,0,0],[0,0,0]]}"#, "same"),
            (r#"{"waypoints": [[0,0,0],[1,0,0]], "speed": 0}"#, "speed"),
            (r#"{"waypoints": [[0,0,0],[1,0,0]], "speed": 0.0001}"#, "hour"),
            (r#"{"waypoints": [[0,0,0],[1,0,0]], "sped": 1}"#, "sped"),
            (r#"{"waypoints": [[0,0,0],[1,0,0]], "looks": [{"time": 0, "target": [1,1,1], "turn": 0}]}"#, "looks"),
        ] {
            let e = Walk::from_json(json).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }
}
