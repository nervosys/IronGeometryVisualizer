//! `--axes-grid` geometry: the gridlines on the bounding box faces that face away from the camera, and the tick and
//! axis-name label anchors the window draws as text (the GPU render path has no text, so offscreen frames carry the
//! gridlines only). Both come from the same tick positions so labels sit on the gridlines.

use glam::{DMat4, DVec3};
use igv_scene::{Aabb, Camera, Projection};

/// Gridline divisions per face direction (so `DIV + 1` ticks per axis).
pub const DIV: usize = 5;

fn corners(bounds: &Aabb) -> (DVec3, DVec3) {
    (DVec3::from(bounds.min), DVec3::from(bounds.max))
}

/// Coordinate along `axis` of the bounding box face perpendicular to it that faces away from the camera.
fn back_level(lo: DVec3, hi: DVec3, axis: usize, eye: DVec3, forward: DVec3, ortho: bool) -> f64 {
    let centre = (lo + hi) * 0.5;
    let mut n = DVec3::ZERO;
    n[axis] = 1.0;
    let mut face_hi = centre;
    face_hi[axis] = hi[axis];
    let dir = if ortho { forward } else { face_hi - eye };
    if n.dot(dir) > 0.0 { hi[axis] } else { lo[axis] }
}

/// Gridlines on the three faces of the bounding box that face away from the camera (VTK cube axes style), as world
/// space segments: five divisions per face direction.
pub fn axes_grid_segments(bounds: &Aabb, eye: DVec3, forward: DVec3, ortho: bool) -> Vec<(DVec3, DVec3)> {
    let (lo, hi) = corners(bounds);
    let mut out = Vec::new();
    for axis in 0..3 {
        let level = back_level(lo, hi, axis, eye, forward, ortho);
        let (a1, a2) = ((axis + 1) % 3, (axis + 2) % 3);
        for i in 0..=DIV {
            let t = i as f64 / DIV as f64;
            // Lines along a2, stepping along a1, and the other way round.
            let mut p = lo;
            p[axis] = level;
            let mut q = p;
            p[a1] = lo[a1] + (hi[a1] - lo[a1]) * t;
            q[a1] = p[a1];
            q[a2] = hi[a2];
            out.push((p, q));
            let mut p = lo;
            p[axis] = level;
            let mut q = p;
            p[a2] = lo[a2] + (hi[a2] - lo[a2]) * t;
            q[a2] = p[a2];
            q[a1] = hi[a1];
            out.push((p, q));
        }
    }
    out
}

/// A text label anchored at a world position.
#[derive(Debug, Clone, PartialEq)]
pub struct AxisLabel {
    /// 0 = X, 1 = Y, 2 = Z.
    pub axis: usize,
    pub world: DVec3,
    pub text: String,
    /// The axis name (`X`, `Y`, `Z`) rather than a tick value; drawn further out.
    pub is_name: bool,
}

/// Fewest decimal places (up to 6) that write `step` exactly; two significant digits when it has no short form.
fn tick_decimals(step: f64) -> usize {
    let s = step.abs();
    if !s.is_finite() || s == 0.0 {
        return 0;
    }
    for d in 0..=6 {
        let x = s * 10f64.powi(d);
        if (x - x.round()).abs() <= 1e-9 * x.max(1.0) {
            return d as usize;
        }
    }
    (1.0 - s.log10().floor()).clamp(0.0, 6.0) as usize
}

/// Tick value text for a step: fixed decimals, `-0` normalised to `0`.
pub fn format_tick(value: f64, step: f64) -> String {
    let d = tick_decimals(step);
    let s = format!("{value:.d$}");
    if s.trim_start_matches('-').chars().all(|c| c == '0' || c == '.') {
        s.trim_start_matches('-').to_string()
    } else {
        s
    }
}

/// Tick-value and axis-name labels for the gridlines of [`axes_grid_segments`]. Axis `k`'s ticks run along the edge
/// of the back face perpendicular to axis `(k + 1) % 3`, at the lower end of the third axis, so every tick sits at
/// the end of a gridline; the axis name sits at the middle of the same edge.
pub fn axes_grid_labels(bounds: &Aabb, eye: DVec3, forward: DVec3, ortho: bool) -> Vec<AxisLabel> {
    if bounds.is_empty() {
        return Vec::new();
    }
    let (lo, hi) = corners(bounds);
    let mut out = Vec::new();
    for axis in 0..3 {
        let face = (axis + 1) % 3;
        let third = (axis + 2) % 3;
        let mut p = lo;
        p[face] = back_level(lo, hi, face, eye, forward, ortho);
        p[third] = lo[third];
        let step = (hi[axis] - lo[axis]) / DIV as f64;
        for i in 0..=DIV {
            let v = lo[axis] + step * i as f64;
            let mut w = p;
            w[axis] = v;
            out.push(AxisLabel { axis, world: w, text: format_tick(v, step), is_name: false });
        }
        let mut w = p;
        w[axis] = (lo[axis] + hi[axis]) * 0.5;
        out.push(AxisLabel { axis, world: w, text: ["X", "Y", "Z"][axis].to_string(), is_name: true });
    }
    out
}

/// Project a world point to window pixels (origin top-left, y down). `None` behind the camera.
pub fn project_to_screen(view_proj: &DMat4, p: DVec3, width: f32, height: f32) -> Option<[f32; 2]> {
    let c = *view_proj * p.extend(1.0);
    if c.w <= 1e-12 {
        return None;
    }
    let (nx, ny) = (c.x / c.w, c.y / c.w);
    Some([((nx * 0.5 + 0.5) * f64::from(width)) as f32, ((0.5 - ny * 0.5) * f64::from(height)) as f32])
}

/// A label placed in window pixels. `dir` is the unit screen direction pointing away from the box centre, along
/// which the caller offsets the text so it clears the gridlines.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenLabel {
    pub text: String,
    pub pos: [f32; 2],
    pub dir: [f32; 2],
    pub is_name: bool,
}

/// All `--axes-grid` labels for the current camera, in window pixels of a `width` x `height` frame. Uses the same
/// camera matrices as the renderer, so the labels follow the gridlines exactly.
pub fn axes_grid_screen_labels(bounds: &Aabb, camera: &Camera, width: u32, height: u32) -> Vec<ScreenLabel> {
    if bounds.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let (w, h) = (width as f32, height as f32);
    let view = camera.view();
    let eye = camera.eye();
    let (near, far) = camera.clip_planes(bounds);
    let vp = camera.proj(f64::from(width) / f64::from(height), near, far) * view;
    let ortho = matches!(camera.projection, Projection::Orthographic { .. });
    let forward = view.inverse().transform_vector3(DVec3::NEG_Z);
    let centre = project_to_screen(&vp, bounds.center(), w, h);
    let mut out = Vec::new();
    for l in axes_grid_labels(bounds, eye, forward, ortho) {
        let Some(pos) = project_to_screen(&vp, l.world, w, h) else { continue };
        let dir = match centre {
            Some(c) => {
                let (dx, dy) = (pos[0] - c[0], pos[1] - c[1]);
                let n = dx.hypot(dy);
                if n > 1e-3 { [dx / n, dy / n] } else { [0.0, 1.0] }
            }
            None => [0.0, 1.0],
        };
        out.push(ScreenLabel { text: l.text, pos, dir, is_name: l.is_name });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_box() -> Aabb {
        Aabb { min: [0.0, 0.0, 0.0], max: [10.0, 5.0, 2.0] }
    }

    #[test]
    fn tick_text_follows_the_step() {
        assert_eq!(format_tick(4.0, 2.0), "4");
        assert_eq!(format_tick(2.5, 2.5), "2.5");
        assert_eq!(format_tick(20.0, 10.0), "20");
        assert_eq!(format_tick(0.25, 0.05), "0.25");
        assert_eq!(format_tick(-0.0, 0.5), "0.0");
        assert_eq!(format_tick(1.0, 1.0 / 3.0), "1.00");
        assert_eq!(format_tick(1.0, 0.0), "1");
    }

    #[test]
    fn labels_sit_on_the_back_face_gridlines() {
        let b = unit_box();
        let eye = DVec3::new(30.0, 20.0, 15.0);
        let forward = (DVec3::new(5.0, 2.5, 1.0) - eye).normalize();
        let labels = axes_grid_labels(&b, eye, forward, false);
        assert_eq!(labels.len(), 3 * (DIV + 2));
        let ticks: Vec<_> = labels.iter().filter(|l| !l.is_name && l.axis == 0).collect();
        assert_eq!(ticks.len(), DIV + 1);
        let texts: Vec<_> = ticks.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["0", "2", "4", "6", "8", "10"]);
        // Camera at +x,+y,+z: the back faces are the minimum ones.
        let segs = axes_grid_segments(&b, eye, forward, false);
        for l in &labels {
            let k = (l.axis + 1) % 3;
            assert_eq!(l.world[k], 0.0, "{l:?}");
            // Every label lies on one of the gridline segments (an endpoint for ticks, the middle for names).
            let on = segs.iter().any(|(p, q)| {
                let d = *q - *p;
                let t = (l.world - *p).dot(d) / d.length_squared();
                (0.0..=1.0).contains(&t) && (*p + d * t).distance(l.world) < 1e-9
            });
            assert!(on, "{l:?} is off the gridlines");
        }
        let names: Vec<_> = labels.iter().filter(|l| l.is_name).map(|l| l.text.as_str()).collect();
        assert_eq!(names, ["X", "Y", "Z"]);
        // From the opposite side the maximum faces are the back ones.
        let eye2 = -eye + DVec3::new(10.0, 5.0, 2.0);
        let fwd2 = (DVec3::new(5.0, 2.5, 1.0) - eye2).normalize();
        let far = axes_grid_labels(&b, eye2, fwd2, false);
        assert!(far.iter().all(|l| (l.world[(l.axis + 1) % 3] - [10.0, 5.0, 2.0][(l.axis + 1) % 3]).abs() < 1e-9));
    }

    #[test]
    fn projection_maps_to_window_pixels() {
        let cam = Camera { eye: [0.0, 0.0, 10.0], target: [0.0; 3], ..Default::default() };
        let b = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let (near, far) = cam.clip_planes(&b);
        let vp = cam.proj(2.0, near, far) * cam.view();
        // The look-at target is the window centre; +x goes right, +y goes up (smaller pixel y).
        let c = project_to_screen(&vp, DVec3::ZERO, 200.0, 100.0).unwrap();
        assert!((c[0] - 100.0).abs() < 1e-3 && (c[1] - 50.0).abs() < 1e-3, "{c:?}");
        let r = project_to_screen(&vp, DVec3::X, 200.0, 100.0).unwrap();
        let u = project_to_screen(&vp, DVec3::Y, 200.0, 100.0).unwrap();
        assert!(r[0] > c[0] && (r[1] - c[1]).abs() < 1e-3);
        assert!(u[1] < c[1] && (u[0] - c[0]).abs() < 1e-3);
        // Behind the camera there is no position.
        assert!(project_to_screen(&vp, DVec3::new(0.0, 0.0, 20.0), 200.0, 100.0).is_none());
        // The screen labels exist for a visible box, point away from its centre and are skipped when empty.
        let labels = axes_grid_screen_labels(&b, &cam, 200, 100);
        assert_eq!(labels.len(), 3 * (DIV + 2));
        assert!(labels.iter().all(|l| (l.dir[0].hypot(l.dir[1]) - 1.0).abs() < 1e-4));
        assert!(axes_grid_screen_labels(&Aabb::EMPTY, &cam, 200, 100).is_empty());
    }
}
