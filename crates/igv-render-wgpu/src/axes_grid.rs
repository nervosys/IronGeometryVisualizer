//! `--axes-grid` geometry: the gridlines on the bounding box faces that face away from the camera, and the tick and
//! axis-name labels. Both come from the same tick positions so labels sit on the gridlines. The GPU draws the lines;
//! the window draws the labels with egui and offscreen frames burn them into the read-back image ([`stamp_labels`]),
//! both placing the text boxes with [`place_labels`].

use glam::{DMat4, DVec3};
use igv_scene::text::{self, Backing};
use igv_scene::{Aabb, Camera, Image, Projection, RenderOptions};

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

/// The box edge parallel to `axis` that carries its labels, as the point of that edge at `lo[axis]`. Of the four
/// such edges, one joins two back faces (behind the model) and one two front faces (no gridlines end there); the
/// other two lie on the silhouette, each on one back face, so the gridlines of that face end on it. Of those two,
/// `project` (world to window pixels) picks the one at the bottom of the view, or for an edge that runs up the
/// screen the one on the left (as VTK's cube axes put the labels on the outer edges). Without a projection the
/// first is taken.
fn label_edge(lo: DVec3, hi: DVec3, axis: usize, back: [f64; 3], project: &dyn Fn(DVec3) -> Option<[f32; 2]>) -> DVec3 {
    let (a1, a2) = ((axis + 1) % 3, (axis + 2) % 3);
    let front = |a: usize| if back[a] == hi[a] { lo[a] } else { hi[a] };
    let mut c0 = lo;
    c0[a1] = back[a1];
    c0[a2] = front(a2);
    let mut c1 = lo;
    c1[a1] = front(a1);
    c1[a2] = back[a2];
    let ends = |c: DVec3| {
        let mut far = c;
        far[axis] = hi[axis];
        Some((project(c)?, project(far)?))
    };
    let (Some(e0), Some(e1)) = (ends(c0), ends(c1)) else { return c0 };
    let mid = |e: ([f32; 2], [f32; 2])| [(e.0[0] + e.1[0]) * 0.5, (e.0[1] + e.1[1]) * 0.5];
    let (m0, m1) = (mid(e0), mid(e1));
    let (dx, dy) = (e0.1[0] - e0.0[0], e0.1[1] - e0.0[1]);
    let second = if dy.abs() > dx.abs() { m1[0] < m0[0] } else { m1[1] > m0[1] };
    if second { c1 } else { c0 }
}

/// Tick-value and axis-name labels for the gridlines of [`axes_grid_segments`]: each axis's ticks run along the
/// silhouette edge [`label_edge`] picks with `project`, so every tick sits at the end of a gridline, and the axis
/// name sits at the middle of the same edge.
pub fn axes_grid_labels(
    bounds: &Aabb,
    eye: DVec3,
    forward: DVec3,
    ortho: bool,
    project: &dyn Fn(DVec3) -> Option<[f32; 2]>,
) -> Vec<AxisLabel> {
    if bounds.is_empty() {
        return Vec::new();
    }
    let (lo, hi) = corners(bounds);
    let back: [f64; 3] = std::array::from_fn(|a| back_level(lo, hi, a, eye, forward, ortho));
    let mut out = Vec::new();
    for axis in 0..3 {
        let p = label_edge(lo, hi, axis, back, project);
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

/// A label placed in window pixels. `dir` is the unit screen direction across the label's edge, pointing away from
/// the box centre, along which the caller offsets the text so it clears the gridlines.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenLabel {
    /// 0 = X, 1 = Y, 2 = Z.
    pub axis: usize,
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
    let project = |p: DVec3| project_to_screen(&vp, p, w, h);
    let centre = project(bounds.center());
    let (lo, hi) = corners(bounds);
    let mut out = Vec::new();
    for l in axes_grid_labels(bounds, eye, forward, ortho, &project) {
        let Some(pos) = project(l.world) else { continue };
        // Across the projected edge, away from the centre; straight away from the centre when the edge projects to
        // a point (seen end on).
        let (mut a, mut b) = (l.world, l.world);
        a[l.axis] = lo[l.axis];
        b[l.axis] = hi[l.axis];
        let away = centre.map_or([0.0, 1.0], |c| [pos[0] - c[0], pos[1] - c[1]]);
        let mut dir = match (project(a), project(b)) {
            (Some(pa), Some(pb)) if (pb[0] - pa[0]).hypot(pb[1] - pa[1]) > 1e-3 => {
                let (ex, ey) = (pb[0] - pa[0], pb[1] - pa[1]);
                let n = [-ey, ex];
                if n[0] * away[0] + n[1] * away[1] < 0.0 { [ey, -ex] } else { n }
            }
            _ => away,
        };
        let n = dir[0].hypot(dir[1]);
        dir = if n > 1e-6 { [dir[0] / n, dir[1] / n] } else { [0.0, 1.0] };
        out.push(ScreenLabel { axis: l.axis, text: l.text, pos, dir, is_name: l.is_name });
    }
    out
}

/// How far a `size` box centred on a point reaches along the unit direction `dir`.
fn reach(size: [f32; 2], dir: [f32; 2]) -> f32 {
    (dir[0].abs() * size[0] + dir[1].abs() * size[1]) * 0.5
}

/// Centres of the label text boxes, given each label's box `size` (same units as the label positions). A tick box
/// is pushed out from its gridline end along the label's direction until its near edge is `gap` away; an axis name
/// goes `gap` beyond the farthest of its axis's tick boxes, so it never covers them.
pub fn place_labels(labels: &[ScreenLabel], sizes: &[[f32; 2]], gap: f32) -> Vec<[f32; 2]> {
    let tick_reach = |axis: usize, dir: [f32; 2]| {
        labels
            .iter()
            .zip(sizes)
            .filter(|(l, _)| !l.is_name && l.axis == axis)
            .map(|(_, s)| reach(*s, dir) * 2.0)
            .fold(0.0f32, f32::max)
    };
    labels
        .iter()
        .zip(sizes)
        .map(|(l, s)| {
            let d = if l.is_name { 2.0 * gap + tick_reach(l.axis, l.dir) } else { gap } + reach(*s, l.dir);
            [l.pos[0] + l.dir[0] * d, l.pos[1] + l.dir[1] * d]
        })
        .collect()
}

/// Integer font scales of the offscreen tick values and axis names in a `width` x `height` frame: the ticks use the
/// scalar bar's text size, the names about half as large again.
pub fn label_scales(width: u32, height: u32, font_scale: f32) -> (u32, u32) {
    let k = text::text_scale(width, height, font_scale);
    (k, k + (k / 2).max(1))
}

/// Burn the `--axes-grid` labels into a finished `image` of the size they were laid out for, as the window draws
/// them: `--font-color` text on the `--backdrop-color` box at `--backdrop-opacity` (or with a contrasting outline when
/// the backdrop is fully transparent), sized by `--font-scale`.
pub fn stamp_labels(image: &mut Image, labels: &[ScreenLabel], options: &RenderOptions) {
    let (tick, name) = label_scales(image.width, image.height, options.font_scale);
    let pad = |k: u32| k + 1;
    let alpha = (options.backdrop_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let fg = text::srgb8(options.font_color);
    let scale = |l: &ScreenLabel| if l.is_name { name } else { tick };
    let sizes: Vec<[f32; 2]> = labels
        .iter()
        .map(|l| {
            let k = scale(l);
            let p = if alpha > 0 { 2 * pad(k) } else { 2 * (k / 2).max(1) };
            [(text::text_width(&l.text, k) + p) as f32, (text::CAP * k + p) as f32]
        })
        .collect();
    for (l, c) in labels.iter().zip(place_labels(labels, &sizes, (2 * tick) as f32)) {
        let k = scale(l);
        let tw = text::text_width(&l.text, k) as f32;
        let left = (c[0] - tw * 0.5).round() as i64;
        let top = (c[1] - (text::CAP * k) as f32 * 0.5).round() as i64;
        let backing = if alpha > 0 {
            let b = text::srgb8(options.backdrop_color);
            Backing::Box([b[0], b[1], b[2], alpha], pad(k))
        } else {
            Backing::Outline(text::contrast(options.font_color))
        };
        text::stamp(image, &l.text, left, top, k, fg, backing);
    }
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
        let centre = DVec3::new(5.0, 2.5, 1.0);
        let check = |eye: DVec3| {
            let cam = Camera { eye: eye.into(), target: centre.into(), ..Default::default() };
            let (near, far) = cam.clip_planes(&b);
            let vp = cam.proj(1.6, near, far) * cam.view();
            let project = |p: DVec3| project_to_screen(&vp, p, 320.0, 200.0);
            let forward = (centre - eye).normalize();
            let labels = axes_grid_labels(&b, eye, forward, false, &project);
            assert_eq!(labels.len(), 3 * (DIV + 2));
            let segs = axes_grid_segments(&b, eye, forward, false);
            for l in &labels {
                // Every label lies on one of the gridline segments (an endpoint for ticks, the middle for names).
                let on = segs.iter().any(|(p, q)| {
                    let d = *q - *p;
                    let t = (l.world - *p).dot(d) / d.length_squared();
                    (0.0..=1.0).contains(&t) && (*p + d * t).distance(l.world) < 1e-9
                });
                assert!(on, "{l:?} is off the gridlines");
                // On a silhouette edge: exactly one of the two other coordinates is at its back face.
                let back: Vec<f64> =
                    (0..3).map(|a| back_level(DVec3::ZERO, centre * 2.0, a, eye, forward, false)).collect();
                let at_back = [(l.axis + 1) % 3, (l.axis + 2) % 3].iter().filter(|&&a| l.world[a] == back[a]).count();
                assert_eq!(at_back, 1, "{l:?} is not on a silhouette edge");
            }
            labels
        };
        let labels = check(DVec3::new(30.0, 20.0, 15.0));
        let texts: Vec<_> = labels.iter().filter(|l| !l.is_name && l.axis == 0).map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["0", "2", "4", "6", "8", "10"]);
        let names: Vec<_> = labels.iter().filter(|l| l.is_name).map(|l| l.text.as_str()).collect();
        assert_eq!(names, ["X", "Y", "Z"]);
        // Camera above at +x, +y, +z: the back faces are the minimum ones, and the horizontal axes take the bottom
        // edges (y = 0, toward the camera) while the vertical one takes the left silhouette edge.
        let x = labels.iter().find(|l| l.axis == 0 && l.is_name).unwrap();
        assert_eq!((x.world.y, x.world.z), (0.0, 2.0));
        let z = labels.iter().find(|l| l.axis == 2 && l.is_name).unwrap();
        assert_eq!((z.world.x, z.world.y), (10.0, 0.0));
        let y = labels.iter().find(|l| l.axis == 1 && l.is_name).unwrap();
        assert_eq!((y.world.x, y.world.z), (0.0, 2.0));
        // From the opposite side (below, at -x, -z) the maximum faces are the back ones.
        check(-DVec3::new(30.0, 20.0, 15.0) + centre * 2.0);
        // Without a projection the first silhouette edge is used.
        let none = axes_grid_labels(&b, DVec3::new(30.0, 20.0, 15.0), -DVec3::ONE, false, &|_| None);
        assert_eq!(none.len(), 3 * (DIV + 2));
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

    fn label(axis: usize, pos: [f32; 2], dir: [f32; 2], is_name: bool) -> ScreenLabel {
        ScreenLabel { axis, text: "t".into(), pos, dir, is_name }
    }

    #[test]
    fn label_boxes_clear_the_gridlines_and_names_clear_the_ticks() {
        let labels = [
            label(0, [100.0, 50.0], [0.0, 1.0], false),
            label(0, [120.0, 50.0], [1.0, 0.0], false),
            label(0, [110.0, 50.0], [0.0, 1.0], true),
            label(1, [10.0, 10.0], [-1.0, 0.0], true),
        ];
        let sizes = [[20.0, 8.0], [30.0, 8.0], [10.0, 14.0], [10.0, 14.0]];
        let c = place_labels(&labels, &sizes, 3.0);
        // Below its anchor: the box's top edge is the gap away.
        assert_eq!(c[0], [100.0, 50.0 + 3.0 + 4.0]);
        // To the right: half the width.
        assert_eq!(c[1], [120.0 + 3.0 + 15.0, 50.0]);
        // The X name goes beyond the deepest X tick box along its direction (8 tall), plus two gaps.
        assert_eq!(c[2], [110.0, 50.0 + 2.0 * 3.0 + 8.0 + 7.0]);
        // A name without ticks sits two gaps out.
        assert_eq!(c[3], [10.0 - 6.0 - 5.0, 10.0]);
        // Offscreen scales: names larger than ticks, both growing with the frame and --font-scale.
        assert_eq!(label_scales(320, 200, 1.0), (1, 2));
        assert_eq!(label_scales(1280, 720, 1.0), (2, 3));
        assert_eq!(label_scales(1280, 720, 2.0), (4, 6));
    }

    #[test]
    fn stamp_labels_draws_each_box_where_it_was_placed() {
        let labels = vec![label(0, [40.0, 40.0], [0.0, 1.0], false), label(0, [40.0, 40.0], [0.0, -1.0], true)];
        let mut img = Image::new(80, 80);
        let o = RenderOptions { font_color: [1.0, 1.0, 1.0], backdrop_opacity: 1.0, ..Default::default() };
        stamp_labels(&mut img, &labels, &o);
        let rows: Vec<u32> = img
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter(|(_, p)| p[..3] == [255, 255, 255])
            .map(|(i, _)| i as u32 / 80)
            .collect();
        // The tick below the anchor, the (larger, scale 2) name above it, nothing on the anchor row.
        assert!(rows.iter().any(|&y| y > 40) && rows.iter().any(|&y| y < 40));
        assert!(!rows.contains(&40));
        let below = rows.iter().filter(|&&y| y > 40).count();
        let above = rows.iter().filter(|&&y| y < 40).count();
        assert!(above > 2 * below, "name {above} px, tick {below} px");
    }
}
