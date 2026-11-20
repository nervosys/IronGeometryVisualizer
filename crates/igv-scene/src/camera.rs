//! Camera model and navigation (F3D-like orbit, pan, zoom, fit).

use crate::scene::Aabb;
use glam::{DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};

/// Fraction of the viewport the fitted bounding box fills (F3D's default `ResetCameraScreenSpace` zoom factor).
pub const F3D_FIT_FRACTION: f64 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Projection {
    /// Vertical field of view in degrees.
    Perspective { fov_y_deg: f64 },
    /// Height of the view volume in world units.
    Orthographic { height: f64 },
}

/// A named view (F3D `set_camera front|back|left|right|top|bottom|isometric`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    Front,
    Back,
    Left,
    Right,
    Top,
    Bottom,
    Isometric,
}

impl ViewKind {
    pub const ALL: [ViewKind; 7] = [
        ViewKind::Front,
        ViewKind::Back,
        ViewKind::Left,
        ViewKind::Right,
        ViewKind::Top,
        ViewKind::Bottom,
        ViewKind::Isometric,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == s)
    }

    pub fn name(self) -> &'static str {
        match self {
            ViewKind::Front => "front",
            ViewKind::Back => "back",
            ViewKind::Left => "left",
            ViewKind::Right => "right",
            ViewKind::Top => "top",
            ViewKind::Bottom => "bottom",
            ViewKind::Isometric => "isometric",
        }
    }
}

/// F3D's environment frame for an up direction (`vtkF3DRenderer::ApplyUpDirection`): `(right, forward, up)` with
/// `forward = right x up`. +Y up gives (+X, +Z, +Y); +Z up gives (+X, -Y, +Z).
pub fn environment_frame(up: DVec3) -> (DVec3, DVec3, DVec3) {
    let up = up.try_normalize().unwrap_or(DVec3::Y);
    let r0 = if DVec3::X.dot(up).abs() > 0.999 { DVec3::Y } else { DVec3::X };
    let front = r0.cross(up).normalize();
    let right = up.cross(front).normalize();
    (right, right.cross(up), up)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub projection: Projection,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: [0.0, 0.0, 5.0],
            target: [0.0; 3],
            up: [0.0, 1.0, 0.0],
            projection: Projection::Perspective { fov_y_deg: 30.0 },
        }
    }
}

impl Camera {
    pub fn eye(&self) -> DVec3 {
        DVec3::from(self.eye)
    }
    pub fn target(&self) -> DVec3 {
        DVec3::from(self.target)
    }
    pub fn up(&self) -> DVec3 {
        DVec3::from(self.up)
    }
    pub fn distance(&self) -> f64 {
        (self.eye() - self.target()).length()
    }

    /// Right-handed view matrix.
    pub fn view(&self) -> DMat4 {
        DMat4::look_at_rh(self.eye(), self.target(), self.up())
    }

    /// Reverse-Z infinite perspective (or orthographic) projection for wgpu/Vulkan depth range [0, 1].
    /// `near` should come from [`Camera::clip_planes`].
    pub fn proj(&self, aspect: f64, near: f64, far: f64) -> DMat4 {
        match self.projection {
            Projection::Perspective { fov_y_deg } => DMat4::perspective_rh(fov_y_deg.to_radians(), aspect, far, near),
            Projection::Orthographic { height } => {
                let h = height * 0.5;
                let w = h * aspect;
                DMat4::orthographic_rh(-w, w, -h, h, far, near)
            }
        }
    }

    /// Near and far planes enclosing `bounds` from this viewpoint (with margin).
    pub fn clip_planes(&self, bounds: &Aabb) -> (f64, f64) {
        if bounds.is_empty() {
            return (0.01, 1000.0);
        }
        let r = bounds.diagonal() * 0.5;
        let d = (bounds.center() - self.eye()).length();
        let far = (d + r) * 1.05 + 1e-6;
        let near = ((d - r) * 0.95).max(far * 1e-5);
        (near, far)
    }

    /// [`Camera::fit_aspect`] for a 16:9 viewport.
    pub fn fit(&mut self, bounds: &Aabb) {
        self.fit_aspect(bounds, 16.0 / 9.0);
    }

    /// Place the camera to see `bounds` along the current view direction (F3D's reset view). Like F3D's
    /// `ResetCameraScreenSpace(0.9)`, a perspective camera looks at the box centre from the distance at which the
    /// projected box corners just fill [`F3D_FIT_FRACTION`] of the viewport (`aspect` = width / height).
    pub fn fit_aspect(&mut self, bounds: &Aabb, aspect: f64) {
        self.fit_aspect_frac(bounds, aspect, F3D_FIT_FRACTION);
    }

    /// [`Camera::fit_aspect`] with an explicit fill fraction (F3D `--camera-zoom-factor`; 0.9 is the default).
    pub fn fit_aspect_frac(&mut self, bounds: &Aabb, aspect: f64, fraction: f64) {
        let fraction = if fraction.is_finite() && fraction > 0.0 { fraction } else { F3D_FIT_FRACTION };
        if bounds.is_empty() {
            return;
        }
        let dir = (self.eye() - self.target()).try_normalize().unwrap_or(DVec3::Z);
        let c = bounds.center();
        let r = (bounds.diagonal() * 0.5).max(1e-9);
        match &mut self.projection {
            Projection::Perspective { fov_y_deg } => {
                let t = (fov_y_deg.to_radians() * 0.5).max(1e-3).tan();
                let aspect = if aspect.is_finite() && aspect > 1e-3 { aspect } else { 16.0 / 9.0 };
                let right = self.up().cross(dir).try_normalize().unwrap_or_else(|| dir.any_orthonormal_vector());
                let upv = dir.cross(right);
                let mut d = 1e-9f64;
                for i in 0..8u32 {
                    let corner = DVec3::new(
                        if i & 1 == 0 { bounds.min[0] } else { bounds.max[0] },
                        if i & 2 == 0 { bounds.min[1] } else { bounds.max[1] },
                        if i & 4 == 0 { bounds.min[2] } else { bounds.max[2] },
                    ) - c;
                    // Depth of the corner from the eye is `d - corner.dir`; it must project within the fraction.
                    let along = corner.dot(dir);
                    d = d.max(along + corner.dot(right).abs() / (fraction * t * aspect));
                    d = d.max(along + corner.dot(upv).abs() / (fraction * t));
                }
                self.target = c.to_array();
                self.eye = (c + dir * d).to_array();
            }
            Projection::Orthographic { height } => {
                *height = 2.0 * r * F3D_FIT_FRACTION / fraction;
                self.target = c.to_array();
                self.eye = (c + dir * (3.0 * r)).to_array();
            }
        }
    }

    /// Default view for a model, matching F3D's shipped configuration (`camera-direction = -1,-0.5,-1` for +Y up):
    /// the camera sits front-right and above, offset `front + right + 0.5 * up` from the target.
    pub fn default_for(bounds: &Aabb, up: [f64; 3]) -> Self {
        Self::default_for_aspect(bounds, up, 16.0 / 9.0)
    }

    /// [`Camera::default_for`] fitted to a viewport of the given aspect ratio.
    pub fn default_for_aspect(bounds: &Aabb, up: [f64; 3], aspect: f64) -> Self {
        Self::default_for_aspect_frac(bounds, up, aspect, F3D_FIT_FRACTION)
    }

    /// [`Camera::default_for_aspect`] with an explicit fill fraction.
    pub fn default_for_aspect_frac(bounds: &Aabb, up: [f64; 3], aspect: f64, fraction: f64) -> Self {
        let up_v = DVec3::from(up).normalize();
        // The side facing the viewer: +Z when up is ±Y, -Y when up is +Z (+Y when -Z), else +Z.
        let front = if up_v.abs().dot(DVec3::Y) > 0.9 {
            DVec3::Z
        } else if up_v.abs().dot(DVec3::Z) > 0.9 {
            -DVec3::Y * up_v.z.signum()
        } else {
            DVec3::Z
        };
        let right = up_v.cross(front).normalize();
        let offset = front + right + up_v * 0.5;
        Self::looking_aspect_frac(bounds, -offset, up_v, aspect, fraction)
    }

    /// Camera looking along `direction` (F3D `--camera-direction`) at the centre of `bounds`, fitted to it.
    pub fn looking(bounds: &Aabb, direction: DVec3, up: DVec3) -> Self {
        Self::looking_aspect(bounds, direction, up, 16.0 / 9.0)
    }

    /// [`Camera::looking`] fitted to a viewport of the given aspect ratio.
    pub fn looking_aspect(bounds: &Aabb, direction: DVec3, up: DVec3, aspect: f64) -> Self {
        Self::looking_aspect_frac(bounds, direction, up, aspect, F3D_FIT_FRACTION)
    }

    /// [`Camera::looking_aspect`] with an explicit fill fraction.
    pub fn looking_aspect_frac(bounds: &Aabb, direction: DVec3, up: DVec3, aspect: f64, fraction: f64) -> Self {
        let d = direction.try_normalize().unwrap_or(DVec3::NEG_Z);
        // Keep `up` usable when the view direction is parallel to it.
        let up = if d.cross(up).length() < 1e-6 { d.any_orthonormal_vector() } else { up };
        let mut cam = Camera { eye: (-d).to_array(), target: [0.0; 3], up: up.to_array(), ..Default::default() };
        cam.fit_aspect_frac(bounds, aspect, fraction);
        cam
    }

    /// F3D `set_camera <view>` (`SetViewOrbit`): put the camera on the named side of the focal point, relative to the
    /// scene `up` direction, then fit the bounds along that direction. The projection is kept.
    pub fn set_view(&mut self, view: ViewKind, up: DVec3, bounds: &Aabb, aspect: f64) {
        self.set_view_frac(view, up, bounds, aspect, F3D_FIT_FRACTION);
    }

    /// [`Camera::set_view`] with an explicit fill fraction.
    pub fn set_view_frac(&mut self, view: ViewKind, up: DVec3, bounds: &Aabb, aspect: f64, fraction: f64) {
        let (right, fwd, up) = environment_frame(up);
        // F3D's local axes are (x = right, y = forward, z = up); the camera sits `axis` away from the focal point.
        let (axis, view_up) = match view {
            ViewKind::Front => (fwd, up),
            ViewKind::Back => (-fwd, up),
            ViewKind::Right => (right, up),
            ViewKind::Left => (-right, up),
            ViewKind::Top => (up, -fwd),
            ViewKind::Bottom => (-up, fwd),
            ViewKind::Isometric => (-right + fwd + up, up),
        };
        self.eye = (self.target() + axis).to_array();
        self.up = view_up.to_array();
        self.fit_aspect_frac(bounds, aspect, fraction);
    }

    /// F3D `roll_camera`: rotate the view-up about the direction of projection (VTK `Camera::Roll`).
    pub fn roll(&mut self, angle_deg: f64) {
        let Some(axis) = (self.target() - self.eye()).try_normalize() else { return };
        self.up = (DQuat::from_axis_angle(axis, angle_deg.to_radians()) * self.up()).to_array();
    }

    /// F3D `elevation_camera`: rotate the eye (and up) about the target around the view-right axis. A positive angle
    /// moves the camera up (VTK `Camera::Elevation`), so `+90` looks down from above.
    pub fn elevation(&mut self, angle_deg: f64) {
        let fwd = (self.target() - self.eye()).try_normalize();
        let Some(right) = fwd.and_then(|f| f.cross(self.up()).try_normalize()) else { return };
        let q = DQuat::from_axis_angle(-right, angle_deg.to_radians());
        self.eye = (self.target() + q * (self.eye() - self.target())).to_array();
        self.up = (q * self.up()).to_array();
    }

    /// Zoom by `factor` keeping the point under the cursor anchored (F3D Ctrl + wheel / Ctrl + right drag,
    /// `DollyToPosition`). `(u, v)` are normalised screen coordinates, origin top-left. A perspective camera moves
    /// toward the point on the focal plane under the cursor (eye and target translate together, as in F3D); an
    /// orthographic camera scales its height about that point.
    pub fn zoom_at(&mut self, factor: f64, u: f64, v: f64, aspect: f64) {
        let f = factor.max(1e-6);
        let Some(fwd) = (self.target() - self.eye()).try_normalize() else { return };
        let Some(right) = fwd.cross(self.up()).try_normalize() else { return };
        let up = right.cross(fwd);
        let (x, y) = (2.0 * u - 1.0, 1.0 - 2.0 * v);
        let k = 1.0 - 1.0 / f;
        let shift = match &mut self.projection {
            Projection::Perspective { fov_y_deg } => {
                let d = DVec3::from(self.target).distance(DVec3::from(self.eye));
                let t = (fov_y_deg.to_radians() * 0.5).tan();
                // Point on the focal plane under the cursor, relative to the eye.
                (fwd * d + right * (x * t * aspect * d) + up * (y * t * d)) * k
            }
            Projection::Orthographic { height } => {
                let h = *height * 0.5;
                *height /= f;
                (right * (x * h * aspect) + up * (y * h)) * k
            }
        };
        self.eye = (self.eye() + shift).to_array();
        self.target = (self.target() + shift).to_array();
    }

    /// Rotate around the target: `yaw` about the up axis and `pitch` about the right axis, in degrees.
    pub fn orbit(&mut self, yaw_deg: f64, pitch_deg: f64) {
        let up = self.up().normalize();
        let offset = self.eye() - self.target();
        let right = offset.cross(up).try_normalize().unwrap_or(DVec3::X);
        let q =
            DQuat::from_axis_angle(up, -yaw_deg.to_radians()) * DQuat::from_axis_angle(right, pitch_deg.to_radians());
        let new_offset = q * offset;
        // Avoid flipping over the pole.
        if new_offset.normalize().dot(up).abs() < 0.999 {
            self.eye = (self.target() + new_offset).to_array();
        } else {
            let q = DQuat::from_axis_angle(up, -yaw_deg.to_radians());
            self.eye = (self.target() + q * offset).to_array();
        }
    }

    /// Trackball rotation (F3D `trackball` interaction style): like [`Camera::orbit`] but free, with no pole limit.
    /// The up vector turns with the camera, so the view can go over the top and upside down.
    pub fn orbit_trackball(&mut self, yaw_deg: f64, pitch_deg: f64) {
        let Some(up) = self.up().try_normalize() else { return };
        let offset = self.eye() - self.target();
        let right = offset.cross(up).try_normalize().unwrap_or_else(|| up.any_orthonormal_vector());
        let q =
            DQuat::from_axis_angle(up, -yaw_deg.to_radians()) * DQuat::from_axis_angle(right, pitch_deg.to_radians());
        self.eye = (self.target() + q * offset).to_array();
        self.up = (q * up).normalize().to_array();
    }

    /// Centre the view on a world point (F3D middle click). The camera translates so the point is at the screen
    /// centre. Without `depth` the translation stays in the view plane (the focal distance to the point's depth is
    /// unchanged); with `depth` (Shift) the eye and focal point both move to the point, so the camera also moves
    /// forward or backward. The view direction and projection are kept.
    pub fn center_on(&mut self, point: DVec3, depth: bool) {
        let Some(fwd) = (self.target() - self.eye()).try_normalize() else { return };
        let mut delta = point - self.target();
        if !depth {
            delta -= fwd * delta.dot(fwd);
        }
        self.eye = (self.eye() + delta).to_array();
        self.target = (self.target() + delta).to_array();
    }

    /// Translate eye and target in the view plane by fractions of the view height.
    pub fn pan(&mut self, dx: f64, dy: f64) {
        let fwd = (self.target() - self.eye()).normalize();
        let right = fwd.cross(self.up()).normalize();
        let up = right.cross(fwd);
        let h = match self.projection {
            Projection::Perspective { fov_y_deg } => 2.0 * self.distance() * (fov_y_deg.to_radians() * 0.5).tan(),
            Projection::Orthographic { height } => height,
        };
        let t = right * (-dx * h) + up * (dy * h);
        self.eye = (self.eye() + t).to_array();
        self.target = (self.target() + t).to_array();
    }

    /// Move toward the target by `factor` (> 1 zooms in).
    pub fn zoom(&mut self, factor: f64) {
        let f = factor.max(1e-6);
        match &mut self.projection {
            Projection::Perspective { .. } => {
                let off = (DVec3::from(self.eye) - DVec3::from(self.target)) / f;
                self.eye = (DVec3::from(self.target) + off).to_array();
            }
            Projection::Orthographic { height } => *height /= f,
        }
    }

    /// Primary ray direction for a pixel center (u, v in [0, 1], v down). For ray tracers and picking.
    pub fn ray(&self, u: f64, v: f64, aspect: f64) -> (DVec3, DVec3) {
        let fwd = (self.target() - self.eye()).normalize();
        let right = fwd.cross(self.up()).normalize();
        let up = right.cross(fwd);
        let x = 2.0 * u - 1.0;
        let y = 1.0 - 2.0 * v;
        match self.projection {
            Projection::Perspective { fov_y_deg } => {
                let t = (fov_y_deg.to_radians() * 0.5).tan();
                (self.eye(), (fwd + right * (x * t * aspect) + up * (y * t)).normalize())
            }
            Projection::Orthographic { height } => {
                let h = height * 0.5;
                (self.eye() + right * (x * h * aspect) + up * (y * h), fwd)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_contains_box() {
        let b = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let cam = Camera::default_for(&b, [0.0, 1.0, 0.0]);
        assert!((cam.target() - DVec3::ZERO).length() < 1e-9);
        assert!(cam.distance() > 3.0f64.sqrt());
        let (n, f) = cam.clip_planes(&b);
        assert!(n > 0.0 && f > n);
    }

    #[test]
    fn default_view_matches_f3d_config() {
        let b = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        // +Y up: F3D looks along (-1, -0.5, -1), so the eye is at +X, +Y, +Z.
        let c = Camera::default_for(&b, [0.0, 1.0, 0.0]);
        let d = (c.target() - c.eye()).normalize();
        assert!((d - DVec3::new(-1.0, -0.5, -1.0).normalize()).length() < 1e-9, "{d:?}");
        // +Z up: F3D's Z-up presets use (-1, 1, -0.5): eye at +X, -Y, +Z.
        let c = Camera::default_for(&b, [0.0, 0.0, 1.0]);
        let d = (c.target() - c.eye()).normalize();
        assert!((d - DVec3::new(-1.0, 1.0, -0.5).normalize()).length() < 1e-9, "{d:?}");
    }

    fn view_of(view: ViewKind, up: [f64; 3]) -> (DVec3, DVec3) {
        let b = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let mut c = Camera::default_for(&b, up);
        c.set_view(view, DVec3::from(up), &b, 16.0 / 9.0);
        assert!(c.target().length() < 1e-9, "centred on the bounds");
        ((c.eye() - c.target()).normalize(), c.up())
    }

    #[test]
    fn named_views_follow_f3d_for_y_up() {
        use ViewKind::*;
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        let cases = [
            (Front, z, y),
            (Back, -z, y),
            (Right, x, y),
            (Left, -x, y),
            (Top, y, -z),
            (Bottom, -y, z),
            (Isometric, DVec3::new(-1.0, 1.0, 1.0).normalize(), y),
        ];
        for (v, eye, up) in cases {
            let (e, u) = view_of(v, [0.0, 1.0, 0.0]);
            assert!((e - eye).length() < 1e-9, "{v:?} eye dir {e:?}");
            assert!((u - up).length() < 1e-9, "{v:?} up {u:?}");
        }
    }

    #[test]
    fn named_views_follow_f3d_for_z_up() {
        use ViewKind::*;
        let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
        let cases = [
            (Front, -y, z),
            (Back, y, z),
            (Right, x, z),
            (Left, -x, z),
            (Top, z, y),
            (Bottom, -z, -y),
            (Isometric, DVec3::new(-1.0, -1.0, 1.0).normalize(), z),
        ];
        for (v, eye, up) in cases {
            let (e, u) = view_of(v, [0.0, 0.0, 1.0]);
            assert!((e - eye).length() < 1e-9, "{v:?} eye dir {e:?}");
            assert!((u - up).length() < 1e-9, "{v:?} up {u:?}");
        }
    }

    #[test]
    fn view_names_round_trip_and_keep_projection() {
        for v in ViewKind::ALL {
            assert_eq!(ViewKind::parse(v.name()), Some(v));
        }
        assert_eq!(ViewKind::parse("up"), None);
        let b = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let mut c = Camera { projection: Projection::Orthographic { height: 1.0 }, ..Camera::default() };
        c.set_view(ViewKind::Top, DVec3::Y, &b, 1.0);
        assert!(matches!(c.projection, Projection::Orthographic { height } if height > 1.0));
    }

    #[test]
    fn fit_fraction_scales_distance() {
        let b = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let mut a = Camera::default();
        a.fit_aspect(&b, 1.0);
        let mut c = Camera::default();
        c.fit_aspect_frac(&b, 1.0, 0.45);
        assert!(c.distance() > 1.5 * a.distance(), "a smaller fill moves the camera back");
        let mut d = Camera::default();
        d.fit_aspect_frac(&b, 1.0, 0.9);
        assert_eq!(d, a);
        let mut o = Camera { projection: Projection::Orthographic { height: 1.0 }, ..Default::default() };
        let mut o2 = o;
        o.fit_aspect(&b, 1.0);
        o2.fit_aspect_frac(&b, 1.0, 1.0);
        let (Projection::Orthographic { height: h1 }, Projection::Orthographic { height: h2 }) =
            (o.projection, o2.projection)
        else {
            panic!()
        };
        assert!((h2 / h1 - 0.9).abs() < 1e-12);
        let mut bad = Camera::default();
        bad.fit_aspect_frac(&b, 1.0, -3.0);
        assert_eq!(bad, a, "a non-positive fraction falls back to the default");
    }

    #[test]
    fn trackball_rotates_freely() {
        let mut c = Camera::default();
        let d0 = c.distance();
        c.orbit_trackball(0.0, 90.0);
        assert!(c.eye().y > 0.999 * d0, "camera ends up above the target");
        assert!((c.distance() - d0).abs() < 1e-9);
        assert!(c.up().dot((c.target() - c.eye()).normalize()).abs() < 1e-9, "up stays perpendicular");
        assert!((c.up().length() - 1.0).abs() < 1e-9);
        let mut e = Camera::default();
        e.orbit_trackball(0.0, 180.0);
        assert!(e.up().y < -0.999, "upside down after a half pitch turn: {:?}", e.up());
        let mut y = Camera::default();
        let mut y2 = Camera::default();
        y.orbit_trackball(30.0, 0.0);
        y2.orbit(30.0, 0.0);
        assert!((y.eye() - y2.eye()).length() < 1e-9, "pure yaw matches the default style");
    }

    #[test]
    fn center_on_translates_view() {
        let mut c = Camera::default(); // eye +Z, target origin, looking -Z
        c.center_on(DVec3::new(1.0, 2.0, -3.0), false);
        assert!((c.target() - DVec3::new(1.0, 2.0, 0.0)).length() < 1e-12, "in-plane only");
        assert!((c.eye() - DVec3::new(1.0, 2.0, 5.0)).length() < 1e-12);
        let mut d = Camera::default();
        d.center_on(DVec3::new(1.0, 2.0, -3.0), true);
        assert!((d.target() - DVec3::new(1.0, 2.0, -3.0)).length() < 1e-12);
        assert!((d.eye() - DVec3::new(1.0, 2.0, 2.0)).length() < 1e-12, "moves forward with depth");
        assert!((d.distance() - 5.0).abs() < 1e-12);
    }

    #[test]
    fn roll_and_elevation_match_vtk() {
        let mut c = Camera::default(); // eye +Z, looking down -Z, up +Y
        c.roll(90.0);
        assert!((c.up() - DVec3::X).length() < 1e-9, "{:?}", c.up());
        c.roll(-90.0);
        assert!((c.up() - DVec3::Y).length() < 1e-9);
        c.elevation(90.0);
        assert!((c.eye() - DVec3::new(0.0, 5.0, 0.0)).length() < 1e-9, "camera moves up: {:?}", c.eye());
        assert!((c.up() - DVec3::NEG_Z).length() < 1e-9, "{:?}", c.up());
        c.elevation(-90.0);
        assert!((c.eye() - DVec3::new(0.0, 0.0, 5.0)).length() < 1e-9);
        assert!((c.distance() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn zoom_at_keeps_anchor_and_centre_matches_dolly() {
        let aspect = 1.5;
        let (u, v) = (0.8, 0.3);
        // Perspective: a point on the cursor ray stays on the cursor ray after the zoom.
        let mut c = Camera::default();
        let (o0, d0) = c.ray(u, v, aspect);
        let p = o0 + d0 * 5.0;
        c.zoom_at(2.0, u, v, aspect);
        let (o1, d1) = c.ray(u, v, aspect);
        assert!(((p - o1).normalize() - d1).length() < 1e-9, "point stays under the cursor");
        assert!((c.distance() - 5.0).abs() < 1e-9, "F3D keeps the eye-target distance");
        assert!((o1 - o0).length() > 1e-6);
        // Centre anchor: the eye moves half-way to the focal point for factor 2.
        let mut c = Camera::default();
        c.zoom_at(2.0, 0.5, 0.5, aspect);
        assert!((c.eye() - DVec3::new(0.0, 0.0, 2.5)).length() < 1e-9, "{:?}", c.eye());
        // Orthographic: height halves and the anchored world point keeps its screen position.
        let mut c = Camera { projection: Projection::Orthographic { height: 4.0 }, ..Camera::default() };
        let anchor = c.ray(u, v, aspect).0;
        c.zoom_at(2.0, u, v, aspect);
        assert!(matches!(c.projection, Projection::Orthographic { height } if (height - 2.0).abs() < 1e-9));
        let after = c.ray(u, v, aspect).0;
        assert!((after - anchor).length() < 1e-9, "{after:?} vs {anchor:?}");
    }

    #[test]
    fn orbit_keeps_distance() {
        let mut cam = Camera::default();
        let d = cam.distance();
        cam.orbit(30.0, 20.0);
        assert!((cam.distance() - d).abs() < 1e-9);
    }

    #[test]
    fn center_ray_is_forward() {
        let cam = Camera::default();
        let (_, d) = cam.ray(0.5, 0.5, 1.0);
        assert!((d - DVec3::NEG_Z).length() < 1e-9);
    }
}
