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
                    d = d.max(along + corner.dot(right).abs() / (F3D_FIT_FRACTION * t * aspect));
                    d = d.max(along + corner.dot(upv).abs() / (F3D_FIT_FRACTION * t));
                }
                self.target = c.to_array();
                self.eye = (c + dir * d).to_array();
            }
            Projection::Orthographic { height } => {
                *height = 2.0 * r;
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
        Self::looking_aspect(bounds, -offset, up_v, aspect)
    }

    /// Camera looking along `direction` (F3D `--camera-direction`) at the centre of `bounds`, fitted to it.
    pub fn looking(bounds: &Aabb, direction: DVec3, up: DVec3) -> Self {
        Self::looking_aspect(bounds, direction, up, 16.0 / 9.0)
    }

    /// [`Camera::looking`] fitted to a viewport of the given aspect ratio.
    pub fn looking_aspect(bounds: &Aabb, direction: DVec3, up: DVec3, aspect: f64) -> Self {
        let d = direction.try_normalize().unwrap_or(DVec3::NEG_Z);
        // Keep `up` usable when the view direction is parallel to it.
        let up = if d.cross(up).length() < 1e-6 { d.any_orthonormal_vector() } else { up };
        let mut cam = Camera { eye: (-d).to_array(), target: [0.0; 3], up: up.to_array(), ..Default::default() };
        cam.fit_aspect(bounds, aspect);
        cam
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
