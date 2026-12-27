//! Turns finger movements into camera movements, with a fling that dies away.

use igv_scene::Camera;

/// Degrees of orbit for a drag across the shorter side of the view.
const DEGREES_PER_SIDE: f64 = 200.0;
/// A fling keeps this fraction of its speed after one second.
const KEEP_PER_SECOND: f64 = 0.02;
/// Degrees per second under which a fling stops.
const STOP_AT: f64 = 1.5;

/// The movement of the camera: what the fingers asked for since the last frame, and the fling after them.
#[derive(Debug, Default)]
pub struct Motion {
    /// Pending orbit in degrees, pan in fractions of the view height, and zoom factor (as a logarithm).
    orbit: [f64; 2],
    pan: [f64; 2],
    zoom_ln: f64,
    /// Fling, degrees per second.
    fling: [f64; 2],
}

impl Motion {
    /// One finger moved by `dx`, `dy` pixels in a view of `w` x `h`.
    pub fn drag(&mut self, dx: f64, dy: f64, w: u32, h: u32) {
        let k = DEGREES_PER_SIDE / f64::from(w.min(h).max(1));
        self.fling = [0.0; 2];
        self.orbit[0] += finite(dx) * k;
        self.orbit[1] += finite(dy) * k;
    }

    /// Two fingers moved by `dx`, `dy` pixels and spread by `zoom` (1 = not at all).
    pub fn pinch(&mut self, dx: f64, dy: f64, zoom: f64, h: u32) {
        let h = f64::from(h.max(1));
        self.fling = [0.0; 2];
        self.pan[0] += finite(dx) / h;
        self.pan[1] += finite(dy) / h;
        if zoom.is_finite() && zoom > 0.0 {
            self.zoom_ln += zoom.ln();
        }
    }

    /// The finger left the view at `vx`, `vy` pixels per second.
    pub fn release(&mut self, vx: f64, vy: f64, w: u32, h: u32) {
        let k = DEGREES_PER_SIDE / f64::from(w.min(h).max(1));
        // about two turns a second at most
        self.fling = [(finite(vx) * k).clamp(-720.0, 720.0), (finite(vy) * k).clamp(-720.0, 720.0)];
    }

    /// Stops any fling (a finger touched the view).
    pub fn stop(&mut self) {
        self.fling = [0.0; 2];
    }

    pub fn is_moving(&self) -> bool {
        self.fling != [0.0; 2] || self.orbit != [0.0; 2] || self.pan != [0.0; 2] || self.zoom_ln != 0.0
    }

    /// Moves `camera` by what happened in the last `dt` seconds. True when it moved.
    pub fn apply(&mut self, camera: &mut Camera, dt: f64) -> bool {
        if !self.is_moving() {
            return false;
        }
        let dt = dt.clamp(0.0, 0.1);
        if self.fling != [0.0; 2] {
            self.orbit[0] += self.fling[0] * dt;
            self.orbit[1] += self.fling[1] * dt;
            let keep = KEEP_PER_SECOND.powf(dt);
            self.fling = self.fling.map(|v| v * keep);
            if self.fling[0].hypot(self.fling[1]) < STOP_AT {
                self.fling = [0.0; 2];
            }
        }
        let [yaw, pitch] = std::mem::take(&mut self.orbit);
        if yaw != 0.0 || pitch != 0.0 {
            camera.orbit(yaw, pitch);
        }
        let [px, py] = std::mem::take(&mut self.pan);
        if px != 0.0 || py != 0.0 {
            camera.pan(px, py);
        }
        let zoom = std::mem::take(&mut self.zoom_ln);
        if zoom != 0.0 {
            camera.zoom(zoom.clamp(-3.0, 3.0).exp());
        }
        true
    }
}

fn finite(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fling_dies_away() {
        let (mut m, mut c) = (Motion::default(), Camera::default());
        m.release(3000.0, 500.0, 1000, 2000);
        let mut frames = 0;
        while m.apply(&mut c, 1.0 / 60.0) {
            frames += 1;
            assert!(frames < 600, "still moving after ten seconds");
        }
        assert!(frames > 20);
        assert!(!m.is_moving());
    }

    #[test]
    fn a_touch_stops_a_fling() {
        let mut m = Motion::default();
        m.release(3000.0, 0.0, 1000, 2000);
        m.stop();
        assert!(!m.is_moving());
    }

    #[test]
    fn a_pinch_apart_moves_the_camera_closer() {
        let (mut m, mut c) = (Motion::default(), Camera::default());
        let before = c.distance();
        m.pinch(0.0, 0.0, 2.0, 1000);
        assert!(m.apply(&mut c, 0.016));
        assert!((c.distance() - before / 2.0).abs() < 1e-9);
    }

    #[test]
    fn nonsense_from_the_host_does_not_reach_the_camera() {
        let (mut m, mut c) = (Motion::default(), Camera::default());
        m.drag(f64::NAN, f64::INFINITY, 0, 0);
        m.pinch(f64::NAN, 1.0, 0.0, 0);
        m.pinch(0.0, 0.0, -4.0, 0);
        m.release(f64::NAN, f64::NAN, 0, 0);
        m.apply(&mut c, f64::MAX);
        assert!(c.distance().is_finite() && c.distance() > 0.0);
    }
}
