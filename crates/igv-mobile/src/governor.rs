//! Keeps movement smooth by drawing fewer pixels when the GPU falls behind.

/// Smallest render scale. Below this the picture is too soft to judge a shape by while turning it.
const MIN_SCALE: f32 = 0.5;
/// Frames that must be on time before the scale goes up again.
const RAISE_AFTER: u32 = 45;

/// Chooses the render scale (per axis) of moving frames from how long they take. Still frames are always drawn at
/// full resolution.
#[derive(Debug, Clone)]
pub struct Governor {
    budget_ms: f32,
    scale: f32,
    late: u32,
    on_time: u32,
}

impl Governor {
    /// `refresh_hz` is the display's refresh rate.
    pub fn new(refresh_hz: f32) -> Self {
        let hz = if refresh_hz.is_finite() && refresh_hz >= 1.0 { refresh_hz } else { 60.0 };
        Self { budget_ms: 1000.0 / hz, scale: 1.0, late: 0, on_time: 0 }
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Records the interval between two consecutive moving frames.
    pub fn record(&mut self, interval_ms: f32) {
        if !interval_ms.is_finite() || interval_ms <= 0.0 {
            return;
        }
        // Intervals are whole display refreshes, so a frame that missed one takes about twice the budget.
        if interval_ms > self.budget_ms * 1.4 {
            self.on_time = 0;
            self.late += 1;
            // One late frame may be anything (a notification, a page fault); two in a row are the GPU.
            if self.late >= 2 {
                self.late = 0;
                // The cost follows the pixel count, the square of the scale; no more than a third off at a time.
                let want = (self.budget_ms / interval_ms).sqrt().clamp(0.7, 0.95);
                self.scale = (self.scale * want).max(MIN_SCALE);
            }
        } else {
            self.late = 0;
            self.on_time += 1;
            if self.on_time >= RAISE_AFTER {
                self.on_time = 0;
                self.scale = (self.scale * 1.1).min(1.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_late_frame_changes_nothing() {
        let mut g = Governor::new(60.0);
        for ms in [16.7, 60.0, 16.7, 60.0, 16.7] {
            g.record(ms);
        }
        assert_eq!(g.scale(), 1.0);
    }

    #[test]
    fn a_slow_gpu_lowers_the_scale_down_to_the_floor() {
        let mut g = Governor::new(60.0);
        for _ in 0..4 {
            g.record(33.3);
        }
        assert!(g.scale() < 0.8, "{}", g.scale());
        for _ in 0..100 {
            g.record(100.0);
        }
        assert_eq!(g.scale(), MIN_SCALE);
    }

    #[test]
    fn it_recovers_when_frames_are_on_time() {
        let mut g = Governor::new(120.0);
        for _ in 0..20 {
            g.record(30.0);
        }
        for _ in 0..RAISE_AFTER * 10 {
            g.record(8.3);
        }
        assert_eq!(g.scale(), 1.0);
    }

    #[test]
    fn nonsense_is_ignored() {
        let mut g = Governor::new(f32::NAN);
        for ms in [f32::NAN, -1.0, 0.0, f32::INFINITY] {
            g.record(ms);
            g.record(ms);
        }
        assert_eq!(g.scale(), 1.0);
    }
}
