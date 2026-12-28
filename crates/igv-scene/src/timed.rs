//! Clouds with a time per point (airborne and mobile lidar) as sweeps on the timeline.

use crate::animation::{AnimationChannel, AnimationClip, ChannelPath, Interpolation, SceneNode};
use crate::{PointData, ScalarLocation, Scene, Sweep};

/// Length of a sweep in seconds, one turn of a common scanner.
const SWEEP: f64 = 0.1;
/// Long surveys get longer sweeps rather than more of them.
const MOST_SWEEPS: f64 = 10_000.0;
/// Short captures get shorter sweeps rather than fewer of them.
const FEWEST_SWEEPS: f64 = 100.0;

impl PointData {
    /// Put the points in the order of their time and cut them into sweeps, counted from the first point. Points
    /// without a valid time come before the first sweep, where they are never part of a [`PointData::window`]. False
    /// when the cloud has sweeps already, or no times that differ.
    pub fn sweep_by_time(&mut self) -> bool {
        let n = self.positions.len();
        let is_time = |name: &str| ["gpstime", "gps_time", "time"].iter().any(|t| name.eq_ignore_ascii_case(t));
        let Some(times) = self.scalars.iter().find(|s| {
            s.location == ScalarLocation::Point && s.components == 1 && s.values.len() == n && is_time(&s.name)
        }) else {
            return false;
        };
        let Some((first, last)) = times.range(None).map(|(a, b)| (f64::from(a), f64::from(b))) else { return false };
        let span = last - first;
        if !self.sweeps.is_empty() || span <= 0.0 || u32::try_from(n).is_err() {
            return false;
        }
        let length = SWEEP.max(span / MOST_SWEEPS).min(span / FEWEST_SWEEPS);
        // Slot 0 is for points without a time.
        let slot = |t: f32| if t.is_finite() { 1 + ((f64::from(t) - first) / length) as usize } else { 0 };
        let slots: Vec<u32> = times.values.iter().map(|&t| slot(t) as u32).collect();
        let mut next = vec![0usize; slot(last as f32) + 1];
        for &s in &slots {
            next[s as usize] += 1;
        }
        let mut start = 0;
        for (i, count) in next.iter_mut().enumerate() {
            if i > 0 && *count > 0 {
                self.sweeps.push(Sweep { time: (i - 1) as f64 * length, start });
            }
            start += std::mem::replace(count, start);
        }
        if slots.is_sorted() {
            return true;
        }
        let mut order = vec![0u32; n];
        for (i, &s) in slots.iter().enumerate() {
            order[next[s as usize]] = i as u32;
            next[s as usize] += 1;
        }
        let order = &order[..];
        // Each array on a thread of its own: large clouds are bound by memory latency.
        std::thread::scope(|threads| {
            threads.spawn(|| reorder(&mut self.positions, order));
            if let Some(c) = &mut self.colors {
                threads.spawn(|| reorder(c, order));
            }
            if let Some(v) = &mut self.normals {
                threads.spawn(|| reorder(v, order));
            }
            for s in self.scalars.iter_mut().filter(|s| s.location == ScalarLocation::Point) {
                threads.spawn(|| match s.components {
                    0 | 1 => reorder(&mut s.values, order),
                    c => reorder_tuples(&mut s.values, order, c as usize),
                });
            }
        });
        true
    }
}

/// Arrange the elements in `order`. Arrays of another length are left alone.
fn reorder<T: Copy>(values: &mut Vec<T>, order: &[u32]) {
    if values.len() == order.len() {
        *values = order.iter().map(|&i| values[i as usize]).collect();
    }
}

/// The same for elements of `width` values each.
fn reorder_tuples(values: &mut Vec<f32>, order: &[u32], width: usize) {
    if values.len() == order.len() * width {
        let mut out = Vec::with_capacity(values.len());
        for &i in order {
            out.extend_from_slice(&values[i as usize * width..][..width]);
        }
        *values = out;
    }
}

impl Scene {
    /// Cut every cloud with a time per point into sweeps (see [`PointData::sweep_by_time`]) and put them on the
    /// timeline. False when there was nothing to do.
    pub fn sweep_by_time(&mut self) -> bool {
        let mut any = false;
        for p in &mut self.points {
            any |= p.sweep_by_time();
        }
        if any {
            self.add_sweep_clock();
            self.touch();
        }
        any
    }

    /// Make the timeline cover the sweeps, also where nothing moves: an animated node that nothing hangs on.
    pub fn add_sweep_clock(&mut self) {
        let ends = |p: &PointData| Some([p.sweeps.first()?.time, p.sweeps.last()?.time]);
        let ends: Vec<f64> = self.points.iter().filter_map(ends).flatten().collect();
        let first = ends.iter().copied().fold(f64::INFINITY, f64::min);
        let last = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !(first.is_finite() && last > first) {
            return;
        }
        if self.animations.is_empty() {
            self.animations.push(AnimationClip { name: "sweeps".into(), channels: Vec::new(), duration: 0.0 });
        }
        let clip = &mut self.animations[0];
        clip.duration = clip.duration.max(last);
        clip.channels.push(AnimationChannel {
            node: self.nodes.len(),
            path: ChannelPath::Translation,
            interpolation: Interpolation::Linear,
            times: vec![first, last],
            values: vec![0.0; 6],
        });
        self.nodes.push(SceneNode { name: "clock".into(), ..Default::default() });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScalarArray;

    fn cloud(times: &[f32]) -> PointData {
        let array = |name: &str, components, values| ScalarArray {
            name: name.into(),
            location: ScalarLocation::Point,
            components,
            values,
            units: None,
        };
        let pairs = (0..times.len()).flat_map(|i| [i as f32, -(i as f32)]).collect();
        PointData {
            positions: (0..times.len()).map(|i| [i as f32, 0.0, 0.0]).collect(),
            scalars: vec![array("Pair", 2, pairs), array("GpsTime", 1, times.to_vec())],
            ..Default::default()
        }
    }

    #[test]
    fn points_are_put_in_order_of_time() {
        let mut p = cloud(&[120.0, 100.0, f32::NAN, 110.0, 100.02]);
        assert!(p.sweep_by_time());
        assert_eq!(p.positions.iter().map(|p| p[0]).collect::<Vec<_>>(), [2.0, 1.0, 4.0, 3.0, 0.0]);
        assert_eq!(p.scalars[0].values, [2.0, -2.0, 1.0, -1.0, 4.0, -4.0, 3.0, -3.0, 0.0, -0.0]);
        assert_eq!(p.sweeps.iter().map(|s| s.start).collect::<Vec<_>>(), [1, 3, 4]);
        for (s, want) in p.sweeps.iter().zip([0.0, 10.0, 20.0]) {
            assert!((s.time - want).abs() < 0.11, "{} vs {want}", s.time);
        }
        assert_eq!(p.window(12.0, 5.0), 3..4);
        assert_eq!(p.window(99.0, 99.0), 1..5, "the point without a time is left out");
        assert!(!p.sweep_by_time(), "only once");
    }

    #[test]
    fn surveys_of_days_get_a_bounded_number_of_sweeps() {
        let times: Vec<f32> = (0..50_000).map(|i| i as f32 * 20.0).collect();
        let mut p = cloud(&times);
        assert!(p.sweep_by_time());
        assert!((9_000..=10_001).contains(&p.sweeps.len()), "{}", p.sweeps.len());
        assert!(!cloud(&[5.0, 5.0]).sweep_by_time(), "one moment is no recording");
    }

    #[test]
    fn the_timeline_covers_the_sweeps() {
        let mut s = Scene::new("s");
        s.add_points(cloud(&[0.0, 4.0]));
        let before = s.content_revision;
        assert!(s.sweep_by_time());
        assert_ne!(s.content_revision, before);
        let (lo, hi) = s.animation_range(&[0]).unwrap();
        assert!(lo == 0.0 && (hi - 4.0).abs() < 0.1, "{lo} to {hi}");
        assert!(!s.sweep_by_time());
        assert_eq!(s.animations[0].channels.len(), 1);
    }
}
