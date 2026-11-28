//! Time playback over file groups (F3D `--animation-*`, `--frame-rate`, Space).
//!
//! A [`Timeline`] lists the groups being played and the time each one starts at. The snapshots of a `.series`
//! manifest are keyed to their solver time; other groups fall back to one group per frame at `--frame-rate`. The
//! [`Playback`] clock maps elapsed wall time to timeline time: at speed 1, one second of wall time is one unit of
//! solver time. Each snapshot is shown from its own time until the next one starts; the last snapshot lasts the mean
//! snapshot interval, so a loop does not skip it. The clock is plain logic so the window and the tests share it.

use crate::filegroups::FileGroups;
use crate::{CommandError, Session};
use serde::Serialize;
use serde_json::{Value, json};

/// The groups being played, in time order, with their start times.
#[derive(Debug, Clone, PartialEq)]
pub struct Timeline {
    groups: Vec<usize>,
    times: Vec<f64>,
    solver_time: bool,
}

impl Timeline {
    /// The snapshots of the current group's series manifest, ordered by solver time. Without a current snapshot (plain
    /// files), or when the snapshot times are not strictly increasing, every group (or every snapshot of the manifest)
    /// is one frame at `frame_rate`.
    pub fn from_groups(groups: &FileGroups, frame_rate: f64) -> Self {
        let frame_rate = if frame_rate.is_finite() && frame_rate > 0.0 { frame_rate } else { 30.0 };
        let manifest = groups.current_frame().map(|frame| frame.manifest.clone());
        let mut indices: Vec<usize> = (0..groups.len()).collect();
        if let Some(manifest) = manifest {
            let mut entries: Vec<(usize, f64)> = (0..groups.len())
                .filter_map(|g| groups.frame(g).filter(|f| f.manifest == manifest).map(|f| (g, f.time)))
                .collect();
            entries.sort_by(|a, b| a.1.total_cmp(&b.1));
            if entries.windows(2).all(|w| w[1].1 > w[0].1) {
                let (groups, times) = entries.into_iter().unzip();
                return Self { groups, times, solver_time: true };
            }
            indices = entries.into_iter().map(|(g, _)| g).collect();
            indices.sort_unstable();
        }
        let times = (0..indices.len()).map(|i| i as f64 / frame_rate).collect();
        Self { groups: indices, times, solver_time: false }
    }

    /// Build a timeline from explicit start times (strictly increasing) for groups `0..times.len()`.
    pub fn from_times(times: Vec<f64>) -> Self {
        Self { groups: (0..times.len()).collect(), times, solver_time: true }
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// True when the times are solver times from a series manifest, false for the `--frame-rate` fallback.
    pub fn solver_time(&self) -> bool {
        self.solver_time
    }

    /// The file group shown at timeline position `k`.
    pub fn group(&self, k: usize) -> usize {
        self.groups[k]
    }

    /// The timeline position of file group `group`, if it is played.
    pub fn position(&self, group: usize) -> Option<usize> {
        self.groups.iter().position(|&g| g == group)
    }

    /// The start time of position `k`.
    pub fn time(&self, k: usize) -> f64 {
        self.times[k]
    }

    pub fn start(&self) -> f64 {
        self.times.first().copied().unwrap_or(0.0)
    }

    /// The end of the last snapshot's interval: its time plus the mean snapshot interval.
    pub fn end(&self) -> f64 {
        match self.times.as_slice() {
            [] => 0.0,
            [only] => *only,
            [first, .., last] => last + (last - first) / (self.times.len() - 1) as f64,
        }
    }

    fn last_time(&self) -> f64 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// The end of position `k`'s interval (the next start, or [`Timeline::end`] for the last one).
    fn interval_end(&self, k: usize) -> f64 {
        self.times.get(k + 1).copied().unwrap_or_else(|| self.end())
    }

    /// The position shown at time `t`: the last snapshot that starts at or before `t` (the first one before it).
    pub fn frame_at(&self, t: f64) -> usize {
        self.times.partition_point(|&x| x <= t).saturating_sub(1)
    }

    /// Wrap `t` into `[start, end)`.
    pub fn wrap(&self, t: f64) -> f64 {
        let period = self.end() - self.start();
        if period.is_nan() || period <= 0.0 || !t.is_finite() {
            return self.start();
        }
        self.start() + (t - self.start()).rem_euclid(period)
    }

    /// The position one step from `k`, backward or forward; wraps when `looping`, else `None` past either end.
    pub fn step(&self, k: usize, backward: bool, looping: bool) -> Option<usize> {
        let n = self.len();
        if n < 2 {
            return None;
        }
        match (backward, looping) {
            (false, _) if k + 1 < n => Some(k + 1),
            (false, true) => Some(0),
            (true, _) if k > 0 => Some(k - 1),
            (true, true) => Some(n - 1),
            _ => None,
        }
    }

    /// Steps from `from` to `to` in the direction of play (0 when equal), counting the wrap.
    pub fn distance(&self, from: usize, to: usize, backward: bool) -> usize {
        let n = self.len().max(1) as i64;
        let d = if backward { from as i64 - to as i64 } else { to as i64 - from as i64 };
        d.rem_euclid(n) as usize
    }

    /// The clock time to use on arriving at position `k` without having played through its interval: its start
    /// going forward, just before its end going backward.
    pub fn arrival_time(&self, k: usize, backward: bool) -> f64 {
        if !backward {
            return self.time(k);
        }
        let (a, b) = (self.time(k), self.interval_end(k));
        if b > a { b - (b - a) * 1e-6 } else { a }
    }
}

/// Playback clock state. Kept on the session so commands, the CLI and the window share it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Playback {
    pub playing: bool,
    /// Play toward earlier times (F3D Ctrl + Shift + Space, `toggle_animation_backward`).
    pub backward: bool,
    /// F3D `--animation-speed-factor`: timeline time per second of wall time. Negative plays backward.
    pub speed: f64,
    /// Wrap at either end (F3D always loops); without it playback stops at the end.
    #[serde(rename = "loop")]
    pub looping: bool,
    /// F3D `--frame-rate`: ticks per second in the window, and the frame duration of groups without solver times.
    pub frame_rate: f64,
    /// The clock time, `None` until the first snapshot is placed on a timeline.
    pub time: Option<f64>,
}

impl Default for Playback {
    fn default() -> Self {
        Self { playing: false, backward: false, speed: 1.0, looping: true, frame_rate: 30.0, time: None }
    }
}

impl Playback {
    /// Timeline time per second of wall time, signed by the direction.
    pub fn rate(&self) -> f64 {
        if self.backward { -self.speed } else { self.speed }
    }

    /// The clock time, or the start of position `current` when it has not been set or lies outside that interval.
    pub fn time_in(&self, tl: &Timeline, current: usize) -> f64 {
        match self.time {
            Some(t) if !tl.is_empty() && tl.frame_at(t) == current => t,
            _ if tl.is_empty() => 0.0,
            _ => tl.time(current),
        }
    }

    /// Advance the clock by `dt` seconds of wall time from position `current` and return the position to show. With
    /// `looping` the time wraps; otherwise it stops at the last (or, backward, the first) snapshot and pauses.
    pub fn advance(&mut self, tl: &Timeline, current: usize, dt: f64) -> usize {
        if tl.len() < 2 {
            self.time = Some(tl.start());
            return 0;
        }
        let t = self.time_in(tl, current) + dt.max(0.0) * self.rate();
        let t = if self.looping {
            tl.wrap(t)
        } else if t >= tl.last_time() {
            self.playing &= self.rate() < 0.0 && t > tl.last_time();
            tl.last_time()
        } else if t <= tl.start() {
            self.playing &= self.rate() > 0.0;
            tl.start()
        } else {
            t
        };
        self.time = Some(t);
        tl.frame_at(t)
    }

    /// Keep the clock inside the interval of the group just loaded, so stepping by hand moves the clock too.
    pub(crate) fn sync_to(&mut self, tl: &Timeline, group: Option<usize>) {
        match group.and_then(|g| tl.position(g)) {
            Some(k) => self.time = Some(self.time_in(tl, k)),
            None => self.time = None,
        }
    }
}

impl Session {
    /// The timeline of the loaded file groups.
    pub fn timeline(&self) -> Timeline {
        Timeline::from_groups(&self.groups, self.playback.frame_rate)
    }

    /// A counter that changes whenever a load installs a new scene, the file groups change or the filter pipeline is
    /// edited. Background loads prepared under another value are stale and must not be applied.
    pub fn load_epoch(&self) -> u64 {
        self.load_epoch
    }

    pub(crate) fn animation_status(&self) -> Value {
        let tl = self.timeline();
        let current = self.groups.current().and_then(|g| tl.position(g));
        let p = self.playback;
        let mut v = json!({
            "playing": p.playing,
            "backward": p.backward,
            "speed": p.speed,
            "loop": p.looping,
            "frame_rate": p.frame_rate,
            "time": current.map(|k| p.time_in(&tl, k)),
            "solver_time": tl.solver_time(),
            "frames": tl.len(),
            "frame": current,
            "range": if tl.is_empty() { Value::Null } else { json!([tl.start(), tl.end()]) },
        });
        if let Some(frame) = self.groups.current_frame() {
            v["snapshot_time"] = json!(frame.time);
        }
        v
    }

    pub(crate) fn set_animation(&mut self, p: &Value) -> Result<Value, CommandError> {
        let mut next = self.playback;
        let bool_param = |k: &str| -> Result<Option<bool>, CommandError> {
            p.get(k)
                .map(|v| v.as_bool().ok_or_else(|| CommandError::params(format!("{k} must be a boolean"))))
                .transpose()
        };
        let num_param = |k: &str| -> Result<Option<f64>, CommandError> {
            p.get(k)
                .map(|v| {
                    v.as_f64()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| CommandError::params(format!("{k} must be a number")))
                })
                .transpose()
        };
        if let Some(b) = bool_param("playing")? {
            next.playing = b;
        }
        if let Some(b) = bool_param("backward")? {
            next.backward = b;
        }
        if let Some(b) = bool_param("loop")? {
            next.looping = b;
        }
        if let Some(s) = num_param("speed")? {
            next.speed = s;
        }
        if let Some(r) = num_param("frame_rate")? {
            if r <= 0.0 {
                return Err(CommandError::params("frame_rate must be a positive number"));
            }
            next.frame_rate = r;
        }
        let rate_changed = next.frame_rate != self.playback.frame_rate;
        self.playback = next;
        if rate_changed {
            let tl = self.timeline();
            let current = self.groups.current();
            self.playback.sync_to(&tl, current);
        }
        Ok(self.animation_status())
    }

    /// F3D `toggle_animation` / `toggle_animation_backward`: stop when playing, else play in the given direction.
    pub(crate) fn toggle_animation(&mut self, backward: bool) -> Value {
        if self.playback.playing {
            self.playback.playing = false;
        } else if self.timeline().len() >= 2 {
            self.playback.playing = true;
            self.playback.backward = backward;
        }
        self.animation_status()
    }

    /// Load timeline position `k` with the clock at `time`, keeping the camera. Reports whether a load happened.
    fn show_frame(&mut self, tl: &Timeline, k: usize, time: f64) -> Result<Value, CommandError> {
        let previous = self.playback.time;
        self.playback.time = Some(time);
        let group = tl.group(k);
        if self.groups.current() == Some(group) {
            let mut status = self.animation_status();
            status["loaded"] = json!(false);
            return Ok(status);
        }
        match self.load_file_group(Some(group), true) {
            Ok(stats) => {
                let mut status = self.animation_status();
                status["loaded"] = json!(true);
                status["stats"] = stats;
                Ok(status)
            }
            Err(e) => {
                self.playback.time = previous;
                Err(e)
            }
        }
    }

    fn require_timeline(&self) -> Result<(Timeline, usize), CommandError> {
        let tl = self.timeline();
        if tl.is_empty() {
            return Err(CommandError::new("not_found", "no file groups are loaded"));
        }
        let current = self.groups.current().and_then(|g| tl.position(g)).unwrap_or(0);
        Ok((tl, current))
    }

    /// F3D `--animation-time`: show the snapshot at `time` (clamped to the timeline).
    pub(crate) fn seek_time(&mut self, p: &Value) -> Result<Value, CommandError> {
        let t = p
            .get("time")
            .and_then(Value::as_f64)
            .filter(|t| t.is_finite())
            .ok_or_else(|| CommandError::params("time is required and must be a number"))?;
        let (tl, _) = self.require_timeline()?;
        let clamped = t.clamp(tl.start(), tl.last_time());
        if clamped != t {
            log::warn!("animation time {t} is outside of [{}, {}], using {clamped}", tl.start(), tl.last_time());
        }
        self.show_frame(&tl, tl.frame_at(clamped), clamped)
    }

    /// F3D `jump_to_frame`, by snapshot: `relative` steps from the current one (wrapping when looping), otherwise an
    /// index from the start, or from the end when negative (-1 is the last).
    pub(crate) fn jump_to_frame(&mut self, p: &Value) -> Result<Value, CommandError> {
        let frame = p
            .get("frame")
            .and_then(Value::as_i64)
            .ok_or_else(|| CommandError::params("frame is required and must be an integer"))?;
        let relative = p.get("relative").and_then(Value::as_bool).unwrap_or(false);
        let (tl, current) = self.require_timeline()?;
        let n = tl.len() as i64;
        let k = if relative {
            let k = current as i64 + frame;
            if self.playback.looping { k.rem_euclid(n) } else { k.clamp(0, n - 1) }
        } else if frame >= 0 {
            frame.min(n - 1)
        } else {
            (n + frame).max(0)
        };
        let k = k as usize;
        self.show_frame(&tl, k, tl.time(k))
    }

    /// Advance the clock by `seconds` of wall time, as playing would, and show the snapshot it reaches.
    pub(crate) fn advance_animation(&mut self, p: &Value) -> Result<Value, CommandError> {
        let dt = p
            .get("seconds")
            .and_then(Value::as_f64)
            .filter(|t| t.is_finite() && *t >= 0.0)
            .ok_or_else(|| CommandError::params("seconds is required and must be a number >= 0"))?;
        let (tl, current) = self.require_timeline()?;
        let mut clock = self.playback;
        clock.playing = true;
        let k = clock.advance(&tl, current, dt);
        let stopped = !clock.playing;
        let mut out = self.show_frame(&tl, k, clock.time.unwrap_or_else(|| tl.time(k)))?;
        out["ended"] = json!(stopped);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tl() -> Timeline {
        Timeline::from_times(vec![0.0, 1.0, 3.0, 4.5])
    }

    #[test]
    fn frame_lookup_holds_each_snapshot_until_the_next() {
        let tl = tl();
        assert_eq!(tl.end(), 6.0, "the last snapshot lasts the mean interval");
        let at: Vec<usize> = [-1.0, 0.0, 0.99, 1.0, 2.9, 3.0, 4.5, 9.0].iter().map(|&t| tl.frame_at(t)).collect();
        assert_eq!(at, [0, 0, 0, 1, 1, 2, 3, 3]);
        assert_eq!(tl.wrap(6.0), 0.0);
        assert_eq!(tl.wrap(7.5), 1.5);
        assert_eq!(tl.wrap(-0.5), 5.5);
        assert_eq!(tl.step(3, false, true), Some(0));
        assert_eq!(tl.step(0, true, true), Some(3));
        assert_eq!(tl.step(3, false, false), None);
        assert_eq!(tl.distance(3, 1, false), 2);
        assert_eq!(tl.distance(1, 3, true), 2);
        let back = tl.arrival_time(1, true);
        assert!(back < 3.0 && tl.frame_at(back) == 1);
    }

    #[test]
    fn clock_maps_wall_time_to_solver_time_with_speed_and_looping() {
        let tl = tl();
        let mut p = Playback { playing: true, ..Default::default() };
        assert_eq!(p.advance(&tl, 0, 0.5), 0);
        assert_eq!(p.advance(&tl, 0, 0.5), 1, "one second of wall time is one unit of solver time");
        assert_eq!(p.time, Some(1.0));
        p.speed = 2.0;
        assert_eq!(p.advance(&tl, 1, 1.0), 2, "speed 2 covers two units per second");
        assert_eq!(p.advance(&tl, 2, 0.75), 3);
        assert_eq!(p.time, Some(4.5));
        assert_eq!(p.advance(&tl, 3, 0.75), 0, "looping wraps past the end of the last interval");
        assert_eq!(p.time, Some(0.0));
        assert_eq!(p.advance(&tl, 0, 3.5), 1, "a wrap that overshoots lands inside the next loop");
        assert_eq!(p.time, Some(1.0));
        p.time = Some(0.0);
        p.backward = true;
        p.speed = 1.0;
        assert_eq!(p.advance(&tl, 0, 0.5), 3, "backward wraps to the last snapshot");
        assert_eq!(p.time, Some(5.5));
        assert!(p.playing);
    }

    #[test]
    fn clock_stops_at_the_ends_without_looping() {
        let tl = tl();
        let mut p = Playback { playing: true, looping: false, ..Default::default() };
        assert_eq!(p.advance(&tl, 0, 10.0), 3);
        assert_eq!(p.time, Some(4.5));
        assert!(!p.playing);
        p.playing = true;
        p.speed = -1.0;
        assert_eq!(p.advance(&tl, 3, 2.5), 1);
        assert!(p.playing);
        assert_eq!(p.advance(&tl, 1, 10.0), 0);
        assert_eq!(p.time, Some(0.0));
        assert!(!p.playing);
        let single = Timeline::from_times(vec![2.0]);
        assert_eq!(p.advance(&single, 0, 1.0), 0);
        assert_eq!(p.time, Some(2.0));
    }

    #[test]
    fn a_stale_clock_time_restarts_at_the_current_snapshot() {
        let tl = tl();
        let mut p = Playback { time: Some(0.5), ..Default::default() };
        assert_eq!(p.time_in(&tl, 2), 3.0);
        assert_eq!(p.advance(&tl, 2, 0.5), 2);
        assert_eq!(p.time, Some(3.5));
    }
}
