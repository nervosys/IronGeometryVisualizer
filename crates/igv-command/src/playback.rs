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
    /// Someone chose `frame_rate`. Until then the window plays animations at the display's rate.
    #[serde(skip)]
    pub frame_rate_set: bool,
    /// The clock time, `None` until the first snapshot is placed on a timeline.
    pub time: Option<f64>,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            playing: false,
            backward: false,
            speed: 1.0,
            looping: true,
            frame_rate: 30.0,
            frame_rate_set: false,
            time: None,
        }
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

    /// True when playback drives embedded document animation clips (e.g. glTF/GLB) rather than multi-group snapshots.
    pub fn uses_scene_animation(&self) -> bool {
        self.scene.has_animations() && self.timeline().len() < 2
    }

    /// Active document animation clip indices resolved from `options.animation_indices`.
    pub fn active_animation_clips(&self) -> Vec<usize> {
        self.scene.resolve_animation_indices(&self.options.animation_indices)
    }

    /// `(start, end)` time range across the currently active document animation clips.
    pub fn scene_animation_range(&self) -> Option<(f64, f64)> {
        let active = self.active_animation_clips();
        self.scene.animation_range(&active)
    }

    /// Evaluate the active document animation clips at `time` (seconds), updating instances and animated cameras.
    pub fn apply_scene_animation(&mut self, time: f64) -> bool {
        let active = self.active_animation_clips();
        let evaluated = self.scene.evaluate_animation(&active, time);
        if evaluated {
            if let Some(idx) = self.options.camera_index
                && let Some(sc) = self.scene.cameras.get(idx as usize).filter(|c| c.node.is_some())
            {
                let volumes = self.options.volume && !self.options.raytracing;
                let bounds = match self.bounds_cache {
                    Some((rev, v, b)) if rev == self.scene.revision && v == volumes => b,
                    _ => self.view_bounds(),
                };
                self.bounds_cache = Some((self.scene.revision, volumes, bounds));
                self.camera = sc.to_camera(&bounds);
            }
            self.playback.time = Some(time);
            self.last_frame = None;
        }
        evaluated
    }

    /// Advance a document animation in-place by `dt` seconds of wall time (used by the window player and commands).
    /// Returns `Some((status, ended))` when scene animation is active.
    pub fn advance_scene_animation(&mut self, dt: f64) -> Option<(Value, bool)> {
        if !self.uses_scene_animation() {
            return None;
        }
        let (lo, hi) = self.scene_animation_range()?;
        let span = hi - lo;
        let cur = self.playback.time.unwrap_or(lo).clamp(lo, hi);
        let rate = self.playback.rate();
        let mut ended = false;
        let next = if span <= 0.0 {
            lo
        } else {
            let raw = cur + dt.max(0.0) * rate;
            if self.playback.looping {
                lo + (raw - lo).rem_euclid(span)
            } else if raw >= hi {
                if rate > 0.0 {
                    self.playback.playing = false;
                    ended = true;
                }
                hi
            } else if raw <= lo {
                if rate < 0.0 {
                    self.playback.playing = false;
                    ended = true;
                }
                lo
            } else {
                raw
            }
        };
        self.apply_scene_animation(next);
        let mut status = self.animation_status();
        status["loaded"] = json!(true);
        status["ended"] = json!(ended);
        Some((status, ended))
    }

    /// F3D `cycle_animation` (key W): cycle document animations `0 -> 1 -> ... -> N-1 -> all (-1) -> none -> 0`.
    pub(crate) fn cycle_animation(&mut self) -> Value {
        let n = self.scene.animations.len();
        if n == 0 {
            return json!({
                "animations": 0,
                "animation_indices": self.options.animation_indices,
                "active": [],
                "names": [],
                "text": "No animation available",
            });
        }
        let next: Vec<i32> = match self.options.animation_indices.as_slice() {
            [] => vec![0],
            [-1] => Vec::new(),
            [k] if *k >= 0 && (*k as usize) + 1 < n => vec![*k + 1],
            [k] if *k >= 0 => {
                if n > 1 {
                    vec![-1]
                } else {
                    Vec::new()
                }
            }
            _ => vec![0],
        };
        self.options.animation_indices = next;
        let active = self.active_animation_clips();
        let t = self.playback.time.unwrap_or(0.0);
        self.apply_scene_animation(t);
        let names: Vec<&str> =
            active.iter().filter_map(|&i| self.scene.animations.get(i).map(|a| a.name.as_str())).collect();
        let text = if active.is_empty() {
            "Animation: none".to_string()
        } else if self.options.animation_indices == [-1] {
            format!("Animation: all ({})", names.join(", "))
        } else {
            format!("Animation {}: {}", active[0], names.join(", "))
        };
        json!({
            "animations": n,
            "animation_indices": self.options.animation_indices,
            "active": active,
            "names": names,
            "text": text,
        })
    }

    /// A counter that changes whenever a load installs a new scene, the file groups change or the filter pipeline is
    /// edited. Background loads prepared under another value are stale and must not be applied.
    pub fn load_epoch(&self) -> u64 {
        self.load_epoch
    }

    pub(crate) fn animation_status(&self) -> Value {
        let p = self.playback;
        if self.uses_scene_animation() {
            let active = self.active_animation_clips();
            let range = self.scene.animation_range(&active);
            let kfs = self.scene.animation_keyframes(&active);
            let fps = if p.frame_rate.is_finite() && p.frame_rate > 0.0 { p.frame_rate } else { 30.0 };
            let (frames, frame, cur_time) = match range {
                Some((lo, hi)) => {
                    let t = p.time.unwrap_or(lo).clamp(lo, hi);
                    let count = (((hi - lo) * fps).floor() as usize).saturating_add(1).max(1);
                    let cur = (((t - lo) * fps).round().max(0.0) as usize).min(count - 1);
                    (count, Some(cur), Some(t))
                }
                None => (0, None, p.time),
            };
            return json!({
                "mode": "scene",
                "playing": p.playing,
                "backward": p.backward,
                "speed": p.speed,
                "loop": p.looping,
                "frame_rate": p.frame_rate,
                "time": cur_time,
                "solver_time": false,
                "frames": frames,
                "frame": frame,
                "range": range.map_or(Value::Null, |(lo, hi)| json!([lo, hi])),
                "animations": self.scene.animations.len(),
                "animation_indices": self.options.animation_indices,
                "active_animations": active,
                "keyframes": kfs.len(),
            });
        }
        let tl = self.timeline();
        let current = self.groups.current().and_then(|g| tl.position(g));
        let mut v = json!({
            "mode": "snapshots",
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
            next.frame_rate_set = true;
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
        } else if self.timeline().len() >= 2
            || (self.uses_scene_animation() && self.scene_animation_range().is_some_and(|(lo, hi)| hi > lo))
        {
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

    /// F3D `--animation-time`: show the snapshot or document animation pose at `time` (clamped to the range).
    pub(crate) fn seek_time(&mut self, p: &Value) -> Result<Value, CommandError> {
        let t = p
            .get("time")
            .and_then(Value::as_f64)
            .filter(|t| t.is_finite())
            .ok_or_else(|| CommandError::params("time is required and must be a number"))?;
        if self.uses_scene_animation() {
            let (lo, hi) = self
                .scene_animation_range()
                .ok_or_else(|| CommandError::new("not_found", "no active scene animations"))?;
            let clamped = t.clamp(lo, hi);
            if clamped != t {
                log::warn!("animation time {t} is outside of [{lo}, {hi}], using {clamped}");
            }
            self.apply_scene_animation(clamped);
            let mut status = self.animation_status();
            status["loaded"] = json!(true);
            return Ok(status);
        }
        let (tl, _) = self.require_timeline()?;
        let clamped = t.clamp(tl.start(), tl.last_time());
        if clamped != t {
            log::warn!("animation time {t} is outside of [{}, {}], using {clamped}", tl.start(), tl.last_time());
        }
        self.show_frame(&tl, tl.frame_at(clamped), clamped)
    }

    /// F3D `jump_to_frame`: steps by snapshot (or frame at `--frame-rate` for document animation clips).
    pub(crate) fn jump_to_frame(&mut self, p: &Value) -> Result<Value, CommandError> {
        let frame = p
            .get("frame")
            .and_then(Value::as_i64)
            .ok_or_else(|| CommandError::params("frame is required and must be an integer"))?;
        let relative = p.get("relative").and_then(Value::as_bool).unwrap_or(false);
        if self.uses_scene_animation() {
            let (lo, hi) = self
                .scene_animation_range()
                .ok_or_else(|| CommandError::new("not_found", "no active scene animations"))?;
            let fps = if self.playback.frame_rate.is_finite() && self.playback.frame_rate > 0.0 {
                self.playback.frame_rate
            } else {
                30.0
            };
            let n = ((((hi - lo) * fps).floor() as usize).saturating_add(1).max(1)) as i64;
            let cur_t = self.playback.time.unwrap_or(lo).clamp(lo, hi);
            let current = (((cur_t - lo) * fps).round().max(0.0) as i64).min(n - 1);
            let k = if relative {
                let target = current + frame;
                if self.playback.looping { target.rem_euclid(n) } else { target.clamp(0, n - 1) }
            } else if frame >= 0 {
                frame.min(n - 1)
            } else {
                (n + frame).max(0)
            };
            let t = (lo + k as f64 / fps).min(hi);
            self.apply_scene_animation(t);
            let mut status = self.animation_status();
            status["loaded"] = json!(true);
            return Ok(status);
        }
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

    /// Add a camera walk to the scene, make it the camera, and show its start.
    pub(crate) fn camera_walk(&mut self, p: &Value) -> Result<Value, CommandError> {
        let text = match (p.get("path").and_then(Value::as_str), p.get("walk")) {
            (Some(path), None) => {
                std::fs::read_to_string(path).map_err(|e| CommandError::new("io_error", format!("{path}: {e}")))?
            }
            (None, Some(walk)) => walk.to_string(),
            _ => return Err(CommandError::params("give either path or walk")),
        };
        if self.timeline().len() >= 2 {
            return Err(CommandError::new("unsupported", "a walk through a file series is not supported yet"));
        }
        let up = self.options.up.vector();
        let add = igv_scene::walk::Walk::from_json(&text).and_then(|w| w.add_to(&mut self.scene, up));
        let (camera, clip) = add.map_err(|e| CommandError::params(format!("camera walk: {e}")))?;
        // Clips that play already go on playing. The default, 0, may be the walk itself.
        let mut clips = self.active_animation_clips();
        if !clips.contains(&clip) {
            clips.push(clip);
        }
        self.options.animation_indices = clips.iter().map(|&c| c as i32).collect();
        self.options.camera_index = Some(camera as u32);
        self.options.burn_on_click = true;
        self.apply_scene_animation(0.0);
        let duration = self.scene.animations[clip].duration;
        Ok(json!({"camera_index": camera, "animation_index": clip, "duration": duration}))
    }

    /// F3D `jump_to_keyframe`: jump to a keyframe timestamp of the active document animation clip(s) (or snapshot
    /// frame when no document animations are present).
    pub(crate) fn jump_to_keyframe(&mut self, p: &Value) -> Result<Value, CommandError> {
        let keyframe = p
            .get("keyframe")
            .and_then(Value::as_i64)
            .ok_or_else(|| CommandError::params("keyframe is required and must be an integer"))?;
        let relative = p.get("relative").and_then(Value::as_bool).unwrap_or(false);
        if self.uses_scene_animation() {
            let active = self.active_animation_clips();
            let kfs = self.scene.animation_keyframes(&active);
            if kfs.is_empty() {
                return Err(CommandError::new("not_found", "no keyframes in active animation"));
            }
            let n = kfs.len() as i64;
            let cur_t = self.playback.time.unwrap_or(kfs[0]);
            let current = kfs.partition_point(|&t| t <= cur_t + 1e-9).saturating_sub(1) as i64;
            let k = if relative {
                let target = current + keyframe;
                if self.playback.looping { target.rem_euclid(n) } else { target.clamp(0, n - 1) }
            } else if keyframe >= 0 {
                keyframe.min(n - 1)
            } else {
                (n + keyframe).max(0)
            };
            let idx = k as usize;
            self.apply_scene_animation(kfs[idx]);
            let mut status = self.animation_status();
            status["keyframe"] = json!(idx);
            status["keyframes"] = json!(kfs.len());
            status["loaded"] = json!(true);
            return Ok(status);
        }
        self.jump_to_frame(&json!({"frame": keyframe, "relative": relative}))
    }

    /// Advance the clock by `seconds` of wall time, as playing would, and show the snapshot or pose it reaches.
    pub(crate) fn advance_animation(&mut self, p: &Value) -> Result<Value, CommandError> {
        let dt = p
            .get("seconds")
            .and_then(Value::as_f64)
            .filter(|t| t.is_finite() && *t >= 0.0)
            .ok_or_else(|| CommandError::params("seconds is required and must be a number >= 0"))?;
        if let Some((status, _)) = self.advance_scene_animation(dt) {
            return Ok(status);
        }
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

    /// `point_history` puts a cloud with GPS times on the timeline, given before the load or after it, also when the
    /// load runs in the background.
    #[test]
    fn point_history_plays_a_cloud_by_its_times() {
        use igv_scene::{FormatInfo, LoadError, Loader, PointData, ScalarArray, ScalarLocation, Scene};
        struct Survey;
        impl Loader for Survey {
            fn load(&self, _: &std::path::Path) -> Result<Scene, LoadError> {
                let mut s = Scene::new("survey");
                s.add_points(PointData {
                    positions: vec![[2.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0]],
                    scalars: vec![ScalarArray {
                        name: "GpsTime".into(),
                        location: ScalarLocation::Point,
                        components: 1,
                        values: vec![20.0, 0.0, 10.0],
                        units: None,
                    }],
                    ..Default::default()
                });
                Ok(s)
            }
            fn formats(&self) -> Vec<FormatInfo> {
                Vec::new()
            }
        }
        let history = json!({"options": {"point_history": 1.0}});
        let session = || Session::new(std::sync::Arc::new(Survey));
        let check = |s: &mut Session, how: &str| {
            assert!(s.uses_scene_animation(), "{how}");
            for (time, want) in [(0.0, 0..1), (10.5, 1..2), (20.0, 2..3)] {
                s.execute("seek_time", json!({"time": time})).unwrap();
                assert_eq!(s.scene.shown_points(0, s.options.point_history), want, "{how}, at {time} s");
            }
        };

        let mut s = session();
        s.execute("open", json!({"path": "a.las"})).unwrap();
        assert!(!s.uses_scene_animation(), "a plain load keeps the cloud as it is");
        assert_eq!(s.scene.points[0].positions[0][0], 2.0);
        s.execute("set_options", history.clone()).unwrap();
        check(&mut s, "after the load");

        let mut s = session();
        s.execute("set_options", history.clone()).unwrap();
        s.execute("open", json!({"path": "a.las"})).unwrap();
        check(&mut s, "before the load");

        let mut s = session();
        s.execute("set_options", history).unwrap();
        let load = s.file_load().command("open", json!({"path": "a.las"})).unwrap();
        s.finish_file_load(load);
        check(&mut s, "in the background");
    }

    #[test]
    fn document_animation_cameras_and_reader_options_commands() {
        use igv_scene::{
            AnimationChannel, AnimationClip, ChannelPath, FormatInfo, Interpolation, LoadError, Loader, MeshData,
            Projection, Scene, SceneCamera, SceneNode,
        };
        use std::collections::BTreeMap;
        use std::path::Path;
        use std::sync::{Arc, Mutex};

        struct AnimLoader(Arc<Mutex<BTreeMap<String, String>>>);
        impl Loader for AnimLoader {
            fn load(&self, _path: &Path) -> Result<Scene, LoadError> {
                self.load_with_options(_path, None, &BTreeMap::new())
            }
            fn load_with_options(
                &self,
                _path: &Path,
                _format: Option<&str>,
                reader_options: &BTreeMap<String, String>,
            ) -> Result<Scene, LoadError> {
                *self.0.lock().unwrap() = reader_options.clone();
                let mut s = Scene::new("anim");
                let i0 = s.add_mesh(
                    MeshData {
                        name: "box".into(),
                        positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                        indices: vec![0, 1, 2],
                        ..Default::default()
                    },
                    None,
                );
                s.cameras.push(SceneCamera {
                    name: "persp".into(),
                    node: Some(1),
                    orthographic: false,
                    fov_y_deg: 40.0,
                    ortho_height: 2.0,
                    znear: 0.01,
                    zfar: Some(100.0),
                    world_transform: glam::DMat4::from_translation(glam::DVec3::new(0.0, 0.0, 5.0)).to_cols_array(),
                });
                s.cameras.push(SceneCamera {
                    name: "ortho".into(),
                    node: None,
                    orthographic: true,
                    fov_y_deg: 45.0,
                    ortho_height: 4.0,
                    znear: 0.01,
                    zfar: Some(100.0),
                    world_transform: glam::DMat4::from_translation(glam::DVec3::new(0.0, 0.0, 5.0)).to_cols_array(),
                });
                s.nodes = vec![
                    SceneNode { name: "box".into(), instances: vec![i0], ..Default::default() },
                    SceneNode {
                        name: "cam".into(),
                        translation: [0.0, 0.0, 5.0],
                        camera: Some(0),
                        ..Default::default()
                    },
                ];
                s.animations.push(AnimationClip {
                    name: "slide".into(),
                    duration: 2.0,
                    channels: vec![
                        AnimationChannel {
                            node: 0,
                            path: ChannelPath::Translation,
                            interpolation: Interpolation::Linear,
                            times: vec![0.0, 1.0, 2.0],
                            values: vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 4.0, 0.0, 0.0],
                        },
                        AnimationChannel {
                            node: 1,
                            path: ChannelPath::Translation,
                            interpolation: Interpolation::Linear,
                            times: vec![0.0, 2.0],
                            values: vec![0.0, 0.0, 5.0, 0.0, 0.0, 9.0],
                        },
                    ],
                });
                s.animations.push(AnimationClip {
                    name: "lift".into(),
                    duration: 1.0,
                    channels: vec![AnimationChannel {
                        node: 0,
                        path: ChannelPath::Translation,
                        interpolation: Interpolation::Linear,
                        times: vec![0.0, 1.0],
                        values: vec![0.0, 0.0, 0.0, 0.0, 3.0, 0.0],
                    }],
                });
                Ok(s)
            }
            fn formats(&self) -> Vec<FormatInfo> {
                vec![]
            }
        }

        let seen_opts = Arc::new(Mutex::new(BTreeMap::new()));
        let mut s = Session::new(Arc::new(AnimLoader(seen_opts.clone())));

        // Reader options via set_reader_option, set (F3D -D path), and script.
        s.execute("set_reader_option", json!({"option": "OCCT.read_wire", "value": false})).unwrap();
        s.execute("set", json!({"option": "OCCT.linear_deflection", "value": "0.05"})).unwrap();
        s.execute("set_options", json!({"options": {"camera_index": 0}})).unwrap();
        s.execute("open", json!({"path": "anim.glb"})).unwrap();
        assert_eq!(seen_opts.lock().unwrap().get("OCCT.read_wire").map(String::as_str), Some("false"));
        assert_eq!(seen_opts.lock().unwrap().get("OCCT.linear_deflection").map(String::as_str), Some("0.05"));

        // Camera 0 selected on load; switching to camera 1 activates orthographic projection.
        assert_eq!(s.camera.projection, Projection::Perspective { fov_y_deg: 40.0 });
        assert!((s.camera.eye[2] - 5.0).abs() < 1e-6);
        s.execute("set_options", json!({"options": {"camera_index": 1}})).unwrap();
        assert_eq!(s.camera.projection, Projection::Orthographic { height: 4.0 });
        s.execute("set_options", json!({"options": {"camera_index": 0}})).unwrap();

        // Seek & animated camera + keyframe jumps.
        assert!(s.uses_scene_animation());
        s.execute("seek_time", json!({"time": 1.0})).unwrap();
        assert!((s.scene.instances[0].transform[12] - 2.0).abs() < 1e-6);
        assert!((s.camera.eye[2] - 7.0).abs() < 1e-6, "animated camera follows clip");

        let kf = s.execute("jump_to_keyframe", json!({"keyframe": 2})).unwrap();
        assert_eq!(kf["keyframe"], 2);
        assert!((s.scene.instances[0].transform[12] - 4.0).abs() < 1e-6);
        let kf_back = s.execute("jump_to_keyframe", json!({"keyframe": -1, "relative": true})).unwrap();
        assert_eq!(kf_back["keyframe"], 1);

        // Cycle animations: [0] -> [1] -> [-1] (all) -> [] (none) -> [0].
        assert_eq!(s.execute("cycle_animation", json!({})).unwrap()["animation_indices"], json!([1]));
        assert_eq!(s.execute("cycle_animation", json!({})).unwrap()["animation_indices"], json!([-1]));
        assert_eq!(s.execute("cycle_animation", json!({})).unwrap()["animation_indices"], json!([]));
        assert_eq!(s.scene.instances[0].transform[12], 0.0, "none restores rest pose");
        assert_eq!(s.execute("cycle_animation", json!({})).unwrap()["animation_indices"], json!([0]));

        // Toggle playback + advance + F3D script support.
        assert_eq!(s.execute("toggle_animation", json!({})).unwrap()["playing"], true);
        s.execute("advance_animation", json!({"seconds": 0.5})).unwrap();
        let script_out = s.run_script("set_reader_option STL.weld false\ncycle_animation\njump_to_keyframe 1").unwrap();
        assert_eq!(script_out["executed"], 3);
        assert_eq!(s.options.reader_options.get("STL.weld").map(String::as_str), Some("false"));
    }
}
