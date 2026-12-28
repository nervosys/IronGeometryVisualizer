//! Window playback: drives the session's playback clock from wall time and keeps the next snapshot loading in the
//! background, so playback does not stall on loads. Plain logic (no window), so it is tested on its own.
//!
//! Each tick advances the clock by the wall time since the last one. When the clock enters another snapshot, the
//! prefetched one is installed if it is the snapshot wanted, or lies between the current and the wanted one in the
//! direction of play (playback then slows to the load speed instead of skipping snapshots). Otherwise the clock holds
//! until a background load delivers. A load prepared before the session changed (the user stepped, dropped a file or
//! edited the filter pipeline) carries an old [`Session::load_epoch`] and is dropped, never applied.

use igv_command::{CommandError, FileLoad, PreparedFileLoad, Session, Timeline};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// A background load of one snapshot, tagged with the session state it was prepared from.
pub struct Fetched {
    pub group: usize,
    pub epoch: u64,
    pub result: Result<PreparedFileLoad, CommandError>,
}

/// Inputs to load file group `group` on a worker thread.
pub struct FetchRequest {
    pub group: usize,
    pub epoch: u64,
    load: FileLoad,
}

impl FetchRequest {
    /// Load the snapshot, keeping the camera. Runs the filter pipeline on the worker too.
    pub fn run(self) -> Fetched {
        let result = self.load.command("load_file_group", json!({"index": self.group, "keep_camera": true}));
        Fetched { group: self.group, epoch: self.epoch, result }
    }
}

/// What one tick asks the window to do.
#[derive(Default)]
pub struct Tick {
    /// A snapshot was installed; the load result.
    pub applied: Option<Value>,
    /// Start this background load.
    pub fetch: Option<FetchRequest>,
    /// Playback stopped because a snapshot failed to load.
    pub error: Option<CommandError>,
}

#[derive(Default)]
pub struct Player {
    last: Option<Instant>,
    /// The group and epoch of the load in flight.
    in_flight: Option<(usize, u64)>,
    ready: Option<Fetched>,
    /// The position and clock state wanted while the clock holds for a load, and the epoch they belong to.
    wanted: Option<(usize, igv_command::Playback, u64)>,
}

impl Player {
    /// Time between ticks while playing: `--frame-rate`, or the display's rate (in Hz) for animations, camera walks
    /// included, when no rate was chosen.
    pub fn period(session: &Session, display: Option<f64>) -> Duration {
        let p = &session.playback;
        let rate = display.filter(|_| !p.frame_rate_set && session.uses_scene_animation());
        Duration::from_secs_f64(1.0 / rate.unwrap_or(p.frame_rate).clamp(0.1, 1000.0))
    }

    /// When to tick after the tick due at `due` ran at `now`. Keeps the beat, unless a whole period was missed.
    pub fn next_tick(due: Instant, now: Instant, period: Duration) -> Instant {
        (due + period).max(now)
    }

    /// Keep the clock still (the window is busy with another file command).
    pub fn hold(&mut self, now: Instant) {
        if self.last.is_some() {
            self.last = Some(now);
        }
    }

    /// A background load finished. A stale one is dropped.
    pub fn arrived(&mut self, fetched: Fetched, session: &Session) {
        if self.in_flight.is_some_and(|(g, e)| g == fetched.group && e == fetched.epoch) {
            self.in_flight = None;
        }
        if fetched.epoch == session.load_epoch() {
            self.ready = Some(fetched);
        }
    }

    /// True while a background load is running.
    #[cfg(test)]
    pub fn loading(&self) -> bool {
        self.in_flight.is_some()
    }

    pub fn tick(&mut self, s: &mut Session, now: Instant) -> Tick {
        let mut out = Tick::default();
        if !s.playback.playing {
            self.last = None;
            self.wanted = None;
            return out;
        }
        let epoch = s.load_epoch();
        if self.ready.as_ref().is_some_and(|r| r.epoch != epoch) {
            self.ready = None;
        }
        if s.uses_scene_animation() {
            let dt = self.last.map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64());
            self.last = Some(now);
            let from = s.camera;
            s.options.motion = None;
            if let Some((status, _ended)) = s.advance_scene_animation(dt) {
                // Not over a pause, nor where a walk starts again.
                let per = 1.0 / (dt * s.playback.rate().abs()) as f32;
                let (exposure, readout) = (s.options.shutter * per, s.options.rolling_shutter * per);
                if (0.0..0.25).contains(&dt) && per.is_finite() && exposure + readout > 0.0 && from != s.camera {
                    s.options.motion = Some(igv_scene::Motion { from, exposure, readout });
                }
                out.applied = Some(status);
            } else {
                s.playback.playing = false;
                self.last = None;
            }
            return out;
        }
        let tl = s.timeline();
        let Some(cur) = s.groups.current().and_then(|g| tl.position(g)).filter(|_| tl.len() >= 2) else {
            s.playback.playing = false;
            self.last = None;
            return out;
        };
        let dt = self.last.map_or(0.0, |t| now.saturating_duration_since(t).as_secs_f64());
        self.last = Some(now);
        // A wanted snapshot from an earlier tick holds the clock; otherwise advance it.
        let (target, clock) = match self.wanted.take().filter(|w| w.2 == epoch) {
            Some((target, clock, _)) => (target, clock),
            None => {
                let mut clock = s.playback;
                let target = clock.advance(&tl, cur, dt);
                if target == cur {
                    s.playback = clock;
                    out.fetch = self.prefetch(s, &tl, cur);
                    return out;
                }
                (target, clock)
            }
        };
        let backward = clock.rate() < 0.0;
        if let Some(ready) = self.ready.take() {
            let useful = tl.position(ready.group).filter(|&p| {
                let d = tl.distance(cur, p, backward);
                d > 0 && d <= tl.distance(cur, target, backward)
            });
            if let Some(p) = useful {
                match ready.result {
                    Ok(prepared) => {
                        let applied = s.finish_file_load(prepared);
                        let mut now_clock = clock;
                        if p != target {
                            now_clock.time = Some(tl.arrival_time(p, backward));
                            now_clock.playing = true;
                        }
                        s.playback.time = now_clock.time;
                        s.playback.playing = now_clock.playing;
                        out.applied = Some(applied);
                        out.fetch = self.prefetch(s, &tl, p);
                    }
                    Err(e) => {
                        s.playback.playing = false;
                        out.error = Some(e);
                    }
                }
                return out;
            }
        }
        // Hold the clock until the wanted snapshot (or one before it) arrives.
        self.wanted = Some((target, clock, epoch));
        if self.in_flight.is_none() {
            out.fetch = Some(self.request(s, tl.group(target)));
        }
        out
    }

    /// Start loading the snapshot after `k` in the direction of play, unless it is loaded or loading.
    fn prefetch(&mut self, s: &Session, tl: &Timeline, k: usize) -> Option<FetchRequest> {
        let p = s.playback;
        let next = tl.group(tl.step(k, p.rate() < 0.0, p.looping)?);
        let have = self.ready.as_ref().is_some_and(|r| r.group == next && r.epoch == s.load_epoch());
        (!have && self.in_flight.is_none()).then(|| self.request(s, next))
    }

    fn request(&mut self, s: &Session, group: usize) -> FetchRequest {
        let epoch = s.load_epoch();
        self.in_flight = Some((group, epoch));
        FetchRequest { group, epoch, load: s.file_load() }
    }
}

/// The overlay line for the snapshot shown: its solver time and position, and the transport state while playing.
pub fn status_line(s: &Session) -> Option<String> {
    if s.uses_scene_animation() {
        let p = s.playback;
        let active = s.active_animation_clips();
        if !p.playing && p.time.is_none() {
            return None;
        }
        let t = p.time.unwrap_or(0.0);
        let clip_label = if active.is_empty() {
            "none".to_string()
        } else if s.options.animation_indices == [-1] {
            format!("all ({})", active.len())
        } else {
            format!("{}/{}", active[0] + 1, s.scene.animations.len())
        };
        let mut line = format!("animation {clip_label} t={t:.2}s");
        if p.playing {
            line += if p.rate() < 0.0 { ", playing backward" } else { ", playing" };
            if p.speed != 1.0 {
                line += &format!(" x{}", p.speed);
            }
        }
        return Some(line);
    }
    let tl = s.timeline();
    let k = s.groups.current().and_then(|g| tl.position(g))?;
    let p = s.playback;
    let mut line = match s.groups.current_frame() {
        Some(frame) => format!("time {} ({}/{})", frame.time, k + 1, tl.len()),
        None if p.playing && tl.len() >= 2 => format!("frame {}/{}", k + 1, tl.len()),
        None => return None,
    };
    if p.playing {
        line += if p.rate() < 0.0 { ", playing backward" } else { ", playing" };
        if p.speed != 1.0 {
            line += &format!(" x{}", p.speed);
        }
    }
    Some(line)
}

/// A toast for filters a load skipped (the `filters.skipped` list of a load result).
pub fn filter_warning(load: &Value) -> Option<String> {
    let skipped = load["filters"]["skipped"].as_array().filter(|s| !s.is_empty())?;
    let parts: Vec<String> = skipped
        .iter()
        .map(|f| {
            format!(
                "filter {} ({}): {}",
                f["index"],
                f["name"].as_str().unwrap_or("?"),
                f["message"].as_str().unwrap_or("")
            )
        })
        .collect();
    Some(format!("skipped on this snapshot: {}", parts.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::{FormatInfo, LoadError, Loader, MeshData, Scene};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    #[test]
    fn animations_play_at_the_display_rate_unless_one_is_chosen() {
        let ms = |s: &Session, hz| (Player::period(s, hz).as_secs_f64() * 1e3).round();
        let mut s = Session::new(Arc::new(Snapshots));
        assert_eq!(ms(&s, Some(100.0)), 33.0, "files keep their own rate");
        s.execute("open", serde_json::json!({"path": "a.stl"})).unwrap();
        s.execute("camera_walk", serde_json::json!({"walk": {"waypoints": [[0, 0, 1], [0, 0, 9]]}})).unwrap();
        assert!(s.uses_scene_animation());
        assert_eq!((ms(&s, Some(100.0)), ms(&s, None)), (10.0, 33.0));
        s.execute("set_animation", serde_json::json!({"frame_rate": 30})).unwrap();
        assert_eq!(ms(&s, Some(100.0)), 33.0);

        // Ticks that run a little late do not slow playback down; missed ones are not made up for.
        let (t, p) = (Instant::now(), Duration::from_millis(10));
        assert_eq!(Player::next_tick(t, t + p / 5, p), t + p);
        assert_eq!(Player::next_tick(t, t + p * 5, p), t + p * 5);
    }

    #[test]
    fn a_walk_is_blurred_by_how_far_the_camera_came() {
        let mut s = Session::new(Arc::new(Snapshots));
        s.execute("open", serde_json::json!({"path": "a.stl"})).unwrap();
        s.execute("camera_walk", serde_json::json!({"walk": {"waypoints": [[0, 0, 1], [0, 0, 9]]}})).unwrap();
        s.playback.playing = true;
        let (mut player, t, ms) = (Player::default(), Instant::now(), Duration::from_millis);
        player.tick(&mut s, t);
        player.tick(&mut s, t + ms(20));
        assert_eq!(s.options.motion, None, "not asked for");
        s.options.shutter = 0.01;
        s.options.rolling_shutter = 0.005;
        let from = s.camera;
        player.tick(&mut s, t + ms(40));
        let m = s.options.motion.expect("the camera moves");
        assert_eq!(m.from, from);
        assert!((m.exposure - 0.5).abs() < 1e-4 && (m.readout - 0.25).abs() < 1e-4, "{m:?}");
        // A hitch is not a movement.
        player.tick(&mut s, t + ms(640));
        assert_eq!(s.options.motion, None);
    }

    struct Snapshots;

    impl Loader for Snapshots {
        fn load(&self, path: &Path) -> Result<Scene, LoadError> {
            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
            if stem == "broken" {
                return Err(LoadError::NotFound(stem));
            }
            let mut s = Scene::new(stem);
            s.add_mesh(
                MeshData {
                    positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                },
                None,
            );
            Ok(s)
        }

        fn formats(&self) -> Vec<FormatInfo> {
            Vec::new()
        }
    }

    struct Manifest(PathBuf);

    impl Drop for Manifest {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A session showing the first of four snapshots at solver times 0, 1, 2, 3.
    fn session(test: &str, names: [&str; 4]) -> (Session, Manifest) {
        let files: Vec<Value> = names.iter().enumerate().map(|(i, n)| json!({"name": n, "time": i})).collect();
        let path = std::env::temp_dir().join(format!("igv-app-{test}-{}.series", std::process::id()));
        std::fs::write(&path, json!({"file-series-version": "1.0", "files": files}).to_string()).unwrap();
        let mut s = Session::new(Arc::new(Snapshots));
        s.execute("open", json!({"path": path})).unwrap();
        (s, Manifest(path))
    }

    fn shown(s: &Session) -> String {
        s.scene.name.clone()
    }

    fn run(player: &mut Player, s: &mut Session, fetch: Option<FetchRequest>) {
        if let Some(f) = fetch {
            player.arrived(f.run(), s);
        }
    }

    #[test]
    fn playback_prefetches_and_installs_snapshots_on_solver_time() {
        let (mut s, _m) = session("play", ["a.vtu", "b.vtu", "c.vtu", "d.vtu"]);
        let mut player = Player::default();
        let t0 = Instant::now();
        assert!(player.tick(&mut s, t0).fetch.is_none(), "nothing happens while paused");
        s.execute("toggle_animation", json!({})).unwrap();
        let first = player.tick(&mut s, t0);
        assert!(first.applied.is_none());
        let fetch = first.fetch.expect("the next snapshot is prefetched");
        assert_eq!(fetch.group, 1);
        assert!(player.loading());
        run(&mut player, &mut s, Some(fetch));
        assert!(!player.loading());
        let half = player.tick(&mut s, t0 + Duration::from_millis(500));
        assert!(half.applied.is_none() && half.fetch.is_none());
        assert_eq!(shown(&s), "a");
        let step = player.tick(&mut s, t0 + Duration::from_millis(1100));
        assert!(step.applied.is_some());
        assert_eq!(shown(&s), "b");
        assert!((s.playback.time.unwrap() - 1.1).abs() < 1e-9, "the clock keeps the solver time it reached");
        assert_eq!(step.fetch.expect("prefetch the one after").group, 2);
        assert_eq!(status_line(&s).unwrap(), "time 1 (2/4), playing");
    }

    #[test]
    fn a_slow_load_holds_the_clock_and_never_skips_the_prefetched_snapshot() {
        let (mut s, _m) = session("slow", ["a.vtu", "b.vtu", "c.vtu", "d.vtu"]);
        let mut player = Player::default();
        let t0 = Instant::now();
        s.execute("set_animation", json!({"playing": true, "speed": 2.0})).unwrap();
        let pending = player.tick(&mut s, t0).fetch.unwrap();
        // 1.2 s at speed 2 reaches snapshot 2 while snapshot 1 is still loading: the clock holds.
        let held = player.tick(&mut s, t0 + Duration::from_millis(1200));
        assert!(held.applied.is_none() && held.fetch.is_none());
        assert_eq!(s.playback.time, Some(0.0));
        run(&mut player, &mut s, Some(pending));
        let late = player.tick(&mut s, t0 + Duration::from_millis(1300));
        assert!(late.applied.is_some());
        assert_eq!(shown(&s), "b", "the prefetched snapshot between is shown, not skipped");
        assert_eq!(s.playback.time, Some(1.0));
        assert_eq!(late.fetch.unwrap().group, 2);
    }

    #[test]
    fn a_stale_prefetch_is_dropped_after_the_user_jumps() {
        let (mut s, _m) = session("stale", ["a.vtu", "b.vtu", "c.vtu", "d.vtu"]);
        let mut player = Player::default();
        let t0 = Instant::now();
        s.execute("toggle_animation", json!({})).unwrap();
        let pending = player.tick(&mut s, t0).fetch.unwrap();
        // The user jumps to the last snapshot while snapshot 1 loads.
        s.execute("jump_to_frame", json!({"frame": -1})).unwrap();
        run(&mut player, &mut s, Some(pending));
        let next = player.tick(&mut s, t0 + Duration::from_millis(1100));
        assert_eq!(shown(&s), "d", "b was never applied");
        assert!(next.applied.is_none(), "the stale load was dropped, so the wanted snapshot is fetched");
        let fetch = next.fetch.unwrap();
        assert_eq!(fetch.group, 0);
        run(&mut player, &mut s, Some(fetch));
        let wrapped = player.tick(&mut s, t0 + Duration::from_millis(1150));
        assert!(wrapped.applied.is_some());
        assert_eq!(shown(&s), "a");
        assert!(s.playback.time.unwrap() < 1.0);

        // A filter added meanwhile also makes a prefetch stale: it would lack the new derived content.
        let pending = wrapped.fetch.expect("prefetch of b");
        assert_eq!(pending.group, 1);
        s.execute("slice", json!({"mesh": 0, "normal": [1, 0, 0]})).unwrap();
        run(&mut player, &mut s, Some(pending));
        assert!(player.ready.is_none());
    }

    #[test]
    fn a_failed_snapshot_stops_playback_and_the_end_stops_without_looping() {
        let (mut s, _m) = session("fail", ["a.vtu", "broken.vtu", "c.vtu", "d.vtu"]);
        let mut player = Player::default();
        let t0 = Instant::now();
        s.execute("toggle_animation", json!({})).unwrap();
        let pending = player.tick(&mut s, t0).fetch;
        run(&mut player, &mut s, pending);
        let failed = player.tick(&mut s, t0 + Duration::from_millis(1100));
        assert_eq!(failed.error.unwrap().code, "not_found");
        assert!(!s.playback.playing);
        assert_eq!(shown(&s), "a");

        let (mut s, _m) = session("end", ["a.vtu", "b.vtu", "c.vtu", "d.vtu"]);
        let mut player = Player::default();
        s.execute("jump_to_frame", json!({"frame": 2})).unwrap();
        s.execute("set_animation", json!({"playing": true, "loop": false})).unwrap();
        let pending = player.tick(&mut s, t0).fetch;
        run(&mut player, &mut s, pending);
        player.tick(&mut s, t0 + Duration::from_secs(5));
        assert_eq!(shown(&s), "d");
        assert!(!s.playback.playing, "without looping playback stops on the last snapshot");
        assert_eq!(status_line(&s).unwrap(), "time 3 (4/4)");
        assert!(player.tick(&mut s, t0 + Duration::from_secs(6)).fetch.is_none());
    }

    #[test]
    fn skipped_filters_become_one_toast() {
        let load = json!({"filters": {"applied": 1, "skipped": [
            {"index": 0, "name": "iso_surface", "code": "invalid_params", "message": "no point array 'p'"}
        ]}});
        assert_eq!(
            filter_warning(&load).unwrap(),
            "skipped on this snapshot: filter 0 (iso_surface): no point array 'p'"
        );
        assert_eq!(filter_warning(&json!({"filters": {"applied": 2, "skipped": []}})), None);
        assert_eq!(filter_warning(&json!({"triangles": 1})), None);
    }
}
