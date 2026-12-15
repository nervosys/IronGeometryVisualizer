//! Unsteady particle tracing: pathlines, streaklines and timelines through a time-varying vector field, given as a
//! time series of snapshots on one tetrahedral mesh (CFD post-processing). The field is a 3-component point array,
//! or a cell array averaged to the points in every snapshot (each source cell once, as for
//! [`crate::field_lines`]) when the first snapshot has no point array of that name.
//!
//! Field: in space the field is piecewise linear (barycentric interpolation in the containing tetrahedron, as for
//! [`crate::streamlines`]); in time it is linear between the two snapshots that bracket the time. Every snapshot
//! must be on the same mesh (the same positions, tetrahedra and origin); moving or changing meshes are an error.
//!
//! Method: classical fourth-order Runge-Kutta in `f64` for the non-autonomous system `dx/dt = u(x, t)`, with stages at
//! `t`, `t + h/2`, `t + h/2` and `t + h`. The time step `h` is the smallest of
//! * `step_fraction` times the size of the current tetrahedron (the cube root of its volume) divided by the larger
//!   of the two snapshot speeds at the particle, so a step moves about a fixed fraction of a cell, as for streamlines;
//! * half the field's local time scale, `0.5 / |grad u|` (the larger gradient norm of the two snapshots), which keeps
//!   RK4 stable near stagnation points;
//! * the time left in the current snapshot interval. Steps end exactly on snapshot times, so the linear-in-time
//!   field is smooth over every step and only the two bracketing snapshots are ever needed;
//! * the time to the next event: a streakline release, a timeline time or the end time.
//!
//! A particle stops when it leaves the volume (the last step is shortened by bisection so it ends on the boundary),
//! where the field is below `min_speed` in both bracketing snapshots (so it stays below for the whole interval), at
//! the end time, or at the step cap.
//!
//! Modes:
//! * pathline: one particle per seed released at the start time; the curve is its whole trajectory.
//! * streakline: a particle released from every seed at the start time and every `release_interval` after it; at the
//!   end time the curve of a seed joins its particles still inside the volume, ordered by release time (oldest, the
//!   farthest downstream, first).
//! * timeline: one particle per seed released together at the start time; at each chosen time the particles are
//!   joined in seed order (a rectangle of seeds gives one curve per row of `nu` seeds).
//!
//! A particle that left the volume or hit the step cap breaks a streakline or timeline into two curves. One that
//! stopped at near-zero speed stays where it stopped.
//!
//! Output: one [`MeshData`] of line segments (or tubes). Every vertex carries every point array of the first snapshot
//! interpolated in space and time, `<field> magnitude`, `particle time` (the solver time of a pathline vertex, or the
//! time a streakline or timeline is drawn at), `release time` and `particle` (the seed number for pathlines and
//! streaklines, the timeline number for timelines).
//!
//! Streaming: [`pathlines`] reads snapshots from an iterator in time order and keeps at most two of them (the
//! interval being integrated) at any time, so a long series never has to be in memory at once. Every particle is
//! advanced through one interval before the next snapshot is read.

use crate::scene::{MeshData, ScalarArray, ScalarLocation};
use crate::streamlines::{
    ArrayLayout, CurveBuilder, Locator, Seeds, cell_scales, interp_vec, point_arrays, vector_field,
};
use crate::volume::VolumeMesh;
use glam::DVec3;
use std::borrow::Borrow;

/// Cap on streakline particles (seeds times releases).
const MAX_PARTICLES: usize = 1_000_000;

/// The channels every vertex carries after the arrays and the magnitude.
const EXTRA: [&str; 3] = ["particle time", "release time", "particle"];

/// What to trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceMode {
    Pathline,
    Streakline,
    Timeline,
}

impl TraceMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "pathline" => Some(Self::Pathline),
            "streakline" => Some(Self::Streakline),
            "timeline" => Some(Self::Timeline),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Pathline => "pathline",
            Self::Streakline => "streakline",
            Self::Timeline => "timeline",
        }
    }
}

/// Why a particle stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ParticleStop {
    LeftVolume,
    ZeroSpeed,
    EndTime,
    MaxSteps,
}

impl ParticleStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::LeftVolume => "left_volume",
            Self::ZeroSpeed => "zero_speed",
            Self::EndTime => "end_time",
            Self::MaxSteps => "max_steps",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PathOptions {
    pub mode: TraceMode,
    /// Release time of pathline and timeline particles and first streakline release. `None`: the first snapshot.
    pub start_time: Option<f64>,
    /// `None`: the last snapshot.
    pub end_time: Option<f64>,
    /// Time between streakline releases. Required for streaklines.
    pub release_interval: Option<f64>,
    /// Times at which timelines are drawn, inside `[start_time, end_time]`. Required for timelines.
    pub times: Vec<f64>,
    /// Step length as a fraction of the local tetrahedron size. Default 0.25.
    pub step_fraction: f64,
    /// Cap on the steps of each particle. Default 10 000.
    pub max_steps: usize,
    /// Stop below this speed. `None`: 1e-6 of the largest magnitude of the field in the first two snapshots used.
    pub min_speed: Option<f64>,
    /// Build tubes of this radius instead of line segments.
    pub tube_radius: Option<f64>,
    /// Sides of a tube (at least 3). Default 8.
    pub tube_sides: usize,
}

impl Default for PathOptions {
    fn default() -> Self {
        PathOptions {
            mode: TraceMode::Pathline,
            start_time: None,
            end_time: None,
            release_interval: None,
            times: Vec::new(),
            step_fraction: 0.25,
            max_steps: 10_000,
            min_speed: None,
            tube_radius: None,
            tube_sides: 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pathlines {
    pub mesh: MeshData,
    pub mode: TraceMode,
    /// Seeds generated.
    pub seeds: usize,
    /// Seeds outside every cell at the start time (no particles).
    pub seeds_outside: usize,
    /// Particles released.
    pub particles: usize,
    /// Curves in the mesh.
    pub curves: usize,
    /// How many particles stopped for each reason, in reason order; reasons with no particle are left out.
    pub stops: Vec<(ParticleStop, usize)>,
    pub start_time: f64,
    pub end_time: f64,
    /// Snapshots read from the source.
    pub snapshots: usize,
    /// Timelines: the times drawn.
    pub times: Vec<f64>,
    /// The field was cell data, averaged to the points in every snapshot before integrating; the curves carry the
    /// averaged point values under the field's name.
    pub averaged_from_cells: bool,
}

/// The two snapshots bracketing an interval `[ta, tb]` (the same one twice, with `ta == tb`, at the very end).
struct Window<'a> {
    mesh: &'a VolumeMesh,
    ua: &'a [f32],
    ub: &'a [f32],
    arrays_a: Vec<&'a [f32]>,
    arrays_b: Vec<&'a [f32]>,
    ta: f64,
    tb: f64,
}

impl<'a> Window<'a> {
    /// `ua` and `ub` are the field's point values in `a` and `b`. With `averaged` (a cell-data field) the last
    /// entry of the layout is the field itself, read from `ua` / `ub` rather than from the point arrays.
    fn new(
        (a, b): (&'a VolumeMesh, &'a VolumeMesh),
        (ta, tb): (f64, f64),
        (ua, ub): (&'a [f32], &'a [f32]),
        averaged: bool,
        layout: &ArrayLayout,
    ) -> Result<Self, String> {
        let arrays = |v: &'a VolumeMesh, t: f64, field: &'a [f32]| -> Result<Vec<&'a [f32]>, String> {
            let have = point_arrays(v);
            let last = layout.names.len().wrapping_sub(1);
            layout
                .names
                .iter()
                .zip(&layout.components)
                .enumerate()
                .map(|(i, (n, &k))| {
                    if averaged && i == last {
                        return Ok(field);
                    }
                    have.iter()
                        .find(|a| &a.name == n && a.components.max(1) == k)
                        .map(|a| a.values.as_slice())
                        .ok_or_else(|| {
                            format!(
                                "the snapshot at t = {t} has no point array '{n}' with {k} components; every snapshot \
                                 needs the point arrays of the first"
                            )
                        })
                })
                .collect()
        };
        Ok(Window { mesh: a, ua, ub, arrays_a: arrays(a, ta, ua)?, arrays_b: arrays(b, tb, ub)?, ta, tb })
    }

    fn alpha(&self, t: f64) -> f64 {
        if self.tb > self.ta { ((t - self.ta) / (self.tb - self.ta)).clamp(0.0, 1.0) } else { 0.0 }
    }

    fn velocity(&self, cell: usize, w: &[f64; 4], t: f64) -> DVec3 {
        let tet = &self.mesh.tets[cell];
        let a = self.alpha(t);
        interp_vec(self.ua, tet, w) * (1.0 - a) + interp_vec(self.ub, tet, w) * a
    }

    /// Every array at `(cell, w)` and time `t`, into `row`.
    fn row(&self, layout: &ArrayLayout, cell: usize, w: &[f64; 4], t: f64, row: &mut [f64]) {
        let tet = &self.mesh.tets[cell];
        let a = self.alpha(t);
        row.fill(0.0);
        layout.add_interpolated(&self.arrays_a, tet, w, 1.0 - a, row);
        if a > 0.0 {
            layout.add_interpolated(&self.arrays_b, tet, w, a, row);
        }
    }

    /// Time tolerance for landing on interval ends and events.
    fn tol(&self) -> f64 {
        1e-9 * (self.tb - self.ta).abs().max(self.ta.abs()).max(self.tb.abs()).max(f64::MIN_POSITIVE)
    }
}

struct Particle {
    /// Index into the generated seeds.
    seed: usize,
    release: f64,
    x: DVec3,
    cell: usize,
    w: [f64; 4],
    t: f64,
    steps: usize,
    stop: Option<ParticleStop>,
    /// Pathlines: every vertex and its time, with one row of arrays each in `rows`.
    path: Vec<(DVec3, f64)>,
    /// Pathlines: the rows of `path`. Otherwise: the row where the particle stopped (near-zero speed or end time).
    rows: Vec<f32>,
}

/// A seed inside the volume at the start time.
#[derive(Clone, Copy)]
struct Located {
    seed: usize,
    x: DVec3,
    cell: usize,
    w: [f64; 4],
}

struct Run<'o> {
    o: &'o PathOptions,
    seeds: &'o Seeds,
    loc: &'o Locator,
    layout: &'o ArrayLayout,
    start: f64,
    min_speed: f64,
    generated: usize,
    located: Vec<Located>,
    particles: Vec<Particle>,
    /// Streaklines: the number of releases so far.
    releases: usize,
    /// Timelines: the next entry of `times` and the curves drawn so far.
    next_time: usize,
    timelines: CurveBuilder,
    drawn: Vec<f64>,
    row: Vec<f64>,
}

impl<'o> Run<'o> {
    /// Generate and locate the seeds and release the first particles at `start`, which lies in `win`.
    fn new(
        o: &'o PathOptions,
        seeds: &'o Seeds,
        (loc, layout): (&'o Locator, &'o ArrayLayout),
        start: f64,
        win: &Window,
    ) -> Result<Self, String> {
        let a = win.mesh;
        let pts = seeds.generate_with(a, win.ua)?;
        let max_mag = |u: &[f32]| {
            u.as_chunks::<3>()
                .0
                .iter()
                .map(|v| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt())
                .fold(0.0, f64::max)
        };
        let min_speed = o.min_speed.unwrap_or(1e-6 * max_mag(win.ua).max(max_mag(win.ub)));
        let origin = DVec3::from(a.origin);
        let mut located = Vec::new();
        let mut hint = None;
        for (seed, p) in pts.iter().enumerate() {
            let x = DVec3::from(*p) - origin;
            if let Some((cell, w)) = loc.locate(a, x, hint) {
                hint = Some(cell);
                located.push(Located { seed, x, cell, w });
            }
        }
        let width = layout.width;
        let timelines = CurveBuilder::new(layout, 3);
        let mut run = Run {
            o,
            seeds,
            loc,
            layout,
            start,
            min_speed,
            generated: pts.len(),
            located,
            particles: Vec::new(),
            releases: 0,
            next_time: 0,
            timelines,
            drawn: Vec::new(),
            row: vec![0.0; width],
        };
        run.release(start, win)?;
        run.draw_timelines(start, win);
        Ok(run)
    }

    /// Release a particle from every located seed at `t`.
    fn release(&mut self, t: f64, win: &Window) -> Result<(), String> {
        if self.particles.len() + self.located.len() > MAX_PARTICLES {
            return Err(format!(
                "too many particles (limit {MAX_PARTICLES}): use fewer seeds or a longer release_interval"
            ));
        }
        for i in 0..self.located.len() {
            let l = self.located[i];
            let mut p = Particle {
                seed: l.seed,
                release: t,
                x: l.x,
                cell: l.cell,
                w: l.w,
                t,
                steps: 0,
                stop: None,
                path: Vec::new(),
                rows: Vec::new(),
            };
            if self.o.mode == TraceMode::Pathline {
                self.record(&mut p, win);
            }
            self.particles.push(p);
        }
        self.releases += 1;
        Ok(())
    }

    /// Append the particle's current state to its path.
    fn record(&mut self, p: &mut Particle, win: &Window) {
        win.row(self.layout, p.cell, &p.w, p.t, &mut self.row);
        p.path.push((p.x, p.t));
        p.rows.extend(self.row.iter().map(|v| *v as f32));
    }

    /// Stop the particle; keep its row where streaklines and timelines still show it.
    fn stop(&mut self, p: &mut Particle, why: ParticleStop, win: &Window) {
        p.stop = Some(why);
        if self.o.mode != TraceMode::Pathline && matches!(why, ParticleStop::ZeroSpeed | ParticleStop::EndTime) {
            win.row(self.layout, p.cell, &p.w, p.t, &mut self.row);
            p.rows = self.row.iter().map(|v| *v as f32).collect();
        }
    }

    /// Velocity at `x` and time `t`, locating from `hint`; `None` outside the volume.
    fn velocity(&self, win: &Window, x: DVec3, t: f64, hint: usize) -> Option<DVec3> {
        let (c, w) = self.loc.locate(win.mesh, x, Some(hint))?;
        Some(win.velocity(c, &w, t))
    }

    /// One RK4 step of `dt` from the particle whose velocity is `v0`; `None` when any stage leaves the volume.
    fn rk4(&self, win: &Window, p: &Particle, v0: DVec3, dt: f64) -> Option<(DVec3, usize, [f64; 4])> {
        let h = dt / 2.0;
        let k2 = self.velocity(win, p.x + v0 * h, p.t + h, p.cell)?;
        let k3 = self.velocity(win, p.x + k2 * h, p.t + h, p.cell)?;
        let k4 = self.velocity(win, p.x + k3 * dt, p.t + dt, p.cell)?;
        let x = p.x + (v0 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
        let (c, w) = self.loc.locate(win.mesh, x, Some(p.cell))?;
        Some((x, c, w))
    }

    /// Integrate the particle up to time `until` (inside `win`) or until it stops.
    fn advance(&mut self, p: &mut Particle, win: &Window, until: f64) {
        let tol = win.tol();
        let pathline = self.o.mode == TraceMode::Pathline;
        while p.stop.is_none() && until - p.t > tol {
            if p.steps >= self.o.max_steps {
                self.stop(p, ParticleStop::MaxSteps, win);
                return;
            }
            let tet = &win.mesh.tets[p.cell];
            let bound = interp_vec(win.ua, tet, &p.w).length().max(interp_vec(win.ub, tet, &p.w).length());
            if !bound.is_finite() || bound < self.min_speed || bound == 0.0 {
                self.stop(p, ParticleStop::ZeroSpeed, win);
                return;
            }
            let (size, la) = cell_scales(win.mesh, win.ua, p.cell);
            let (_, lb) = cell_scales(win.mesh, win.ub, p.cell);
            let mut dt = self.o.step_fraction * size / bound;
            if la.max(lb) > 0.0 {
                dt = dt.min(0.5 / la.max(lb));
            }
            if !(dt.is_finite() && dt > 0.0) {
                self.stop(p, ParticleStop::ZeroSpeed, win);
                return;
            }
            let last = dt >= until - p.t - tol;
            if last {
                dt = until - p.t;
            }
            let v0 = win.velocity(p.cell, &p.w, p.t);
            if let Some((x, c, w)) = self.rk4(win, p, v0, dt) {
                (p.x, p.cell, p.w) = (x, c, w);
                p.t = if last { until } else { p.t + dt };
                p.steps += 1;
                if pathline {
                    self.record(p, win);
                }
                continue;
            }
            // The step leaves the volume: bisect on its length to end at the boundary.
            let (mut lo, mut hi) = (0.0, dt);
            let mut best = None;
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                match self.rk4(win, p, v0, mid) {
                    Some(r) => {
                        lo = mid;
                        best = Some(r);
                    }
                    None => hi = mid,
                }
            }
            if let Some((x, c, w)) = best {
                (p.x, p.cell, p.w) = (x, c, w);
                p.t += lo;
                p.steps += 1;
                if pathline {
                    self.record(p, win);
                }
            }
            self.stop(p, ParticleStop::LeftVolume, win);
            return;
        }
    }

    fn advance_all(&mut self, win: &Window, until: f64) {
        let mut particles = std::mem::take(&mut self.particles);
        for p in &mut particles {
            self.advance(p, win, until);
        }
        self.particles = particles;
    }

    /// The next streakline release or timeline time after the releases and timelines already done.
    fn next_event(&self) -> Option<f64> {
        match self.o.mode {
            TraceMode::Pathline => None,
            // The first release is at the start time, so release k is at start + k * interval.
            TraceMode::Streakline => self.o.release_interval.map(|dr| self.start + self.releases as f64 * dr),
            TraceMode::Timeline => self.o.times.get(self.next_time).copied(),
        }
    }

    /// Advance every particle through `win` up to `w1`, handling the events on the way. Each event handled moves
    /// `next_event` on, so the loop ends.
    fn advance_window(&mut self, win: &Window, w1: f64) -> Result<(), String> {
        let tol = win.tol();
        while let Some(event) = self.next_event().filter(|e| *e <= w1 + tol) {
            let at = event.min(w1);
            self.advance_all(win, at);
            match self.o.mode {
                TraceMode::Streakline => self.release(at, win)?,
                TraceMode::Timeline => self.draw_timelines(at, win),
                TraceMode::Pathline => {}
            }
        }
        self.advance_all(win, w1);
        Ok(())
    }

    /// Draw every timeline whose time is (within tolerance) `t`; the particles have been advanced to `t`.
    fn draw_timelines(&mut self, t: f64, win: &Window) {
        if self.o.mode != TraceMode::Timeline {
            return;
        }
        let tol = win.tol();
        while let Some(&tau) = self.o.times.get(self.next_time) {
            if tau > t + tol {
                break;
            }
            let k = self.drawn.len() as f32;
            let mut prev: Option<usize> = None;
            for i in 0..self.particles.len() {
                let (seed, x, cell, w, stop) = {
                    let p = &self.particles[i];
                    (p.seed, p.x, p.cell, p.w, p.stop)
                };
                let joins = prev.is_some_and(|s| s + 1 == seed && self.seeds.row_of(s) == self.seeds.row_of(seed));
                if !joins {
                    self.timelines.end_curve();
                }
                match stop {
                    None => {
                        win.row(self.layout, cell, &w, t, &mut self.row);
                        self.timelines.push(x, &self.row, &[tau as f32, self.start as f32, k]);
                        prev = Some(seed);
                    }
                    Some(ParticleStop::ZeroSpeed) => {
                        let row: Vec<f64> = self.particles[i].rows.iter().map(|v| f64::from(*v)).collect();
                        self.timelines.push(x, &row, &[tau as f32, self.start as f32, k]);
                        prev = Some(seed);
                    }
                    Some(_) => prev = None,
                }
            }
            self.timelines.end_curve();
            self.drawn.push(tau);
            self.next_time += 1;
        }
    }

    /// Stop every particle still moving at the end time `t` (in `win`) and build the mesh.
    fn finish(mut self, win: &Window, t: f64, name: &str, origin: [f64; 3], snapshots: usize) -> Pathlines {
        let mut particles = std::mem::take(&mut self.particles);
        for p in &mut particles {
            if p.stop.is_none() {
                self.stop(p, ParticleStop::EndTime, win);
            }
        }
        let mut stops: Vec<(ParticleStop, usize)> = Vec::new();
        for p in &particles {
            if let Some(why) = p.stop {
                match stops.iter_mut().find(|(s, _)| *s == why) {
                    Some((_, n)) => *n += 1,
                    None => stops.push((why, 1)),
                }
            }
        }
        stops.sort();
        let o = self.o;
        let layout = self.layout;
        let mut builder = match o.mode {
            TraceMode::Timeline => self.timelines,
            TraceMode::Pathline => {
                let mut b = CurveBuilder::new(layout, 3);
                let mut row = vec![0.0; layout.width];
                for p in &particles {
                    for (k, (x, pt)) in p.path.iter().enumerate() {
                        for (r, v) in row.iter_mut().zip(&p.rows[k * layout.width..(k + 1) * layout.width]) {
                            *r = f64::from(*v);
                        }
                        b.push(*x, &row, &[*pt as f32, p.release as f32, p.seed as f32]);
                    }
                    b.end_curve();
                }
                b
            }
            TraceMode::Streakline => {
                let mut b = CurveBuilder::new(layout, 3);
                let mut row = vec![0.0; layout.width];
                let n = self.located.len();
                for s in 0..n {
                    // Particles are released a seed at a time, so a seed's particles are every n-th, oldest first.
                    for p in particles.iter().skip(s).step_by(n.max(1)) {
                        if matches!(p.stop, Some(ParticleStop::EndTime | ParticleStop::ZeroSpeed)) {
                            for (r, v) in row.iter_mut().zip(&p.rows) {
                                *r = f64::from(*v);
                            }
                            b.push(p.x, &row, &[t as f32, p.release as f32, p.seed as f32]);
                        } else {
                            b.end_curve();
                        }
                    }
                    b.end_curve();
                }
                b
            }
        };
        let tube = o.tube_radius.map(|r| (r, o.tube_sides));
        let plural = match o.mode {
            TraceMode::Pathline => "pathlines",
            TraceMode::Streakline => "streaklines",
            TraceMode::Timeline => "timelines",
        };
        builder.end_curve();
        let curves = builder.curves();
        let mesh = builder.finish(layout, &EXTRA, format!("{name} {plural}"), origin, tube);
        Pathlines {
            mesh,
            mode: o.mode,
            seeds: self.generated,
            seeds_outside: self.generated - self.located.len(),
            particles: particles.len(),
            curves,
            stops,
            start_time: self.start,
            end_time: t,
            snapshots,
            times: self.drawn,
            averaged_from_cells: false,
        }
    }
}

/// A cell-data field averaged to the points of `v` (each source cell once), or `None` for a point field, whose values
/// are read in place with [`field_values`].
fn averaged_field(v: &VolumeMesh, field: &str, from_cells: bool, t: f64) -> Result<Option<Vec<f32>>, String> {
    if !from_cells {
        return Ok(None);
    }
    let at = |e: String| format!("the snapshot at t = {t}: {e}");
    let a = v.scalars.iter().find(|a| a.name == field && a.location == ScalarLocation::Cell).ok_or_else(|| {
        at(format!("volume has no cell array named '{field}' (the first snapshot's field is cell data)"))
    })?;
    if a.components != 3 {
        return Err(at(format!("'{field}' has {} components; tracing needs a 3-component vector", a.components)));
    }
    if a.values.len() != v.tets.len() * 3 {
        return Err(at(format!("cell array '{field}' does not have one tuple per tetrahedron")));
    }
    Ok(Some(crate::calc::volume_cells_to_points(v, 3, &a.values)))
}

/// The field's point values in the snapshot `v` at time `t`: the averaged cell field, else the point array.
fn field_values<'v>(v: &'v VolumeMesh, avg: &'v Option<Vec<f32>>, field: &str, t: f64) -> Result<&'v [f32], String> {
    match avg {
        Some(a) => Ok(a),
        None => vector_field(v, field).map_err(|e| format!("the snapshot at t = {t}: {e}")),
    }
}

/// Check that `b` is on the same mesh as `a`.
fn same_mesh(a: &VolumeMesh, b: &VolumeMesh) -> Result<(), String> {
    if a.positions.len() != b.positions.len() || a.tets.len() != b.tets.len() {
        return Err(format!(
            "it has {} points and {} tetrahedra, not {} and {}",
            b.positions.len(),
            b.tets.len(),
            a.positions.len(),
            a.tets.len()
        ));
    }
    if a.tets != b.tets {
        return Err("its tetrahedra differ".into());
    }
    if a.positions != b.positions || a.origin != b.origin {
        return Err("its points have moved".into());
    }
    Ok(())
}

fn validate(o: &PathOptions) -> Result<(), String> {
    if !(o.step_fraction.is_finite() && o.step_fraction > 0.0) {
        return Err("step_fraction must be a positive number".into());
    }
    if o.max_steps == 0 {
        return Err("max_steps must be at least 1".into());
    }
    if o.min_speed.is_some_and(|s| !(s.is_finite() && s >= 0.0)) {
        return Err("min_speed must be a non-negative number".into());
    }
    if let Some(r) = o.tube_radius {
        if !(r.is_finite() && r > 0.0) {
            return Err("tube radius must be a positive number".into());
        }
        if o.tube_sides < 3 {
            return Err("tubes need at least 3 sides".into());
        }
    }
    for (k, v) in [("start_time", o.start_time), ("end_time", o.end_time)] {
        if v.is_some_and(|t| !t.is_finite()) {
            return Err(format!("{k} must be a finite number"));
        }
    }
    if let (Some(s), Some(e)) = (o.start_time, o.end_time)
        && e <= s
    {
        return Err(format!("end_time ({e}) must be after start_time ({s})"));
    }
    match o.mode {
        TraceMode::Streakline => match o.release_interval {
            Some(dr) if dr.is_finite() && dr > 0.0 => {}
            Some(_) => return Err("release_interval must be a positive number".into()),
            None => return Err("streaklines need a release_interval".into()),
        },
        TraceMode::Timeline => {
            if o.times.is_empty() {
                return Err("timelines need at least one time".into());
            }
            if o.times.iter().any(|t| !t.is_finite()) {
                return Err("timeline times must be finite numbers".into());
            }
            if o.times.windows(2).any(|w| w[1] <= w[0]) {
                return Err("timeline times must increase".into());
            }
            if let Some(s) = o.start_time.filter(|s| o.times[0] < *s) {
                return Err(format!("timeline time {} is before start_time ({s})", o.times[0]));
            }
            if let Some(e) = o.end_time.filter(|e| o.times[o.times.len() - 1] > *e) {
                return Err(format!("timeline time {} is after end_time ({e})", o.times[o.times.len() - 1]));
            }
        }
        TraceMode::Pathline => {}
    }
    Ok(())
}

/// Trace particles through the 3-component point array `field` of a time series of snapshots on one mesh.
///
/// `snapshots` yields `(time, volume)` in increasing time order; the volume may be owned, borrowed or shared (any
/// `Borrow<VolumeMesh>`). It is read lazily and at most two snapshots are held at once, and reading stops at the
/// first snapshot at or after the end time. An `Err` item ends the trace with that error. Seeds are generated and
/// located on the snapshot at or before the start time.
pub fn pathlines<I, V>(snapshots: I, field: &str, seeds: &Seeds, o: &PathOptions) -> Result<Pathlines, String>
where
    I: IntoIterator<Item = Result<(f64, V), String>>,
    V: Borrow<VolumeMesh>,
{
    validate(o)?;
    let mut source = snapshots.into_iter();
    let count = std::cell::Cell::new(0usize);
    let mut next = || -> Result<Option<(f64, V)>, String> {
        let Some(item) = source.next() else { return Ok(None) };
        let (t, v) = item?;
        count.set(count.get() + 1);
        if !t.is_finite() {
            return Err(format!("snapshot {} has a time that is not a finite number", count.get() - 1));
        }
        Ok(Some((t, v)))
    };
    let (mut ta, mut a) = next()?.ok_or("pathlines need at least two snapshots, and the series has none")?;
    // A point array wins; otherwise a cell array of that name is averaged to the points in every snapshot.
    let has = |loc: ScalarLocation| a.borrow().scalars.iter().any(|s| s.name == field && s.location == loc);
    let from_cells = !has(ScalarLocation::Point) && has(ScalarLocation::Cell);
    let mut fa = averaged_field(a.borrow(), field, from_cells, ta)?;
    field_values(a.borrow(), &fa, field, ta)?;
    let first_time = ta;
    let start = o.start_time.unwrap_or(first_time);
    if start < first_time {
        return Err(format!("start_time ({start}) is before the first snapshot (t = {first_time})"));
    }
    // Every snapshot has this mesh, so one locator serves them all; the arrays are those of the first snapshot, then
    // the averaged field when it is cell data.
    let averaged_meta = from_cells.then(|| ScalarArray {
        name: field.to_string(),
        location: ScalarLocation::Point,
        components: 3,
        values: Vec::new(),
        units: a.borrow().scalars.iter().find(|s| s.name == field).and_then(|s| s.units.clone()),
    });
    let layout = ArrayLayout::new(point_arrays(a.borrow()).into_iter().chain(averaged_meta.as_ref()), field);
    let loc = Locator::new(a.borrow());
    let name = a.borrow().name.clone();
    let origin = a.borrow().origin;
    let mut run: Option<Run> = None;
    let mut have_two = false;
    while let Some((tb, b)) = next()? {
        have_two = true;
        if tb <= ta {
            return Err(format!("snapshot times must increase: t = {tb} follows t = {ta}"));
        }
        same_mesh(a.borrow(), b.borrow()).map_err(|e| {
            format!(
                "the snapshot at t = {tb} is not on the same mesh as the one at t = {ta}: {e}; pathlines need every \
                 snapshot on one mesh"
            )
        })?;
        // Snapshots before the start are only stepped over; their field is not needed.
        let fb = if tb > start { averaged_field(b.borrow(), field, from_cells, tb)? } else { None };
        if tb > start {
            let fields = (field_values(a.borrow(), &fa, field, ta)?, field_values(b.borrow(), &fb, field, tb)?);
            let win = Window::new((a.borrow(), b.borrow()), (ta, tb), fields, from_cells, &layout)?;
            let r = match run.as_mut() {
                Some(r) => r,
                None => run.insert(Run::new(o, seeds, (&loc, &layout), start, &win)?),
            };
            let end = o.end_time.map_or(tb, |e| e.min(tb));
            r.advance_window(&win, end)?;
            if o.end_time.is_some_and(|e| e <= tb) {
                let r = run.take().expect("the run started in this interval");
                let mut out = r.finish(&win, end, &name, origin, count.get());
                out.averaged_from_cells = from_cells;
                return Ok(out);
            }
        }
        // Drop the older snapshot before the next one is read, so at most two are held.
        a = b;
        fa = fb;
        ta = tb;
    }
    if !have_two {
        return Err("pathlines need at least two snapshots".into());
    }
    let Some(r) = run else {
        return Err(format!("start_time ({start}) must be before the last snapshot (t = {ta})"));
    };
    if let Some(e) = o.end_time {
        return Err(format!("end_time ({e}) is after the last snapshot (t = {ta})"));
    }
    let ua = field_values(a.borrow(), &fa, field, ta)?;
    let win = Window::new((a.borrow(), a.borrow()), (ta, ta), (ua, ua), from_cells, &layout)?;
    let mut out = r.finish(&win, ta, &name, origin, count.get());
    out.averaged_from_cells = from_cells;
    Ok(out)
}

#[cfg(test)]
#[path = "pathlines_tests.rs"]
mod tests;
