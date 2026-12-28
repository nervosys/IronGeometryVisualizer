//! Reads the coming files of a sequence in the background and keeps those already read, within a memory budget, so that
//! playing and exporting do not wait for one file at a time and a loop does not read its files again.

use igv_scene::{LoadError, Loader, Scene};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::SystemTime;

/// Files read at the same time, and how far ahead of the one shown.
const DEPTH: usize = 4;
/// Most memory the kept files may take.
const BUDGET: usize = 2 << 30;

/// What decides the outcome of reading a file.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    path: PathBuf,
    stamp: Option<(u64, SystemTime)>,
    format: Option<String>,
    options: BTreeMap<String, String>,
}

impl Key {
    fn new(path: &Path, format: Option<&str>, options: &BTreeMap<String, String>) -> Self {
        let stamp = std::fs::metadata(path).ok().and_then(|m| Some((m.len(), m.modified().ok()?)));
        Self { path: path.into(), stamp, format: format.map(Into::into), options: options.clone() }
    }
}

enum Slot {
    Loading,
    Ready(Box<Scene>, usize),
}

#[derive(Default)]
struct State {
    slots: HashMap<Key, Slot>,
    /// How soon each file is wanted; one that is not listed is not kept.
    rank: HashMap<PathBuf, usize>,
    /// The largest file read since the sequence began. Files of a sequence are much alike, so it says whether another
    /// one fits, also when none of them could be kept.
    largest: usize,
}

impl State {
    fn rank_of(&self, key: &Key) -> usize {
        self.rank.get(&key.path).copied().unwrap_or(usize::MAX)
    }

    /// Bytes held for files wanted no later than `rank`.
    fn held(&self, rank: usize) -> usize {
        let sizes = self.slots.iter().filter(|(k, _)| self.rank_of(k) <= rank);
        sizes.map(|(_, s)| if let Slot::Ready(_, bytes) = s { *bytes } else { 0 }).sum()
    }

    /// Drop what is no longer wanted, then what is wanted last, until the rest fits.
    fn trim(&mut self, budget: usize) {
        let rank = &self.rank;
        self.slots.retain(|k, s| matches!(s, Slot::Loading) || rank.contains_key(&k.path));
        while self.held(usize::MAX) > budget {
            let ready = self.slots.iter().filter(|(_, s)| matches!(s, Slot::Ready(..)));
            let Some(last) = ready.map(|(k, _)| k).max_by_key(|k| self.rank_of(k)).cloned() else { return };
            self.slots.remove(&last);
        }
    }
}

pub(crate) struct ReadAhead {
    state: Mutex<State>,
    arrived: Condvar,
    budget: usize,
}

impl Default for ReadAhead {
    fn default() -> Self {
        Self { state: Mutex::default(), arrived: Condvar::new(), budget: BUDGET }
    }
}

/// Takes the mark of a load off again if the loader panics, so nobody waits for it.
struct Loading<'a>(&'a ReadAhead, Option<Key>);

impl Drop for Loading<'_> {
    fn drop(&mut self) {
        if let Some(key) = &self.1 {
            self.0.lock().slots.remove(key);
            self.0.arrived.notify_all();
        }
    }
}

impl ReadAhead {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Say which files are wanted, soonest first, starting with the one about to be shown, and start reading the next
    /// ones. An empty list lets go of everything.
    pub fn follow(
        self: &Arc<Self>,
        loader: &Arc<dyn Loader>,
        upcoming: &[PathBuf],
        format: Option<&str>,
        options: &BTreeMap<String, String>,
    ) {
        let mut start = Vec::new();
        {
            let mut state = self.lock();
            state.rank.clear();
            for (i, p) in upcoming.iter().enumerate() {
                state.rank.entry(p.clone()).or_insert(i);
            }
            state.trim(self.budget);
            let loading = state.slots.values().filter(|s| matches!(s, Slot::Loading)).count();
            if upcoming.is_empty() {
                state.largest = 0;
            }
            let size = state.largest;
            for (i, path) in upcoming.iter().enumerate().skip(1).take(DEPTH) {
                if loading + start.len() >= DEPTH || state.held(i) + (loading + start.len() + 1) * size > self.budget {
                    break;
                }
                let key = Key::new(path, format, options);
                if !state.slots.contains_key(&key) {
                    state.slots.insert(key.clone(), Slot::Loading);
                    start.push(key);
                }
            }
        }
        for key in start {
            let (ahead, loader, mark) = (Arc::clone(self), Arc::clone(loader), key.clone());
            let spawned = std::thread::Builder::new().name("igv-read-ahead".into()).spawn(move || {
                // An error is left for whoever asks for the file: they read it again and report it.
                let _ = ahead.read(&*loader, key);
            });
            if spawned.is_err() {
                self.lock().slots.remove(&mark);
            }
        }
    }

    /// The file, from memory when it is there or on its way.
    pub fn load(
        &self,
        loader: &dyn Loader,
        path: &Path,
        format: Option<&str>,
        options: &BTreeMap<String, String>,
    ) -> Result<Scene, LoadError> {
        if self.lock().rank.is_empty() {
            return loader.load_with_options(path, format, options);
        }
        let key = Key::new(path, format, options);
        let mut state = self.lock();
        loop {
            match state.slots.get(&key) {
                Some(Slot::Ready(scene, _)) => return Ok(Scene::clone(scene)),
                Some(Slot::Loading) => {
                    state = self.arrived.wait(state).unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                None => break,
            }
        }
        state.slots.insert(key.clone(), Slot::Loading);
        drop(state);
        self.read(loader, key)
    }

    /// Read a file marked as loading, and keep it.
    fn read(&self, loader: &dyn Loader, key: Key) -> Result<Scene, LoadError> {
        let mut mark = Loading(self, Some(key.clone()));
        let scene = loader.load_with_options(&key.path, key.format.as_deref(), &key.options)?;
        mark.1 = None;
        let mut state = self.lock();
        let bytes = scene.bytes();
        state.largest = state.largest.max(bytes);
        state.slots.insert(key, Slot::Ready(Box::new(scene.clone()), bytes));
        state.trim(self.budget);
        self.arrived.notify_all();
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Counts loads; each scene holds a thousand points.
    #[derive(Default)]
    struct Counting(AtomicUsize);

    impl Loader for Counting {
        fn load(&self, path: &Path) -> Result<Scene, LoadError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            assert!(!path.ends_with("panics"), "loader panics");
            if path.ends_with("missing") {
                return Err(LoadError::NotFound("missing".into()));
            }
            let mut s = Scene::new(path.to_string_lossy());
            s.add_points(igv_scene::PointData { positions: vec![[0.0; 3]; 1000], ..Default::default() });
            Ok(s)
        }

        fn formats(&self) -> Vec<igv_scene::FormatInfo> {
            Vec::new()
        }
    }

    /// Play `frames` in a loop for `steps`, and return how many loads that took.
    fn play(frames: usize, steps: usize, budget: usize) -> usize {
        let ahead = Arc::new(ReadAhead { budget, ..Default::default() });
        let counting = Arc::new(Counting::default());
        let loader: Arc<dyn Loader> = counting.clone();
        let files: Vec<PathBuf> = (0..frames).map(|i| format!("f{i}").into()).collect();
        for step in 0..steps {
            let upcoming: Vec<PathBuf> = (0..frames).map(|i| files[(step + i) % frames].clone()).collect();
            ahead.follow(&loader, &upcoming, None, &BTreeMap::new());
            let s = ahead.load(&*loader, &upcoming[0], None, &BTreeMap::new()).unwrap();
            assert_eq!(s.name, format!("f{}", step % frames));
            assert!(ahead.lock().held(usize::MAX) <= budget);
        }
        counting.0.load(Ordering::SeqCst)
    }

    #[test]
    fn a_loop_that_fits_reads_each_file_once() {
        assert_eq!(play(10, 40, usize::MAX / 1000), 10);
        // Room for six: those that stay are the ones wanted soonest, not the ones used last, which would never be in time.
        let some = play(10, 100, 6 * 13_000);
        assert!((10..100).contains(&some), "{some}");
        // No room at all: every step reads its file, and nothing is read in vain.
        assert!(play(10, 30, 1) <= 34, "{}", play(10, 30, 1));
    }

    #[test]
    fn failures_are_reported_and_nobody_waits_for_them() {
        let ahead = Arc::new(ReadAhead::default());
        let loader: Arc<dyn Loader> = Arc::new(Counting::default());
        let files = ["a", "missing", "panics", "b"].map(PathBuf::from);
        ahead.follow(&loader, &files, None, &BTreeMap::new());
        let get = |f: &str| ahead.load(&*loader, Path::new(f), None, &BTreeMap::new());
        assert!(get("a").is_ok() && get("b").is_ok());
        assert!(matches!(get("missing"), Err(LoadError::NotFound(_))));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| get("panics"))).is_err());
        ahead.follow(&loader, &[], None, &BTreeMap::new());
        assert_eq!(ahead.lock().held(usize::MAX), 0);
    }
}
