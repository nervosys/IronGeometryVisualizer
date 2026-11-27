//! File groups (F3D `--multi-file-mode`, `--multi-file-regex`, `--recursive-dir-add`, `--remove-empty-file-groups`).
//!
//! Every file given on the command line, dropped on the window or found in a directory joins a *group*; the viewer
//! shows one group at a time and steps between them. The logic here is pure (no scene, no loader) so it can be
//! tested on its own; [`crate::Session`] loads the groups.
//!
//! * `single` (default): each file is its own group.
//! * `all`: one group holds every file.
//! * `dir`: one group per parent directory.
//! * A regex overrides the mode for files it matches: the captured groups become `*` and files with the same
//!   resulting key share a group, so `part(\d+)` joins `foo-part1.xyz` and `foo-part2.xyz` as `foo-part*.xyz`.

use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::series;

/// How files are put into groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultiFileMode {
    #[default]
    Single,
    All,
    Dir,
}

impl MultiFileMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "single" => Some(Self::Single),
            "all" => Some(Self::All),
            "dir" => Some(Self::Dir),
            _ => None,
        }
    }
}

/// The four F3D file-group options.
#[derive(Debug, Clone, Default)]
pub struct GroupOptions {
    pub mode: MultiFileMode,
    pub regex: Option<Regex>,
    pub recursive_dir_add: bool,
    pub remove_empty: bool,
}

impl GroupOptions {
    /// Build from the option strings. Like F3D, an unknown mode or an invalid regex is a warning (returned) and
    /// falls back to `single` / no regex.
    pub fn from_strings(
        mode: Option<&str>,
        regex: Option<&str>,
        recursive_dir_add: bool,
        remove_empty: bool,
    ) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let mode = match mode {
            None => MultiFileMode::Single,
            Some(m) => MultiFileMode::parse(m).unwrap_or_else(|| {
                warnings.push(format!("Unrecognized multi-file-mode: {m}. Assuming \"single\" mode."));
                MultiFileMode::Single
            }),
        };
        let regex = regex.filter(|r| !r.is_empty()).and_then(|r| match Regex::new(r) {
            Ok(re) => Some(re),
            Err(e) => {
                warnings.push(format!("invalid regular expression: \"{r}\" ({e})"));
                None
            }
        });
        (Self { mode, regex, recursive_dir_add, remove_empty }, warnings)
    }
}

/// The key naming the group `path` belongs to.
pub fn group_key(path: &Path, mode: MultiFileMode, regex: Option<&Regex>) -> String {
    let s = path.to_string_lossy();
    if let Some(re) = regex {
        if let Some(caps) = re.captures(&s) {
            // Replace each captured group with `*`; skip empty and nested groups (as F3D does).
            let mut key = String::new();
            let mut j = 0usize;
            for m in caps.iter().skip(1).flatten() {
                if m.start() != m.end() && m.start() >= j {
                    key.push_str(&s[j..m.start()]);
                    key.push('*');
                    j = m.end();
                }
            }
            key.push_str(&s[j..]);
            return key;
        }
    }
    match mode {
        MultiFileMode::All => String::new(),
        MultiFileMode::Dir => path.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        MultiFileMode::Single => s.into_owned(),
    }
}

/// The files a path stands for: itself, or for a directory its regular files sorted by path, plus (with
/// `recursive`) the files of its sub-directories.
pub fn expand_path(path: &Path, recursive: bool) -> std::io::Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut entries = BTreeSet::new();
    for e in std::fs::read_dir(path)? {
        let p = e?.path();
        if p.is_file() || (recursive && p.is_dir()) {
            entries.insert(p);
        }
    }
    let mut out = Vec::new();
    for p in entries {
        out.extend(expand_path(&p, recursive)?);
    }
    Ok(out)
}

/// Parent directories of `files`, sorted and unique.
pub fn parent_dirs(files: &[PathBuf]) -> Vec<PathBuf> {
    let set: BTreeSet<PathBuf> = files.iter().filter_map(|f| f.parent().map(Path::to_path_buf)).collect();
    set.into_iter().collect()
}

/// The ordered groups and which one is loaded.
#[derive(Debug, Clone, Default)]
pub struct FileGroups {
    // Group navigation and background loads share the catalogue. Only adding or removing groups copies it.
    groups: Arc<Vec<FileGroup>>,
    current: Option<usize>,
}

#[derive(Debug, Clone)]
struct FileGroup {
    key: GroupKey,
    paths: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
enum GroupKey {
    Files(String),
    Snapshot(SeriesFrame),
}

/// The zero-based snapshot index and physical time declared in a file series manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesFrame {
    pub manifest: PathBuf,
    pub index: usize,
    pub time: f64,
}

impl FileGroups {
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn current(&self) -> Option<usize> {
        self.current
    }

    pub fn paths(&self, index: usize) -> Option<&[PathBuf]> {
        self.groups.get(index).map(|g| g.paths.as_slice())
    }

    pub fn current_paths(&self) -> Option<&[PathBuf]> {
        self.current.and_then(|i| self.paths(i))
    }

    pub fn frame(&self, index: usize) -> Option<&SeriesFrame> {
        match &self.groups.get(index)?.key {
            GroupKey::Snapshot(frame) => Some(frame),
            GroupKey::Files(_) => None,
        }
    }

    pub fn current_frame(&self) -> Option<&SeriesFrame> {
        self.current.and_then(|i| self.frame(i))
    }

    pub fn clear(&mut self) {
        self.groups = Arc::default();
        self.current = None;
    }

    /// Add one file (not a directory) to its group; a file already in the group is not added twice. Returns the
    /// group index.
    pub fn add_file(&mut self, path: &Path, opts: &GroupOptions) -> usize {
        let key = group_key(path, opts.mode, opts.regex.as_ref());
        if let Some(i) = self.groups.iter().position(|g| matches!(&g.key, GroupKey::Files(k) if k == &key)) {
            self.add_to_group(i, path);
            return i;
        }
        Arc::make_mut(&mut self.groups).push(FileGroup { key: GroupKey::Files(key), paths: vec![path.to_path_buf()] });
        self.groups.len() - 1
    }

    /// Add a file to group `index` (no-op for a bad index or a file already there).
    pub fn add_to_group(&mut self, index: usize, path: &Path) {
        if self.groups.get(index).is_some_and(|g| !g.paths.iter().any(|p| p == path)) {
            Arc::make_mut(&mut self.groups)[index].paths.push(path.to_path_buf());
        }
    }

    /// Add a file or directory (made absolute first, as F3D does). Returns the group to load for the last input.
    pub fn add_path(&mut self, path: &Path, opts: &GroupOptions) -> std::io::Result<Option<usize>> {
        self.add_path_filtered(path, opts, |_| true)
    }

    pub(crate) fn add_path_filtered(
        &mut self,
        path: &Path,
        opts: &GroupOptions,
        mut include: impl FnMut(&Path) -> bool,
    ) -> std::io::Result<Option<usize>> {
        let abs = std::path::absolute(path)?;
        let files = expand_path(&abs, opts.recursive_dir_add)?;
        // A directory is scanned, not named: a manifest in it that does not parse is skipped with a warning instead of
        // failing the whole directory, and the snapshots an accepted manifest lists are not added again as plain files.
        let mut skip = BTreeSet::new();
        if abs.is_dir() {
            for f in files.iter().filter(|f| series::is_manifest(f)) {
                match series::read(f) {
                    Ok(entries) => skip.extend(entries.into_iter().filter_map(|(p, _)| std::path::absolute(p).ok())),
                    Err(e) => {
                        log::warn!("skipping file series {}: {e}", f.display());
                        skip.insert(f.clone());
                    }
                }
            }
        }
        let mut last = None;
        for f in files {
            if skip.contains(&f) {
                continue;
            }
            last = self.add_source(&f, opts, &mut include)?.or(last);
        }
        Ok(last)
    }

    /// Add one input. A series always contributes one group per accepted snapshot and selects the first one.
    fn add_source(
        &mut self,
        path: &Path,
        opts: &GroupOptions,
        mut include: impl FnMut(&Path) -> bool,
    ) -> std::io::Result<Option<usize>> {
        if !include(path) {
            return Ok(None);
        }
        if !series::is_manifest(path) {
            return Ok(Some(self.add_file(path, opts)));
        }
        self.add_series(path, None, include)
    }

    pub(crate) fn add_series(
        &mut self,
        path: &Path,
        requested_frame: Option<usize>,
        mut include: impl FnMut(&Path) -> bool,
    ) -> std::io::Result<Option<usize>> {
        let manifest = std::path::absolute(path)?;
        let entries = series::read(&manifest)?;
        let existing: BTreeMap<usize, usize> = (0..self.groups.len())
            .filter_map(|group| self.frame(group).filter(|f| f.manifest == manifest).map(|f| (f.index, group)))
            .collect();
        let mut selected = None;
        for (index, (snapshot, time)) in entries.into_iter().enumerate() {
            if !include(&snapshot) {
                continue;
            }
            let key = GroupKey::Snapshot(SeriesFrame { manifest: manifest.clone(), index, time });
            let group = if let Some(&group) = existing.get(&index) {
                let entry = &mut Arc::make_mut(&mut self.groups)[group];
                entry.key = key;
                entry.paths[0] = snapshot;
                group
            } else {
                Arc::make_mut(&mut self.groups).push(FileGroup { key, paths: vec![snapshot] });
                self.groups.len() - 1
            };
            if requested_frame.is_none_or(|requested| requested == index) {
                selected.get_or_insert(group);
            }
        }
        Ok(selected)
    }

    /// The index `delta` groups from the current one, wrapping around. Without a current group, forward goes to
    /// the first and backward to the last.
    pub fn relative(&self, delta: i64) -> Option<usize> {
        let n = self.groups.len() as i64;
        if n == 0 {
            return None;
        }
        let base = match self.current {
            Some(c) => c as i64,
            None if delta >= 0 => -1,
            None => n,
        };
        // `delta == 0` without a current group means the first one.
        let target = if self.current.is_none() && delta == 0 { 0 } else { base + delta };
        Some(target.rem_euclid(n) as usize)
    }

    pub fn set_current(&mut self, index: Option<usize>) {
        self.current = index.filter(|&i| i < self.groups.len());
    }

    /// Remove the current group. The next group (same index, wrapping) becomes current; `None` when none is left.
    pub fn remove_current(&mut self) {
        if let Some(c) = self.current {
            Arc::make_mut(&mut self.groups).remove(c);
            self.current = if self.groups.is_empty() { None } else { Some(c % self.groups.len()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("igv-fg-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn touch(p: &Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
    }

    fn opts(mode: MultiFileMode, re: Option<&str>, rec: bool) -> GroupOptions {
        GroupOptions { mode, regex: re.map(|r| Regex::new(r).unwrap()), recursive_dir_add: rec, remove_empty: false }
    }

    #[test]
    fn directories_skip_bad_series_and_the_snapshots_of_good_ones() {
        let d = tmp("series-dir");
        touch(&d.join("a_0.vtu"));
        touch(&d.join("a_1.vtu"));
        touch(&d.join("other.stl"));
        std::fs::write(
            d.join("a.vtu.series"),
            br#"{"file-series-version":"1.0","files":[{"name":"a_0.vtu","time":0},{"name":"a_1.vtu","time":1}]}"#,
        )
        .unwrap();
        std::fs::write(d.join("bad.series"), b"{not json").unwrap();
        let mut fg = FileGroups::default();
        fg.add_path(&d, &opts(MultiFileMode::Single, None, false)).unwrap();
        // One group per snapshot plus the STL; the bad manifest is skipped and the snapshots are not added twice.
        assert_eq!(fg.groups.len(), 3, "{:?}", fg.groups);
        assert_eq!((0..fg.groups.len()).filter(|&g| fg.frame(g).is_some()).count(), 2);
        // Named directly, a bad manifest is still an error.
        assert!(fg.add_path(&d.join("bad.series"), &opts(MultiFileMode::Single, None, false)).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn series_snapshots_stay_in_the_manifest_folder() {
        let d = tmp("series-escape");
        for name in ["../x.vtu", "/etc/x.vtu", "sub/../../x.vtu"] {
            let m = d.join("m.series");
            std::fs::write(&m, format!(r#"{{"file-series-version":"1.0","files":[{{"name":"{name}","time":0}}]}}"#))
                .unwrap();
            let e = series::read(&m).unwrap_err();
            assert!(e.to_string().contains("inside the manifest's folder"), "{name}: {e}");
        }
        let m = d.join("ok.series");
        std::fs::write(&m, br#"{"file-series-version":"1.0","files":[{"name":"./sub/x.vtu","time":0}]}"#).unwrap();
        assert_eq!(series::read(&m).unwrap()[0].0, d.join("./sub/x.vtu"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn mode_parse_and_option_warnings() {
        assert_eq!(MultiFileMode::parse("dir"), Some(MultiFileMode::Dir));
        assert_eq!(MultiFileMode::parse("bogus"), None);
        let (o, w) = GroupOptions::from_strings(Some("bogus"), Some("(unclosed"), true, true);
        assert_eq!(o.mode, MultiFileMode::Single);
        assert!(o.regex.is_none() && o.recursive_dir_add && o.remove_empty);
        assert_eq!(w.len(), 2, "{w:?}");
        let (o, w) = GroupOptions::from_strings(Some("all"), Some(""), false, false);
        assert_eq!((o.mode, o.regex.is_none(), w.len()), (MultiFileMode::All, true, 0));
    }

    #[test]
    fn keys_by_mode() {
        let p = Path::new("/m/a/x.stl");
        assert_eq!(group_key(p, MultiFileMode::Single, None), "/m/a/x.stl");
        assert_eq!(group_key(p, MultiFileMode::All, None), "");
        assert_eq!(group_key(p, MultiFileMode::Dir, None), "/m/a");
    }

    #[test]
    fn regex_key_replaces_captures_with_star() {
        let re = Regex::new(r"part(\d+)").unwrap();
        let k1 = group_key(Path::new("/m/foo-part1.xyz"), MultiFileMode::Single, Some(&re));
        let k2 = group_key(Path::new("/m/foo-part12.xyz"), MultiFileMode::Single, Some(&re));
        assert_eq!(k1, "/m/foo-part*.xyz");
        assert_eq!(k1, k2);
        // No match: the mode decides.
        assert_eq!(group_key(Path::new("/m/bar.xyz"), MultiFileMode::Dir, Some(&re)), "/m");
        // Two captures, an empty one (skipped) and a pattern with no groups (the key is the whole path).
        let two = Regex::new(r"(\d+)-(\d+)").unwrap();
        assert_eq!(group_key(Path::new("a1-22.x"), MultiFileMode::Single, Some(&two)), "a*-*.x");
        let empty = Regex::new(r"a(x*)b").unwrap();
        assert_eq!(group_key(Path::new("ab.x"), MultiFileMode::Single, Some(&empty)), "ab.x");
        let none = Regex::new(r"foo").unwrap();
        assert_eq!(group_key(Path::new("foo.x"), MultiFileMode::Single, Some(&none)), "foo.x");
    }

    #[test]
    fn grouping_single_all_dir() {
        let files = ["/m/a/1.stl", "/m/a/2.stl", "/m/b/3.stl", "/m/a/1.stl"].map(PathBuf::from);
        let build = |mode| {
            let mut g = FileGroups::default();
            for f in &files {
                g.add_file(f, &opts(mode, None, false));
            }
            g
        };
        let single = build(MultiFileMode::Single);
        assert_eq!(single.len(), 3, "a duplicate path is not a new group");
        let all = build(MultiFileMode::All);
        assert_eq!((all.len(), all.paths(0).unwrap().len()), (1, 3), "duplicates are not added twice");
        let dir = build(MultiFileMode::Dir);
        assert_eq!(dir.len(), 2);
        assert_eq!(dir.paths(0).unwrap().len(), 2);
        assert_eq!(dir.paths(1).unwrap(), [PathBuf::from("/m/b/3.stl")]);
    }

    #[test]
    fn regex_groups_parts_together() {
        let mut g = FileGroups::default();
        let o = opts(MultiFileMode::Single, Some(r"part(\d+)"), false);
        for f in ["/m/foo-part1.xyz", "/m/foo-part2.xyz", "/m/other.xyz", "/m/bar-part1.xyz"] {
            g.add_file(Path::new(f), &o);
        }
        assert_eq!(g.len(), 3);
        assert_eq!(g.paths(0).unwrap().len(), 2);
    }

    #[test]
    fn directory_expansion_flat_and_recursive() {
        let d = tmp("dirs");
        touch(&d.join("b.stl"));
        touch(&d.join("a.stl"));
        touch(&d.join("sub/c.stl"));
        touch(&d.join("sub/deeper/d.stl"));
        let names = |v: Vec<PathBuf>| -> Vec<String> {
            v.iter().map(|p| p.strip_prefix(&d).unwrap().to_string_lossy().replace('\\', "/")).collect()
        };
        assert_eq!(names(expand_path(&d, false).unwrap()), ["a.stl", "b.stl"]);
        assert_eq!(names(expand_path(&d, true).unwrap()), ["a.stl", "b.stl", "sub/c.stl", "sub/deeper/d.stl"]);
        // A plain file expands to itself, even a missing one (the loader reports it).
        assert_eq!(expand_path(&d.join("a.stl"), true).unwrap(), [d.join("a.stl")]);
        assert_eq!(expand_path(&d.join("missing.stl"), true).unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn add_path_directory_returns_last_group() {
        let d = tmp("addpath");
        touch(&d.join("a.stl"));
        touch(&d.join("b.stl"));
        let mut g = FileGroups::default();
        assert_eq!(g.add_path(&d, &opts(MultiFileMode::Single, None, false)).unwrap(), Some(1));
        assert_eq!(g.len(), 2);
        let mut all = FileGroups::default();
        assert_eq!(all.add_path(&d, &opts(MultiFileMode::All, None, false)).unwrap(), Some(0));
        assert_eq!(all.paths(0).unwrap().len(), 2);
        let empty = tmp("addpath-empty");
        assert_eq!(FileGroups::default().add_path(&empty, &opts(MultiFileMode::Single, None, false)).unwrap(), None);
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&empty);
    }

    #[test]
    fn navigation_wraps_and_remove_current() {
        let mut g = FileGroups::default();
        assert_eq!(g.relative(1), None);
        for f in ["/a", "/b", "/c"] {
            g.add_file(Path::new(f), &opts(MultiFileMode::Single, None, false));
        }
        assert_eq!(g.relative(1), Some(0));
        assert_eq!(g.relative(-1), Some(2));
        assert_eq!(g.relative(0), Some(0));
        g.set_current(Some(2));
        assert_eq!(g.relative(1), Some(0));
        assert_eq!(g.relative(-1), Some(1));
        assert_eq!(g.relative(0), Some(2));
        g.remove_current();
        assert_eq!((g.len(), g.current()), (2, Some(0)), "removing the last wraps to the first");
        g.set_current(Some(0));
        g.remove_current();
        assert_eq!(g.current_paths().unwrap(), [PathBuf::from("/b")]);
        g.remove_current();
        assert_eq!((g.len(), g.current()), (0, None));
        g.remove_current();
    }

    #[test]
    fn parent_dirs_sorted_unique() {
        let f = ["/m/b/1", "/m/a/2", "/m/b/3"].map(PathBuf::from);
        assert_eq!(parent_dirs(&f), [PathBuf::from("/m/a"), PathBuf::from("/m/b")]);
    }
}
