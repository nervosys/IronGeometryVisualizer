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
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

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
    groups: Vec<(String, Vec<PathBuf>)>,
    current: Option<usize>,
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
        self.groups.get(index).map(|g| g.1.as_slice())
    }

    pub fn current_paths(&self) -> Option<&[PathBuf]> {
        self.current.and_then(|i| self.paths(i))
    }

    pub fn clear(&mut self) {
        self.groups.clear();
        self.current = None;
    }

    /// Add one file (not a directory) to its group; a file already in the group is not added twice. Returns the
    /// group index.
    pub fn add_file(&mut self, path: &Path, opts: &GroupOptions) -> usize {
        let key = group_key(path, opts.mode, opts.regex.as_ref());
        if let Some(i) = self.groups.iter().position(|g| g.0 == key) {
            if !self.groups[i].1.iter().any(|p| p == path) {
                self.groups[i].1.push(path.to_path_buf());
            }
            return i;
        }
        self.groups.push((key, vec![path.to_path_buf()]));
        self.groups.len() - 1
    }

    /// Add a file to group `index` (no-op for a bad index or a file already there).
    pub fn add_to_group(&mut self, index: usize, path: &Path) {
        if let Some(g) = self.groups.get_mut(index) {
            if !g.1.iter().any(|p| p == path) {
                g.1.push(path.to_path_buf());
            }
        }
    }

    /// Add a file or directory (made absolute first, as F3D does). Returns the index of the last group touched.
    pub fn add_path(&mut self, path: &Path, opts: &GroupOptions) -> std::io::Result<Option<usize>> {
        let abs = std::path::absolute(path)?;
        let mut last = None;
        for f in expand_path(&abs, opts.recursive_dir_add)? {
            last = Some(self.add_file(&f, opts));
        }
        Ok(last)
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
            self.groups.remove(c);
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
