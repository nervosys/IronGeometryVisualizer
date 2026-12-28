//! The file-loading part of a session, transferable to a worker without the live scene or GPU backends.

use super::*;

pub struct FileLoad {
    loader: Arc<dyn Loader>,
    ahead: Arc<read_ahead::ReadAhead>,
    groups: FileGroups,
    group_opts: GroupOptions,
    files: Vec<PathBuf>,
    filters: Vec<Filter>,
    playback: Playback,
    force_reader: Option<String>,
    point_history: Option<f32>,
    reader_options: BTreeMap<String, String>,
}

pub struct PreparedFileLoad {
    scene: Option<Scene>,
    groups: FileGroups,
    files: Vec<PathBuf>,
    history: Vec<Value>,
    update: Update,
    output: Value,
    clock: Option<f64>,
}

enum Update {
    Keep,
    Replace { fit: bool },
    Append { started: Instant },
}

impl Session {
    /// Capture only the lightweight inputs needed to prepare a file command on another thread.
    pub fn file_load(&self) -> FileLoad {
        FileLoad {
            loader: Arc::clone(&self.loader),
            ahead: Arc::clone(&self.ahead),
            groups: self.groups.clone(),
            group_opts: self.group_opts.clone(),
            files: self.files.clone(),
            filters: self.filters.clone(),
            playback: self.playback,
            force_reader: self.options.force_reader.clone(),
            point_history: self.options.point_history,
            reader_options: self.options.reader_options.clone(),
        }
    }

    /// Install the prepared scene on its owning thread. Camera changes made during a keep-camera load survive.
    /// Commit file loads in order with respect to other file commands.
    pub fn finish_file_load(&mut self, load: PreparedFileLoad) -> Value {
        let PreparedFileLoad { scene, groups, files, history, update, mut output, clock } = load;
        self.groups = groups;
        self.files = files;
        self.history.extend(history);
        // The clock follows the loaded snapshot; the transport state (playing, speed) stays as it is now.
        self.playback.time = clock;
        match update {
            Update::Keep => {}
            Update::Replace { fit } => {
                self.scene = scene.expect("replacement scene");
                self.hash_cache = None;
                self.geometry_hash = None;
                self.last_frame = None;
                if fit {
                    self.reset_camera();
                }
                self.after_install();
            }
            Update::Append { started } => {
                self.scene.merge(scene.expect("append scene"));
                output = self.scene.stats();
                output["load_ms"] = json!(started.elapsed().as_secs_f64() * 1000.0);
                self.after_install();
            }
        }
        output
    }
}

impl FileLoad {
    pub fn supports(name: &str) -> bool {
        matches!(
            name,
            "open"
                | "reload"
                | "clear"
                | "load_file_group"
                | "load_next_file_group"
                | "load_previous_file_group"
                | "remove_current_file_group"
                | "add_current_directories"
                | "seek_time"
                | "jump_to_frame"
                | "advance_animation"
        )
    }

    /// A session with the file state, the filter pipeline and the playback clock, but no scene or backends.
    pub(crate) fn scratch(self) -> Session {
        let mut scratch = Session::new(self.loader);
        scratch.ahead = self.ahead;
        scratch.files = self.files;
        scratch.groups = self.groups;
        scratch.group_opts = self.group_opts;
        scratch.filters = self.filters;
        scratch.playback = self.playback;
        scratch.options.force_reader = self.force_reader;
        scratch.options.point_history = self.point_history;
        scratch.options.reader_options = self.reader_options;
        scratch
    }

    pub fn command(self, name: &str, params: Value) -> Result<PreparedFileLoad, CommandError> {
        self.scratch().prepare_file_command(name, params)
    }

    /// Expand paths and prepare the first group at startup, or the last added group after a drop.
    pub fn paths(
        self,
        paths: &[PathBuf],
        mut include: impl FnMut(&Path) -> bool,
        first_group: bool,
    ) -> Result<Option<PreparedFileLoad>, CommandError> {
        let mut scratch = self.scratch();
        let mut last = None;
        for path in paths {
            last = scratch.add_path_filtered(path, &mut include)?.or(last);
        }
        let target = if first_group { (!scratch.groups.is_empty()).then_some(0) } else { last };
        target.map(|index| scratch.prepare_file_command("load_file_group", json!({"index": index}))).transpose()
    }
}

impl Session {
    fn prepare_file_command(mut self, name: &str, params: Value) -> Result<PreparedFileLoad, CommandError> {
        if !FileLoad::supports(name) {
            return Err(CommandError::params(format!("{name} is not a file command")));
        }
        let mut update = match name {
            "add_current_directories" if self.files.is_empty() => Update::Keep,
            "reload" | "clear" => Update::Replace { fit: false },
            "load_next_file_group" | "load_previous_file_group" | "load_file_group" => {
                Update::Replace { fit: !self.groups.is_empty() && params["keep_camera"] != true }
            }
            "seek_time" | "jump_to_frame" | "advance_animation" => Update::Replace { fit: false },
            "open"
                if params["append"] == true
                    && !params["path"].as_str().is_some_and(|p| series::is_manifest(Path::new(p))) =>
            {
                Update::Replace { fit: false }
            }
            _ => Update::Replace { fit: true },
        };
        // Load only the appended file and merge it into the live scene once it is ready. With a filter pipeline every
        // file is read again instead, so the filters run on the whole group (see `open_at`).
        let append =
            (name == "open" && params["append"] == true && params.get("frame").is_none() && self.filters.is_empty())
                .then(|| params["path"].as_str().map(Path::new))
                .flatten()
                .filter(|path| !series::is_manifest(path));
        let output = if let Some(path) = append {
            let started = Instant::now();
            self.scene = self
                .loader
                .load_with_format(path, self.options.force_reader.as_deref())
                .map_err(|e| CommandError::new(e.code(), e.to_string()))?;
            self.files.push(path.to_path_buf());
            self.register_open(path, true);
            self.history.push(json!({"name": name, "params": params}));
            update = Update::Append { started };
            Value::Null
        } else {
            let output = self.execute(name, params)?;
            if output["cleared"] == true {
                update = Update::Replace { fit: false };
            }
            if output["loaded"] == false {
                update = Update::Keep;
            }
            output
        };
        Ok(PreparedFileLoad {
            scene: (!matches!(update, Update::Keep)).then_some(self.scene),
            groups: self.groups,
            files: self.files,
            history: self.history,
            update,
            output,
            clock: self.playback.time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::{FormatInfo, LoadError};
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    struct TestLoader {
        entered: mpsc::Sender<()>,
        resume: Arc<Barrier>,
    }

    impl Loader for TestLoader {
        fn load(&self, path: &Path) -> Result<Scene, LoadError> {
            if path.ends_with("missing.vtu") {
                return Err(LoadError::NotFound(path.display().to_string()));
            }
            if path.ends_with("second.vtu") {
                self.entered.send(()).unwrap();
                self.resume.wait();
            }
            Ok(Scene::new(path.file_stem().unwrap().to_string_lossy()))
        }

        fn formats(&self) -> Vec<FormatInfo> {
            Vec::new()
        }
    }

    #[test]
    fn background_step_keeps_the_live_camera_and_records_the_new_file() {
        let (entered, signal) = mpsc::channel();
        let resume = Arc::new(Barrier::new(2));
        let mut session = Session::new(Arc::new(TestLoader { entered, resume: Arc::clone(&resume) }));
        session.add_path(Path::new("first.vtu")).unwrap();
        session.add_path(Path::new("second.vtu")).unwrap();
        session.add_path(Path::new("missing.vtu")).unwrap();
        session.execute("load_file_group", json!({"index": 0})).unwrap();

        let input = session.file_load();
        let worker = std::thread::spawn(move || input.command("load_next_file_group", json!({"keep_camera": true})));
        signal.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(session.scene.name, "first");
        assert_eq!(session.groups.current(), Some(0));
        session.camera.eye[0] += 3.0;
        let updated_eye = session.camera.eye;
        resume.wait();

        let output = session.finish_file_load(worker.join().unwrap().unwrap());
        assert_eq!(session.camera.eye, updated_eye);
        assert_eq!(output["file_group"]["index"], 1);
        assert_eq!(session.scene.name, "second");
        let actual = session.execute("history", json!({})).unwrap();
        assert!(actual["commands"][1]["params"]["path"].as_str().unwrap().ends_with("second.vtu"));

        let failed = session.file_load().command("load_next_file_group", json!({}));
        assert_eq!(failed.err().unwrap().code, "not_found");
        assert_eq!(session.groups.current(), Some(1));
        assert_eq!(session.scene.name, "second");
    }
}
