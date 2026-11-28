//! Background execution of CFD filters and queries.

use crate::{CommandError, FileGroups, Filter, Session};
use igv_scene::{Loader, MeshData, PbrMaterial, Texture, VolumeMesh};
use serde_json::{Value, json};
use std::sync::Arc;

/// Inputs to a CFD command. The worker shares the original geometry and fields, and the file groups (`pathlines`
/// loads the snapshots of the series through the loader).
pub struct CfdJob {
    loader: Arc<dyn Loader>,
    groups: FileGroups,
    meshes: Vec<Arc<MeshData>>,
    volumes: Vec<Arc<VolumeMesh>>,
    revision: u64,
    name: String,
    params: Value,
}

/// The command result and any geometry to insert on the session's owning thread.
pub struct PreparedCfd {
    revision: u64,
    history: Vec<Value>,
    /// The command, when it joins the filter pipeline.
    filters: Vec<Filter>,
    mesh: Option<Arc<MeshData>>,
    /// The material of the new mesh (`lic`), with its textures; texture indices count from 0 in `textures`.
    material: Option<Box<(PbrMaterial, Vec<Texture>)>>,
    output: Value,
}

impl PreparedCfd {
    /// Take a read-only result for formatting and disposal on the worker thread.
    pub fn take_query_output(&mut self) -> Option<Value> {
        self.history.is_empty().then(|| std::mem::take(&mut self.output))
    }
}

impl CfdJob {
    pub fn supports(name: &str) -> bool {
        matches!(
            name,
            "slice"
                | "clip"
                | "iso_surface"
                | "contour"
                | "glyphs"
                | "streamlines"
                | "field_lines"
                | "pathlines"
                | "probe"
                | "line_plot"
                | "boundary_plot"
                | "report"
                | "lic"
        )
    }

    pub fn run(self) -> Result<PreparedCfd, CommandError> {
        let Self { loader, groups, meshes, volumes, revision, name, params } = self;
        let mut scratch = Session::new(loader);
        scratch.groups = groups;
        let source_meshes = meshes.len();
        scratch.scene.meshes = meshes;
        scratch.scene.volumes = volumes;
        let output = scratch.execute(&name, params)?;
        // The scratch scene starts without materials or textures, so any it has belong to the new mesh.
        let material = scratch
            .scene
            .instances
            .last()
            .and_then(|inst| inst.material)
            .and_then(|m| scratch.scene.materials.get(m).cloned())
            .map(|m| Box::new((m, std::mem::take(&mut scratch.scene.textures))));
        let mesh = scratch.scene.meshes.into_iter().nth(source_meshes);
        Ok(PreparedCfd { revision, history: scratch.history, filters: scratch.filters, mesh, material, output })
    }
}

impl Session {
    /// Capture shared inputs for processing away from the window event loop.
    pub fn cfd_job(&self, name: &str, params: &Value) -> Option<CfdJob> {
        if !CfdJob::supports(name) || !params.is_object() {
            return None;
        }
        Some(CfdJob {
            loader: Arc::clone(&self.loader),
            groups: self.groups.clone(),
            meshes: self.scene.meshes.clone(),
            volumes: self.scene.volumes.clone(),
            revision: self.scene.revision,
            name: name.into(),
            params: params.clone(),
        })
    }

    /// Publish the result and preserve the regular command's replay behavior.
    pub fn finish_cfd_job(&mut self, result: PreparedCfd) -> Result<Value, CommandError> {
        let PreparedCfd { revision, history, filters, mesh, material, mut output } = result;
        if revision != self.scene.revision {
            return Err(CommandError::new("scene_changed", "the scene changed while the CFD command was running"));
        }
        if let Some(mesh) = mesh {
            let material = material.map(|boxed| {
                let (mut m, textures) = *boxed;
                let offset = self.scene.textures.len();
                for slot in [
                    &mut m.base_color_texture,
                    &mut m.metallic_roughness_texture,
                    &mut m.normal_texture,
                    &mut m.occlusion_texture,
                    &mut m.emissive_texture,
                ] {
                    *slot = slot.map(|t| t + offset);
                }
                self.scene.textures.extend(textures);
                self.scene.materials.push(m);
                self.scene.materials.len() - 1
            });
            let instance = self.scene.add_mesh(mesh, material);
            output["instance"] = json!(instance);
            output["mesh"] = json!(self.scene.meshes.len() - 1);
            // `lic` hides its source mesh, which the worker's scene had no instances of.
            if let Some(i) = output.get("hide_mesh").and_then(Value::as_u64) {
                output["hidden_instances"] = json!(self.hide_mesh_instances(i as usize));
            }
        }
        self.history.extend(history);
        for f in filters {
            self.push_filter(&f.name, &f.params);
        }
        self.refresh_union(false);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::{FormatInfo, LoadError, ScalarArray, ScalarLocation, Scene};
    use std::path::Path;

    struct NoLoader;

    impl Loader for NoLoader {
        fn load(&self, _: &Path) -> Result<Scene, LoadError> {
            unreachable!("CFD jobs use the loaded scene")
        }

        fn formats(&self) -> Vec<FormatInfo> {
            Vec::new()
        }
    }

    #[test]
    fn background_surface_queries_share_geometry_and_leave_the_scene_intact() {
        let mut session = Session::new(Arc::new(NoLoader));
        session.scene.add_mesh(
            MeshData {
                name: "wall".into(),
                positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                indices: vec![0, 1, 2],
                lines: vec![0, 1, 1, 2, 2, 0],
                scalars: vec![ScalarArray {
                    name: "p".into(),
                    location: ScalarLocation::Point,
                    components: 1,
                    values: vec![40.0, 41.0, 42.0],
                    units: None,
                }],
                ..Default::default()
            },
            None,
        );
        let revision = session.scene.revision;
        for (command, params) in [
            ("probe", json!({"mesh": 0, "point": [0.25, 0.25, 0.1]})),
            ("line_plot", json!({"mesh": 0, "a": [0, 0, 0], "b": [1, 0, 0], "samples": 5, "field": "p"})),
            ("boundary_plot", json!({"mesh": 0, "field": "p", "samples": 9})),
            ("report", json!({"meshes": ["wall"], "fields": ["p"]})),
        ] {
            let expected = session.execute(command, params.clone()).unwrap();
            let job = session.cfd_job(command, &params).unwrap();
            assert!(Arc::ptr_eq(&session.scene.meshes[0], &job.meshes[0]));
            let mut result = std::thread::spawn(move || job.run()).join().unwrap().unwrap();
            assert_eq!(result.take_query_output(), Some(expected));
            assert_eq!(session.finish_cfd_job(result).unwrap(), Value::Null);
        }
        assert_eq!(session.scene.revision, revision);
        assert_eq!(session.scene.meshes.len(), 1);
        assert_eq!(session.execute("history", json!({})).unwrap()["commands"], json!([]));
    }

    #[test]
    fn background_volume_commands_match_regular_results_and_history() {
        let mut session = Session::new(Arc::new(NoLoader));
        session.scene.add_mesh(MeshData::default(), None);
        session.scene.add_volume(VolumeMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            tets: vec![[0, 1, 2, 3]],
            scalars: vec![ScalarArray {
                name: "p".into(),
                location: ScalarLocation::Cell,
                components: 1,
                values: vec![42.0],
                units: None,
            }],
            ..Default::default()
        });
        let mut reference = Session::new(Arc::new(NoLoader));
        reference.scene = session.scene.clone();
        let params = json!({"origin": [0.25, 0.0, 0.0], "normal": [1, 0, 0], "name": "cut"});
        let job = session.cfd_job("slice", &params).unwrap();
        assert!(Arc::ptr_eq(&session.scene.volumes[0], &job.volumes[0]));
        let worker = std::thread::spawn(move || job.run());
        session.camera.eye[0] += 1.0;
        let result = session.finish_cfd_job(worker.join().unwrap().unwrap()).unwrap();
        assert_eq!(result, reference.execute("slice", params.clone()).unwrap());
        assert_eq!(result["mesh"], 1);

        for (name, query) in [
            ("probe", json!({"point": [0.1, 0.1, 0.1]})),
            ("line_plot", json!({"a": [-0.5, 0.1, 0.1], "b": [0.5, 0.1, 0.1], "samples": 5, "field": "p"})),
        ] {
            let prepared = session.cfd_job(name, &query).unwrap().run().unwrap();
            assert_eq!(session.finish_cfd_job(prepared).unwrap(), reference.execute(name, query).unwrap());
        }
        assert_eq!(session.scene.meshes.len(), 2);
        assert_eq!(session.execute("history", json!({})).unwrap(), reference.execute("history", json!({})).unwrap());

        // lic: the texture and material come back with the mesh, and the source is hidden as in the session
        let mut reference = Session::new(Arc::new(NoLoader));
        reference.scene = session.scene.clone();
        let cut = session.scene.meshes.len() - 1;
        {
            let m = Arc::make_mut(&mut session.scene.meshes[cut]);
            m.scalars.push(ScalarArray {
                name: "U".into(),
                location: ScalarLocation::Point,
                components: 3,
                values: m.positions.iter().flat_map(|p| [-p[2], p[1], 0.0]).collect(),
                units: None,
            });
        }
        reference.scene = session.scene.clone();
        session.scene.textures.push(Texture {
            name: "other".into(),
            width: 1,
            height: 1,
            srgb: true,
            rgba8: vec![0; 4],
        });
        reference.scene.textures = session.scene.textures.clone();
        let lic = json!({"mesh": "cut", "field": "U", "resolution": 16});
        let prepared = session.cfd_job("lic", &lic).unwrap().run().unwrap();
        let result = session.finish_cfd_job(prepared).unwrap();
        assert_eq!(result, reference.execute("lic", lic).unwrap());
        assert_eq!(session.scene.instances, reference.scene.instances);
        assert_eq!(session.scene.materials, reference.scene.materials);
        assert_eq!(session.scene.textures, reference.scene.textures);
        assert_eq!(session.scene.materials.last().unwrap().base_color_texture, Some(1));

        let prepared = session.cfd_job("slice", &params).unwrap().run().unwrap();
        session.execute("clear", json!({})).unwrap();
        assert_eq!(session.finish_cfd_job(prepared).unwrap_err().code, "scene_changed");
        assert!(session.scene.meshes.is_empty());
    }
}
