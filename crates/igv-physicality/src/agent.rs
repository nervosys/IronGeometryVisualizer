//! Forwarding bridge exposing `igv-command` under Physicality's `viz.*` agent tool namespace so one schema serves
//! both IronGeometryVisualizer and Physicality.

use crate::convert::{add_findings_to_scene, to_igv_scene};
use igv_command::{CommandError, Session};
use physicality_viz_core::{Finding, Scene as PhysScene};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Agent-facing tool description derived directly from [`igv_command::specs`] plus Physicality scene adapters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VizToolSpec {
    pub name: String,
    pub summary: String,
    /// JSON Schema of the parameter object.
    pub params: Value,
}

/// Stateful bridge forwarding Physicality `viz.*` tool invocations to an [`igv_command::Session`].
pub struct VizToolBridge {
    session: Session,
}

impl VizToolBridge {
    pub fn new(session: Session) -> Self {
        Self { session }
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub fn into_session(self) -> Session {
        self.session
    }

    /// Unified tool schema list: Physicality-native `viz.load_scene`, `viz.add_findings`, `viz.snapshot` plus every
    /// `igv-command` capability prefixed with `viz.`.
    pub fn tool_specs() -> Vec<VizToolSpec> {
        let mut out = vec![
            VizToolSpec {
                name: "viz.load_scene".into(),
                summary: "Load a physicality-viz-core Scene (and optional Findings) into the active IGV session".into(),
                params: json!({
                    "type": "object",
                    "required": ["scene"],
                    "properties": {
                        "scene": { "type": "object", "description": "Serialized physicality_viz_core::Scene" },
                        "findings": { "type": "array", "description": "Optional list of physicality_viz_core::Finding" }
                    }
                }),
            },
            VizToolSpec {
                name: "viz.add_findings".into(),
                summary: "Attach physicality_viz_core::Finding markers and 3D callout annotations to the active scene"
                    .into(),
                params: json!({
                    "type": "object",
                    "required": ["findings"],
                    "properties": {
                        "findings": { "type": "array", "description": "List of physicality_viz_core::Finding" }
                    }
                }),
            },
            VizToolSpec {
                name: "viz.snapshot".into(),
                summary: "Render a snapshot of the active scene (alias for viz.render with optional width/height)"
                    .into(),
                params: json!({
                    "type": "object",
                    "properties": {
                        "width": { "type": "integer", "minimum": 1 },
                        "height": { "type": "integer", "minimum": 1 },
                        "path": { "type": "string" },
                        "backend": { "type": "string" },
                        "minimal": { "type": "boolean" }
                    }
                }),
            },
        ];
        for spec in igv_command::specs() {
            out.push(VizToolSpec {
                name: format!("viz.{}", spec.name),
                summary: spec.summary.to_string(),
                params: spec.params,
            });
        }
        out
    }

    /// Execute a Physicality `viz.*` tool call (or bare `igv-command` name) against the underlying [`Session`].
    pub fn call(&mut self, tool_name: &str, params: Value) -> Result<Value, CommandError> {
        let name = tool_name.strip_prefix("viz.").unwrap_or(tool_name);
        match name {
            "load_scene" => self.load_scene(params),
            "add_findings" => self.add_findings(params),
            "snapshot" => self.snapshot(params),
            other => self.session.execute(other, params),
        }
    }

    fn load_scene(&mut self, params: Value) -> Result<Value, CommandError> {
        let scene_val = params
            .get("scene")
            .ok_or_else(|| CommandError::new("invalid_params", "viz.load_scene requires a `scene` object"))?;
        let pscene: PhysScene = serde_json::from_value(scene_val.clone())
            .map_err(|e| CommandError::new("invalid_params", format!("invalid physicality scene: {e}")))?;
        let findings: Vec<Finding> = match params.get("findings") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())
                .map_err(|e| CommandError::new("invalid_params", format!("invalid findings array: {e}")))?,
            _ => Vec::new(),
        };
        let (mut scene, camera, options) = to_igv_scene(&pscene);
        add_findings_to_scene(&mut scene, &findings, None);
        scene.touch();
        let banners = scene.banners.clone();
        let annotations = scene.annotations.len();
        let provenance = scene.provenance.clone();
        self.session.scene = scene;
        self.session.camera = camera;
        self.session.options = options;
        let stats = self.session.scene.stats();
        Ok(json!({
            "stats": stats,
            "banners": banners,
            "annotations": annotations,
            "provenance": provenance,
        }))
    }

    fn add_findings(&mut self, params: Value) -> Result<Value, CommandError> {
        let arr = params
            .get("findings")
            .ok_or_else(|| CommandError::new("invalid_params", "viz.add_findings requires a `findings` array"))?;
        let findings: Vec<Finding> = serde_json::from_value(arr.clone())
            .map_err(|e| CommandError::new("invalid_params", format!("invalid findings array: {e}")))?;
        add_findings_to_scene(&mut self.session.scene, &findings, None);
        Ok(json!({
            "annotations": self.session.scene.annotations.len(),
            "banners": self.session.scene.banners,
        }))
    }

    fn snapshot(&mut self, mut params: Value) -> Result<Value, CommandError> {
        if let Some(obj) = params.as_object_mut() {
            if let Some(w) = obj.remove("width").and_then(|v| v.as_u64()) {
                self.session.options.width = w.clamp(1, u64::from(u32::MAX)) as u32;
            }
            if let Some(h) = obj.remove("height").and_then(|v| v.as_u64()) {
                self.session.options.height = h.clamp(1, u64::from(u32::MAX)) as u32;
            }
        }
        self.session.execute("render", params)
    }
}
