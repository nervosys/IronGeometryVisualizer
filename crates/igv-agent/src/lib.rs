//! Agent interface: MCP (stdio, newline-delimited JSON-RPC 2.0) plus plain JSON-RPC command calls.

use igv_command::{CommandError, Session, encode_png, specs};
use serde_json::{Value, json};
use std::io::{BufRead, Write};

const SUPPORTED: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
const INSTRUCTIONS: &str = "IronGeometryVisualizer. Call `describe` first to learn formats, backends and commands. \
Then `open` a file and `render`; `render` with `inline: true` (the default when no `path` is given) returns the PNG as an image.";

/// Standard base64 (with padding).
pub fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

fn err(id: Value, code: i64, message: &str, data: Option<Value>) -> Value {
    let mut e = json!({"code": code, "message": message});
    if let Some(d) = data {
        e["data"] = d;
    }
    json!({"jsonrpc": "2.0", "id": id, "error": e})
}

fn ok(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn tools_list() -> Value {
    let tools: Vec<Value> = specs()
        .into_iter()
        .map(|s| {
            let mut schema = s.params.clone();
            if s.name == "render" {
                if !schema.get("properties").is_some_and(Value::is_object) {
                    schema["properties"] = json!({});
                }
                schema["properties"]["inline"] = json!({
                    "type": "boolean",
                    "description": "Return the PNG inline as an image content block (default true when no path is given)."
                });
            }
            json!({"name": s.name, "description": s.summary, "inputSchema": schema})
        })
        .collect();
    json!({"tools": tools})
}

fn tool_error(e: &CommandError) -> Value {
    let text = json!({"code": e.code, "message": e.message}).to_string();
    json!({"content": [{"type": "text", "text": text}], "isError": true})
}

/// Lightweight scene state captured before and after a command to compute structured `scene_diff` payloads for agents.
struct SceneSnap {
    revision: u64,
    meshes: usize,
    points: usize,
    splats: usize,
    volumes: usize,
    triangles: usize,
    instances: Vec<(String, bool)>,
    bounds: Option<([f64; 3], [f64; 3])>,
}

impl SceneSnap {
    fn capture(scene: &igv_scene::Scene) -> Self {
        let triangles = scene.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let instances = scene.instances.iter().map(|i| (i.name.clone(), i.visible)).collect();
        let b = scene.bounds();
        let bounds = (!b.is_empty()).then_some((b.min, b.max));
        Self {
            revision: scene.revision,
            meshes: scene.meshes.len(),
            points: scene.points.len(),
            splats: scene.splats.len(),
            volumes: scene.volumes.len(),
            triangles,
            instances,
            bounds,
        }
    }

    fn diff(&self, after: &Self) -> Option<Value> {
        if self.revision == after.revision {
            return None;
        }
        const CAP: usize = 50;
        let common = self.instances.len().min(after.instances.len());
        let visibility_changed: Vec<Value> = (0..common)
            .filter(|&i| self.instances[i].0 == after.instances[i].0 && self.instances[i].1 != after.instances[i].1)
            .take(CAP)
            .map(|i| json!({"index": i, "name": after.instances[i].0, "visible": after.instances[i].1}))
            .collect();
        let added_instances: Vec<Value> = if after.instances.len() > self.instances.len() {
            (self.instances.len()..after.instances.len())
                .take(CAP)
                .map(|i| json!({"index": i, "name": after.instances[i].0, "visible": after.instances[i].1}))
                .collect()
        } else {
            Vec::new()
        };
        let removed_instances = self.instances.len().saturating_sub(after.instances.len());
        Some(json!({
            "revision_before": self.revision,
            "revision_after": after.revision,
            "meshes_delta": after.meshes as isize - self.meshes as isize,
            "points_delta": after.points as isize - self.points as isize,
            "splats_delta": after.splats as isize - self.splats as isize,
            "volumes_delta": after.volumes as isize - self.volumes as isize,
            "triangles_delta": after.triangles as isize - self.triangles as isize,
            "instances_delta": after.instances.len() as isize - self.instances.len() as isize,
            "added_instances": added_instances,
            "removed_instances": removed_instances,
            "visibility_changed": visibility_changed,
            "bounds_changed": self.bounds != after.bounds,
        }))
    }
}

fn execute_with_diff(session: &mut Session, name: &str, args: Value) -> Result<Value, CommandError> {
    let before = SceneSnap::capture(&session.scene);
    let mut result = session.execute(name, args)?;
    let after = SceneSnap::capture(&session.scene);
    if let (Some(diff), Some(obj)) = (before.diff(&after), result.as_object_mut()) {
        obj.entry("scene_diff").or_insert(diff);
    }
    Ok(result)
}

fn tools_call(session: &mut Session, params: &Value) -> Result<Value, Value> {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return Err(json!("missing tool name"));
    };
    let mut args = match params.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(a @ Value::Object(_)) => a.clone(),
        Some(_) => return Err(json!("arguments must be an object")),
    };
    let mut inline = None;
    if let Some(m) = args.as_object_mut() {
        if let Some(v) = m.remove("inline") {
            inline = v.as_bool();
        }
    }
    if !specs().iter().any(|s| s.name == name) {
        return Ok(tool_error(&CommandError::new("unknown_command", format!("unknown tool `{name}`"))));
    }
    let has_path = args.get("path").is_some_and(|p| !p.is_null());
    match execute_with_diff(session, name, args) {
        Err(e) => Ok(tool_error(&e)),
        Ok(result) => {
            let text = serde_json::to_string_pretty(&result).unwrap_or_else(|_| result.to_string());
            let mut content = vec![json!({"type": "text", "text": text})];
            if name == "render" && inline.unwrap_or(!has_path) {
                if let Some(frame) = &session.last_frame {
                    match encode_png(&frame.image) {
                        Ok(png) => {
                            content.push(json!({"type": "image", "data": base64_encode(&png), "mimeType": "image/png"}))
                        }
                        Err(e) => return Ok(tool_error(&e)),
                    }
                }
            }
            Ok(json!({"content": content, "structuredContent": result}))
        }
    }
}

fn handle_one(session: &mut Session, msg: Value) -> Option<Value> {
    let Some(obj) = msg.as_object() else {
        return Some(err(Value::Null, -32600, "Invalid Request", None));
    };
    let id = obj.get("id").cloned();
    let valid_id = id.as_ref().is_none_or(|i| i.is_string() || i.is_number() || i.is_null());
    let Some(method) = obj.get("method").and_then(Value::as_str).filter(|_| valid_id) else {
        if obj.contains_key("result") || obj.contains_key("error") {
            return None;
        }
        return Some(err(id.unwrap_or(Value::Null), -32600, "Invalid Request", None));
    };
    let params = obj.get("params").cloned().unwrap_or(Value::Null);
    let notification = id.is_none();
    let rid = id.unwrap_or(Value::Null);
    let reply = match method {
        "initialize" => {
            let req = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("");
            let ver = SUPPORTED.iter().find(|v| **v == req).unwrap_or(&SUPPORTED[0]);
            ok(
                rid,
                json!({
                    "protocolVersion": ver,
                    "serverInfo": {"name": "igv", "version": env!("CARGO_PKG_VERSION")},
                    "capabilities": {"tools": {"listChanged": false}},
                    "instructions": INSTRUCTIONS,
                }),
            )
        }
        "ping" => ok(rid, json!({})),
        "tools/list" => ok(rid, tools_list()),
        "tools/call" => match tools_call(session, &params) {
            Ok(r) => ok(rid, r),
            Err(m) => err(rid, -32602, "Invalid params", Some(m)),
        },
        m if m.starts_with("notifications/") => return None,
        m if specs().iter().any(|s| s.name == m) => {
            let p = match params {
                Value::Null => json!({}),
                p @ Value::Object(_) => p,
                _ => {
                    return if notification {
                        None
                    } else {
                        Some(err(rid, -32602, "Invalid params", Some(json!("params must be an object"))))
                    };
                }
            };
            match execute_with_diff(session, m, p) {
                Ok(r) => ok(rid, r),
                Err(e) => err(rid, -32000, &e.message, Some(json!({"code": e.code, "message": e.message}))),
            }
        }
        _ => err(rid, -32601, "Method not found", None),
    };
    if notification { None } else { Some(reply) }
}

/// Handle one parsed JSON-RPC message or batch; `None` means nothing to send.
pub fn handle_message(session: &mut Session, msg: Value) -> Option<Value> {
    match msg {
        Value::Array(items) => {
            if items.is_empty() {
                return Some(err(Value::Null, -32600, "Invalid Request", None));
            }
            let replies: Vec<Value> = items.into_iter().filter_map(|m| handle_one(session, m)).collect();
            if replies.is_empty() { None } else { Some(Value::Array(replies)) }
        }
        other => handle_one(session, other),
    }
}

/// Serve newline-delimited JSON-RPC until `input` ends.
pub fn serve<R: BufRead, W: Write>(session: &mut Session, input: R, mut output: W) -> std::io::Result<()> {
    for line in input.split(b'\n') {
        let line = line?;
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(text) {
            Ok(v) => handle_message(session, v),
            Err(e) => {
                eprintln!("igv: parse error: {e}");
                Some(err(Value::Null, -32700, "Parse error", None))
            }
        };
        if let Some(r) = reply {
            writeln!(output, "{r}")?;
            output.flush()?;
        }
    }
    Ok(())
}

/// Serve on stdin/stdout.
pub fn serve_stdio(session: &mut Session) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    serve(session, stdin.lock(), std::io::stdout().lock())
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::*;
    use std::path::Path;
    use std::sync::Arc;

    struct L;
    impl Loader for L {
        fn load(&self, _p: &Path) -> Result<Scene, LoadError> {
            let mut s = Scene::new("tri");
            s.add_mesh(
                MeshData {
                    name: "tri".into(),
                    positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                },
                None,
            );
            Ok(s)
        }
        fn formats(&self) -> Vec<FormatInfo> {
            vec![]
        }
    }
    struct Flat;
    impl RenderBackend for Flat {
        fn name(&self) -> &str {
            "flat"
        }
        fn render(&mut self, _s: &Scene, _c: &Camera, o: &RenderOptions) -> Result<RenderOutput, RenderError> {
            Ok(RenderOutput {
                image: Image::new(o.width, o.height),
                meta: FrameMeta { backend: "flat".into(), samples: 1, ..Default::default() },
            })
        }
    }

    fn run(lines: &[&str]) -> Vec<Value> {
        let mut s = Session::new(Arc::new(L));
        s.add_backend("wgpu", Box::new(Flat));
        let input = lines.join("\n");
        let mut out = Vec::new();
        serve(&mut s, input.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    fn b64_decode(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let (mut acc, mut bits) = (0u32, 0);
        for c in s.bytes().filter(|c| *c != b'=') {
            let v = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                _ => 63,
            } as u32;
            acc = acc << 6 | v;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((acc >> bits) as u8);
                acc &= (1 << bits) - 1;
            }
        }
        out
    }

    #[test]
    fn base64_vectors() {
        for (i, o) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64_encode(i.as_bytes()), o);
        }
    }

    #[test]
    fn handshake_and_negotiation() {
        let r = run(&[
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"ping"}"#,
        ]);
        assert_eq!(r.len(), 3);
        assert_eq!(r[0]["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(r[0]["result"]["serverInfo"]["name"], "igv");
        assert_eq!(r[1]["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(r[2]["result"], json!({}));
    }

    #[test]
    fn tools_list_has_all_specs() {
        let r = run(&[r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#]);
        let tools = r[0]["result"]["tools"].as_array().unwrap();
        for s in specs() {
            let t = tools.iter().find(|t| t["name"] == s.name).unwrap_or_else(|| panic!("{}", s.name));
            assert_eq!(t["description"], s.summary);
        }
        let render = tools.iter().find(|t| t["name"] == "render").unwrap();
        assert_eq!(render["inputSchema"]["properties"]["inline"]["type"], "boolean");
    }

    #[test]
    fn call_open_render_inline() {
        let r = run(&[
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"open","arguments":{"path":"x.stl"}}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"render","arguments":{"width":8,"height":4}}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"render","arguments":{"width":8,"height":4,"inline":false}}}"#,
        ]);
        assert!(r[0]["result"].get("isError").is_none());
        assert_eq!(r[0]["result"]["structuredContent"]["triangles"], 1);
        let c = r[1]["result"]["content"].as_array().unwrap();
        assert_eq!(c[1]["type"], "image");
        assert_eq!(c[1]["mimeType"], "image/png");
        let png = b64_decode(c[1]["data"].as_str().unwrap());
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(r[2]["result"]["content"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn error_paths() {
        let r = run(&[
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"nope"}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"open","arguments":{"bogus":1}}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"bogus"}"#,
            "{not json",
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{}}"#,
            r#"[{"jsonrpc":"2.0","id":5,"method":"ping"},{"jsonrpc":"2.0","method":"ping"},{"jsonrpc":"2.0","id":6,"method":"stats"}]"#,
            r#"{"jsonrpc":"2.0","id":7,"method":"open","params":{"path":"x.stl"}}"#,
            r#"{"jsonrpc":"2.0","id":8,"method":"open","params":{}}"#,
            "42",
            r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#,
        ]);
        assert_eq!(r[0]["result"]["isError"], true);
        assert_eq!(r[1]["result"]["isError"], true);
        assert!(r[1]["result"]["content"][0]["text"].as_str().unwrap().contains("invalid_params"));
        assert_eq!(r[2]["error"]["code"], -32601);
        assert_eq!(r[3]["error"]["code"], -32700);
        assert_eq!(r[4]["error"]["code"], -32602);
        let b = r[5].as_array().unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(b[0]["id"], 5);
        assert_eq!(r[6]["result"]["triangles"], 1);
        assert_eq!(r[7]["error"]["code"], -32000);
        assert_eq!(r[7]["error"]["data"]["code"], "invalid_params");
        assert_eq!(r[8]["error"]["code"], -32600);
        assert_eq!(r[9]["id"], 9, "server survives bad input");
    }

    #[test]
    fn mutating_tools_include_scene_diff() {
        let r = run(&[
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"open","arguments":{"path":"a.stl"}}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"set_visibility","arguments":{"instances":[0],"visible":false}}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"stats","arguments":{}}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"clear","arguments":{}}}"#,
        ]);
        let d_open = &r[0]["result"]["structuredContent"]["scene_diff"];
        assert_eq!(d_open["instances_delta"], 1);
        assert_eq!(d_open["triangles_delta"], 1);
        assert_eq!(d_open["bounds_changed"], true);
        assert_eq!(d_open["added_instances"].as_array().unwrap().len(), 1);

        let d_vis = &r[1]["result"]["structuredContent"]["scene_diff"];
        assert_eq!(d_vis["instances_delta"], 0);
        assert_eq!(d_vis["visibility_changed"][0]["index"], 0);
        assert_eq!(d_vis["visibility_changed"][0]["visible"], false);

        assert!(r[2]["result"]["structuredContent"].get("scene_diff").is_none(), "read-only command has no diff");

        let d_clear = &r[3]["result"]["structuredContent"]["scene_diff"];
        assert_eq!(d_clear["instances_delta"], -1);
        assert_eq!(d_clear["removed_instances"], 1);
    }
}
