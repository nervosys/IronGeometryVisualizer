//! # igv-ffi
//!
//! Embeddable C ABI for IronGeometryVisualizer, following IronGeometryConverter's `iron-ffi` single-door approach.
//!
//! Every viewer operation (opening files, cameras, options, CFD filters, probes, measurements, rendering) goes through
//! [`igv_call`] using the exact same JSON-RPC / MCP schema as `igv --mcp`, plus [`igv_render_png`] for direct binary
//! PNG readback without base64 overhead.
//!
//! ## Memory
//! - Strings returned by [`igv_call`] and [`igv_describe`] are heap-allocated by Rust and must be freed with
//!   [`igv_string_free`].
//! - Byte buffers returned by [`igv_render_png`] must be freed with [`igv_bytes_free`].
//! - Strings returned by [`igv_version`] and [`igv_last_error`] are borrowed and must never be freed by the caller.
//!
//! ## Panic safety
//! Every `extern "C"` entry point wraps its body in [`std::panic::catch_unwind`]; no Rust panic can unwind across
//! the C ABI.

use igv_command::{Session, encode_png};
use igv_load::ConverterLoader;
use igv_render_wgpu::WgpuRenderer;
use serde_json::{Value as Json, json};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

/// Opaque handle to an embedded IronGeometryVisualizer session.
///
/// Not internally synchronised: keep one session per thread or guard with a host mutex.
pub struct IgvSession {
    inner: Session,
    last_error: CString,
}

impl IgvSession {
    fn set_error(&mut self, msg: &str) {
        self.last_error = sanitize_cstring(msg);
    }

    fn clear_error(&mut self) {
        self.last_error = CString::default();
    }
}

fn new_session() -> Session {
    let mut session = Session::new(Arc::new(ConverterLoader::new()));
    session.add_backend_factory(
        "wgpu",
        Box::new(|| WgpuRenderer::new_headless().map(|r| Box::new(r) as Box<dyn igv_scene::RenderBackend>)),
    );
    #[cfg(feature = "rtx")]
    session.add_backend_factory(
        "rtx",
        Box::new(|| igv_render_rtx::RtxRenderer::new().map(|r| Box::new(r) as Box<dyn igv_scene::RenderBackend>)),
    );
    session
}

/// Static NUL-terminated crate version string. Never freed by the caller.
#[unsafe(no_mangle)]
pub extern "C" fn igv_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Create a new session with the converter loader and lazy GPU backends (`wgpu`, and `rtx` when compiled in).
///
/// GPU initialisation is deferred until the first `render` call. Release with [`igv_session_free`].
#[unsafe(no_mangle)]
pub extern "C" fn igv_session_new() -> *mut IgvSession {
    catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(IgvSession { inner: new_session(), last_error: CString::default() }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Destroy a session created by [`igv_session_new`]. `NULL` is accepted and ignored.
///
/// # Safety
/// `session` must be null or a pointer returned by [`igv_session_new`] that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_session_free(session: *mut IgvSession) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Box::from_raw(session) });
    }));
}

/// Free a NUL-terminated string returned by [`igv_call`] or [`igv_describe`]. `NULL` is accepted and ignored.
///
/// # Safety
/// `text` must be null or a pointer returned by this library that has not already been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_string_free(text: *mut c_char) {
    if text.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { CString::from_raw(text) });
    }));
}

/// Free a byte buffer returned by [`igv_render_png`]. `NULL` is accepted and ignored.
///
/// # Safety
/// `(data, len)` must be the exact pointer and byte length written by [`igv_render_png`], not already freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_bytes_free(data: *mut u8, len: usize) {
    if data.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(unsafe { Vec::from_raw_parts(data, len, len) });
    }));
}

/// Borrow the last error message recorded on `session` (empty string when none). Valid until the next call on `session`.
/// Never freed by the caller.
///
/// # Safety
/// `session` must be null or a valid pointer returned by [`igv_session_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_last_error(session: *const IgvSession) -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| match unsafe { session.as_ref() } {
        Some(s) => s.last_error.as_ptr(),
        None => c"the session pointer is null".as_ptr(),
    }))
    .unwrap_or_else(|_| c"internal panic reading last error".as_ptr())
}

/// Execute one JSON-RPC / MCP request or bare tool call and return the JSON response.
///
/// Accepted request shapes:
/// - Full JSON-RPC 2.0: `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"stats","arguments":{}}}`
/// - Direct command RPC: `{"method":"stats","params":{}}` or `{"method":"tools/list"}`
/// - Short bare tool call: `{"name":"open","arguments":{"path":"model.glb"}}` (or `"params"` instead of `"arguments"`)
///
/// Release the returned string with [`igv_string_free`].
///
/// # Safety
/// `session` must be a valid session pointer and `request` a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_call(session: *mut IgvSession, request: *const c_char) -> *mut c_char {
    let response = catch_unwind(AssertUnwindSafe(|| {
        let Some(session) = (unsafe { session.as_mut() }) else {
            return failure("the session pointer is null");
        };
        session.clear_error();
        let Some(request) = (unsafe { read_str(request) }) else {
            let msg = "the request is null or not valid UTF-8";
            session.set_error(msg);
            return failure(msg);
        };
        let mut parsed: Json = match serde_json::from_str(&request) {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("malformed JSON request: {e}");
                session.set_error(&msg);
                return failure(&msg);
            }
        };
        let envelope = if let Some(obj) = parsed.as_object_mut() {
            if obj.contains_key("method") {
                // Ensure an `id` is present so `handle_message` never treats a host call as a silent notification.
                obj.entry("id").or_insert(Json::Null);
                parsed
            } else if let Some(name) = obj.get("name").cloned() {
                let args = obj.get("arguments").or_else(|| obj.get("params")).cloned().unwrap_or_else(|| json!({}));
                json!({
                    "jsonrpc": "2.0",
                    "id": Json::Null,
                    "method": "tools/call",
                    "params": { "name": name, "arguments": args }
                })
            } else {
                let msg =
                    "the request needs either a `method`, or a `name` and `arguments` to be treated as a tool call";
                session.set_error(msg);
                return failure(msg);
            }
        } else {
            let msg = "the request must be a JSON object";
            session.set_error(msg);
            return failure(msg);
        };

        match igv_agent::handle_message(&mut session.inner, envelope) {
            Some(reply) => reply.to_string(),
            None => json!({"jsonrpc": "2.0", "id": Json::Null, "result": {}}).to_string(),
        }
    }))
    .unwrap_or_else(|_| failure("the engine panicked; this is a bug in IronGeometryVisualizer"));

    into_c_string(response)
}

/// Return the discovery document (`describe`: version, supported formats, backends, and all command schemas) as JSON.
///
/// Release the returned string with [`igv_string_free`].
///
/// # Safety
/// `session` must be a valid pointer returned by [`igv_session_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_describe(session: *mut IgvSession) -> *mut c_char {
    let response = catch_unwind(AssertUnwindSafe(|| {
        let Some(session) = (unsafe { session.as_mut() }) else {
            return failure("the session pointer is null");
        };
        session.clear_error();
        match session.inner.execute("describe", json!({})) {
            Ok(doc) => doc.to_string(),
            Err(e) => {
                session.set_error(&e.message);
                failure(&e.message)
            }
        }
    }))
    .unwrap_or_else(|_| failure("the engine panicked while describing itself"));

    into_c_string(response)
}

/// Render the current scene and return raw PNG bytes directly (no base64 overhead).
///
/// `options_json` may be `NULL` or empty for default render parameters, or a JSON object matching the `render`
/// command parameters (e.g. `{"width": 800, "height": 600, "backend": "wgpu"}`). On success, `*out_len` receives
/// the byte count and a non-null buffer is returned (free with [`igv_bytes_free`]). On failure, returns `NULL`,
/// writes `0` to `*out_len`, and stores the error in [`igv_last_error`].
///
/// # Safety
/// `session` must be a valid session pointer, `out_len` a valid writable pointer, and `options_json` null or a
/// NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igv_render_png(
    session: *mut IgvSession,
    options_json: *const c_char,
    out_len: *mut usize,
) -> *mut u8 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if let Some(len_slot) = unsafe { out_len.as_mut() } {
            *len_slot = 0;
        }
        let Some(session) = (unsafe { session.as_mut() }) else {
            return std::ptr::null_mut();
        };
        session.clear_error();
        let Some(len_slot) = (unsafe { out_len.as_mut() }) else {
            session.set_error("out_len pointer is null");
            return std::ptr::null_mut();
        };
        let params: Json = if options_json.is_null() {
            json!({})
        } else {
            let Some(text) = (unsafe { read_str(options_json) }) else {
                session.set_error("options_json is not valid UTF-8");
                return std::ptr::null_mut();
            };
            if text.trim().is_empty() {
                json!({})
            } else {
                match serde_json::from_str::<Json>(&text) {
                    Ok(v @ Json::Object(_)) => v,
                    Ok(_) => {
                        session.set_error("options_json must be a JSON object");
                        return std::ptr::null_mut();
                    }
                    Err(e) => {
                        session.set_error(&format!("malformed options_json: {e}"));
                        return std::ptr::null_mut();
                    }
                }
            }
        };
        if let Err(e) = session.inner.execute("render", params) {
            session.set_error(&e.message);
            return std::ptr::null_mut();
        }
        let Some(frame) = session.inner.last_frame.as_ref() else {
            session.set_error("render succeeded but produced no frame");
            return std::ptr::null_mut();
        };
        let png = match encode_png(&frame.image) {
            Ok(b) => b,
            Err(e) => {
                session.set_error(&e.message);
                return std::ptr::null_mut();
            }
        };
        let boxed = png.into_boxed_slice();
        *len_slot = boxed.len();
        Box::into_raw(boxed) as *mut u8
    }));
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            if let Some(len_slot) = unsafe { out_len.as_mut() } {
                *len_slot = 0;
            }
            if let Some(s) = unsafe { session.as_mut() } {
                s.set_error("the engine panicked during igv_render_png");
            }
            std::ptr::null_mut()
        }
    }
}

fn failure(message: &str) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": Json::Null,
        "error": { "code": -32603, "message": message },
    })
    .to_string()
}

unsafe fn read_str(text: *const c_char) -> Option<String> {
    if text.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(text) }.to_str().ok().map(str::to_string)
}

fn sanitize_cstring(text: &str) -> CString {
    if text.contains('\0') {
        CString::new(text.replace('\0', "\u{FFFD}")).unwrap_or_default()
    } else {
        CString::new(text).unwrap_or_default()
    }
}

fn into_c_string(text: String) -> *mut c_char {
    sanitize_cstring(&text).into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;
    use igv_scene::MeshData;

    fn call(session: *mut IgvSession, request: &str) -> Json {
        let c_req = CString::new(request).unwrap();
        let raw = unsafe { igv_call(session, c_req.as_ptr()) };
        assert!(!raw.is_null());
        let text = unsafe { CStr::from_ptr(raw) }.to_str().unwrap().to_string();
        unsafe { igv_string_free(raw) };
        serde_json::from_str(&text).unwrap()
    }

    fn unit_tri_stl() -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("igv-ffi-test-{}.stl", std::process::id()));
        let stl = "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n";
        std::fs::write(&path, stl).unwrap();
        path
    }

    #[test]
    fn version_is_readable_and_static() {
        let v = unsafe { CStr::from_ptr(igv_version()) }.to_str().unwrap();
        assert_eq!(v, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn null_pointers_and_freeing_null_never_crash() {
        unsafe {
            igv_session_free(std::ptr::null_mut());
            igv_string_free(std::ptr::null_mut());
            igv_bytes_free(std::ptr::null_mut(), 0);
        }
        let req = CString::new(r#"{"method":"ping"}"#).unwrap();
        let raw = unsafe { igv_call(std::ptr::null_mut(), req.as_ptr()) };
        let text = unsafe { CStr::from_ptr(raw) }.to_str().unwrap().to_string();
        unsafe { igv_string_free(raw) };
        assert!(text.contains("null"), "{text}");

        let err = unsafe { CStr::from_ptr(igv_last_error(std::ptr::null())) }.to_str().unwrap();
        assert!(err.contains("null"), "{err}");

        let s = igv_session_new();
        assert!(!s.is_null());
        let raw2 = unsafe { igv_call(s, std::ptr::null()) };
        let text2 = unsafe { CStr::from_ptr(raw2) }.to_str().unwrap().to_string();
        unsafe { igv_string_free(raw2) };
        assert!(text2.contains("null"), "{text2}");

        let mut len = 42usize;
        let ptr = unsafe { igv_render_png(std::ptr::null_mut(), std::ptr::null(), &mut len) };
        assert!(ptr.is_null() && len == 0);
        let ptr2 = unsafe { igv_render_png(s, std::ptr::null(), std::ptr::null_mut()) };
        assert!(ptr2.is_null());
        let err2 = unsafe { CStr::from_ptr(igv_last_error(s)) }.to_str().unwrap();
        assert!(err2.contains("out_len"), "{err2}");
        unsafe { igv_session_free(s) };
    }

    #[test]
    fn malformed_and_incomplete_json_return_structured_errors() {
        let s = igv_session_new();
        let bad = call(s, "{not json");
        assert_eq!(bad["error"]["code"], -32603);
        assert!(bad["error"]["message"].as_str().unwrap().contains("malformed"));

        let missing = call(s, r#"{"arguments":{}}"#);
        let msg = missing["error"]["message"].as_str().unwrap();
        assert!(msg.contains("method") && msg.contains("name"), "{msg}");
        unsafe { igv_session_free(s) };
    }

    #[test]
    fn describe_and_bare_or_rpc_calls_work() {
        let s = igv_session_new();
        let raw = unsafe { igv_describe(s) };
        let desc: Json = serde_json::from_str(unsafe { CStr::from_ptr(raw) }.to_str().unwrap()).unwrap();
        unsafe { igv_string_free(raw) };
        assert!(desc["commands"].as_array().unwrap().len() > 20);
        assert!(desc["formats"].as_array().unwrap().len() > 20);

        // Bare tool call form.
        let r = call(s, r#"{"name":"stats","arguments":{}}"#);
        assert_eq!(r["result"]["structuredContent"]["meshes"], 0, "{r}");

        // Direct JSON-RPC command form without `id`.
        let r2 = call(s, r#"{"method":"tools/list"}"#);
        assert!(r2["result"]["tools"].as_array().unwrap().len() > 20, "{r2}");
        unsafe { igv_session_free(s) };
    }

    #[test]
    fn open_and_render_png_through_c_abi() {
        let stl = unit_tri_stl();
        let s = igv_session_new();
        let req = json!({"name": "open", "arguments": {"path": stl.to_string_lossy()}}).to_string();
        let r = call(s, &req);
        assert_eq!(r["result"]["structuredContent"]["triangles"], 1, "{r}");

        let opts = CString::new(r#"{"width": 64, "height": 64, "backend": "wgpu"}"#).unwrap();
        let mut len = 0usize;
        let ptr = unsafe { igv_render_png(s, opts.as_ptr(), &mut len) };
        if ptr.is_null() {
            // Software/headless CI without GPU may report Unavailable; must still set a clean error string.
            let msg = unsafe { CStr::from_ptr(igv_last_error(s)) }.to_str().unwrap();
            assert!(!msg.is_empty(), "expected non-empty error when render fails");
        } else {
            assert!(len > 64);
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "output must be a valid PNG");
            unsafe { igv_bytes_free(ptr, len) };
        }
        unsafe { igv_session_free(s) };
        let _ = std::fs::remove_file(&stl);
    }

    #[test]
    fn two_sessions_are_independent() {
        let a = igv_session_new();
        let b = igv_session_new();
        unsafe {
            (*a).inner.scene.add_mesh(
                MeshData {
                    name: "tri".into(),
                    positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    indices: vec![0, 1, 2],
                    ..Default::default()
                },
                None,
            );
        }
        let sa = call(a, r#"{"name":"stats","arguments":{}}"#);
        let sb = call(b, r#"{"name":"stats","arguments":{}}"#);
        assert_eq!(sa["result"]["structuredContent"]["meshes"], 1);
        assert_eq!(sb["result"]["structuredContent"]["meshes"], 0);
        unsafe {
            igv_session_free(a);
            igv_session_free(b);
        }
    }
}
