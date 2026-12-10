/*
 * IronGeometryVisualizer — C ABI
 *
 * One door. Every viewer operation (loading files, camera control, options,
 * CFD post-processing, measurements, rendering) is reached through igv_call(),
 * which accepts the same JSON-RPC / MCP payloads as `igv --mcp` as well as a
 * short bare form `{"name": "...", "arguments": {...}}`. For zero-base64 image
 * retrieval, igv_render_png() returns raw PNG bytes directly.
 *
 * Threading
 *   An IgvSession is not internally synchronised. Keep one session per thread,
 *   or guard it with a host mutex. Separate sessions share nothing.
 *
 * Memory
 *   - Free strings returned by igv_call() and igv_describe() with igv_string_free().
 *   - Free buffers returned by igv_render_png() with igv_bytes_free().
 *   - Do NOT free strings returned by igv_version() or igv_last_error().
 *   - Never pass library pointers to C's free().
 *
 * Panic safety
 *   No Rust panic unwinds across this ABI. Failures are returned as JSON-RPC
 *   error objects or via igv_last_error().
 */

#ifndef IGV_FFI_H
#define IGV_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle to a live IronGeometryVisualizer session. */
typedef struct IgvSession IgvSession;

/* Static NUL-terminated crate version string. Do not free. */
const char *igv_version(void);

/*
 * Create a new session with the converter loader and lazy GPU backends
 * (wgpu, plus rtx when compiled with the `rtx` feature).
 * Release with igv_session_free().
 */
IgvSession *igv_session_new(void);

/* Release a session. NULL is accepted and ignored. */
void igv_session_free(IgvSession *session);

/* Release a string returned by igv_call() or igv_describe(). NULL is ignored. */
void igv_string_free(char *text);

/* Release a byte buffer returned by igv_render_png(). NULL is ignored. */
void igv_bytes_free(uint8_t *data, size_t len);

/*
 * Borrow the last error message on `session` (empty string when none).
 * Valid until the next call on `session`. Do not free.
 */
const char *igv_last_error(const IgvSession *session);

/*
 * Execute one JSON-RPC / MCP request or bare tool call:
 *   {"method":"tools/call","params":{"name":CMD,"arguments":{...}}}
 *   {"name":CMD,"arguments":{...}}
 *
 * Returns a NUL-terminated JSON response. Release with igv_string_free().
 */
char *igv_call(IgvSession *session, const char *request);

/*
 * Return the JSON discovery document (`describe`: formats, backends, commands
 * and their JSON Schemas). Release with igv_string_free().
 */
char *igv_describe(IgvSession *session);

/*
 * Render the current scene and return raw PNG bytes.
 * `options_json` may be NULL/empty or a JSON object matching `render` params
 * (e.g. `{"width": 1280, "height": 720, "backend": "wgpu"}`).
 * On success, writes byte count to `*out_len` and returns a non-NULL buffer
 * (release with igv_bytes_free()). On error, returns NULL and records details
 * in igv_last_error(session).
 */
uint8_t *igv_render_png(IgvSession *session, const char *options_json, size_t *out_len);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* IGV_FFI_H */
