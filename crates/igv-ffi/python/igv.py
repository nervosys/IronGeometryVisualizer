"""Zero-dependency Python ctypes bindings for IronGeometryVisualizer (`igv-ffi`).

Example:
    import igv

    with igv.Session() as s:
        s.open("model.glb")
        png = s.render_png(width=1280, height=720, grid=True, axes=True)
        with open("out.png", "wb") as f:
            f.write(png)
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional


class IgvError(RuntimeError):
    """Structured error raised when an IGV command or C ABI call fails."""

    def __init__(self, message: str, code: Optional[Any] = None) -> None:
        super().__init__(message)
        self.code = code


def _lib_filename() -> str:
    if sys.platform == "win32":
        return "igv_ffi.dll"
    if sys.platform == "darwin":
        return "libigv_ffi.dylib"
    return "libigv_ffi.so"


def _find_library(lib_path: Optional[str | os.PathLike[str]] = None) -> str:
    if lib_path is not None:
        return str(lib_path)
    env = os.environ.get("IGV_LIB_PATH")
    if env:
        return env
    name = _lib_filename()
    here = Path(__file__).resolve()
    repo_root = here.parents[3] if len(here.parents) > 3 else here.parent
    candidates = [
        Path("C:/cargo-target-igv/release") / name,
        Path("C:/cargo-target-igv/debug") / name,
        repo_root / "target" / "release" / name,
        repo_root / "target" / "debug" / name,
        here.parent / name,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return name


def _load_cdll(lib_path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
    path = _find_library(lib_path)
    lib = ctypes.CDLL(path)
    lib.igv_version.argtypes = []
    lib.igv_version.restype = ctypes.c_char_p
    lib.igv_session_new.argtypes = []
    lib.igv_session_new.restype = ctypes.c_void_p
    lib.igv_session_free.argtypes = [ctypes.c_void_p]
    lib.igv_session_free.restype = None
    lib.igv_string_free.argtypes = [ctypes.c_void_p]
    lib.igv_string_free.restype = None
    lib.igv_bytes_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.igv_bytes_free.restype = None
    lib.igv_last_error.argtypes = [ctypes.c_void_p]
    lib.igv_last_error.restype = ctypes.c_char_p
    lib.igv_call.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.igv_call.restype = ctypes.c_void_p
    lib.igv_describe.argtypes = [ctypes.c_void_p]
    lib.igv_describe.restype = ctypes.c_void_p
    lib.igv_render_png.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.igv_render_png.restype = ctypes.c_void_p
    return lib


class Session:
    """Managed IronGeometryVisualizer session backed by `igv_ffi`."""

    def __init__(self, lib_path: Optional[str | os.PathLike[str]] = None) -> None:
        self._lib = _load_cdll(lib_path)
        handle = self._lib.igv_session_new()
        if not handle:
            raise IgvError("igv_session_new returned NULL")
        self._handle: Optional[int] = handle

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.igv_session_free(self._handle)
            self._handle = None

    def _require_handle(self) -> int:
        if not self._handle:
            raise IgvError("session is closed")
        return self._handle

    def _take_json_string(self, ptr: Optional[int]) -> Any:
        if not ptr:
            raise IgvError("igv_ffi returned NULL string")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            if raw is None:
                raise IgvError("igv_ffi returned empty C string")
            return json.loads(raw.decode("utf-8"))
        finally:
            self._lib.igv_string_free(ptr)

    def version(self) -> str:
        raw = self._lib.igv_version()
        return raw.decode("utf-8") if raw else ""

    def describe(self) -> dict[str, Any]:
        h = self._require_handle()
        data = self._take_json_string(self._lib.igv_describe(h))
        if isinstance(data, dict) and "error" in data:
            err = data["error"]
            raise IgvError(err.get("message", str(err)), err.get("code"))
        return data

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        h = self._require_handle()
        encoded = json.dumps(payload).encode("utf-8")
        return self._take_json_string(self._lib.igv_call(h, encoded))

    def call(self, name: str, **arguments: Any) -> Any:
        reply = self.request({"name": name, "arguments": arguments})
        if "error" in reply:
            err = reply["error"]
            raise IgvError(err.get("message", str(err)), err.get("code"))
        result = reply.get("result", {})
        if result.get("isError"):
            content = result.get("content", [])
            text = content[0].get("text", "command failed") if content else "command failed"
            try:
                parsed = json.loads(text)
                raise IgvError(parsed.get("message", text), parsed.get("code"))
            except json.JSONDecodeError:
                raise IgvError(text)
        return result.get("structuredContent", result)

    def open(self, path: str | os.PathLike[str], **kwargs: Any) -> Any:
        return self.call("open", path=str(path), **kwargs)

    def stats(self) -> Any:
        return self.call("stats")

    def set_options(self, **options: Any) -> Any:
        return self.call("set_options", options=options)

    def render_png(self, **options: Any) -> bytes:
        h = self._require_handle()
        opts_bytes = json.dumps(options).encode("utf-8") if options else None
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.igv_render_png(h, opts_bytes, ctypes.byref(out_len))
        if not ptr:
            err = self._lib.igv_last_error(h)
            msg = err.decode("utf-8") if err else "igv_render_png failed"
            raise IgvError(msg)
        try:
            return ctypes.string_at(ptr, out_len.value)
        finally:
            self._lib.igv_bytes_free(ptr, out_len.value)
