//! C entry points for the Swift view (see `mobile/modules/igv/ios/igv_mobile.h`).
//!
//! Every function takes a viewer from `igvm_create`; `igvm_destroy` ends it, after its last use.

use crate::Viewer;
use std::ffi::{CStr, CString, c_char, c_void};

/// # Safety
/// `s` is null or a NUL-terminated string.
unsafe fn string(s: *const c_char) -> String {
    if s.is_null() { String::new() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() }
}

fn answer(s: String) -> *mut c_char {
    CString::new(s).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Null when the render thread cannot start.
#[unsafe(no_mangle)]
pub extern "C" fn igvm_create() -> *mut Viewer {
    Viewer::new().map_or(std::ptr::null_mut(), |v| Box::into_raw(Box::new(v)))
}

/// # Safety
/// `v` is null or a viewer from `igvm_create` that nothing uses any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igvm_destroy(v: *mut Viewer) {
    if !v.is_null() {
        drop(unsafe { Box::from_raw(v) });
    }
}

/// # Safety
/// `v` is null or a live viewer; `layer` is a `CAMetalLayer` that stays alive until `igvm_detach` returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igvm_attach(v: *const Viewer, layer: *mut c_void, width: u32, height: u32, refresh_hz: f32) {
    let Some(v) = (unsafe { v.as_ref() }) else { return };
    if layer.is_null() {
        return;
    }
    let layer = layer as usize;
    v.attach(
        Box::new(move |instance| {
            let target = wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(layer as *mut c_void);
            // SAFETY: the caller keeps the layer alive until the viewer is detached.
            unsafe { instance.create_surface_unsafe(target) }.map_err(|e| e.to_string())
        }),
        width,
        height,
        refresh_hz,
    );
}

macro_rules! forward {
    ($($(#[$doc:meta])* $name:ident => $method:ident($($arg:ident: $ty:ty),*);)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// `v` is null or a live viewer.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(v: *const Viewer $(, $arg: $ty)*) {
            if let Some(v) = unsafe { v.as_ref() } {
                v.$method($($arg),*);
            }
        }
    )*};
}

forward! {
    /// The view has a new size, in pixels.
    igvm_resize => resize(width: u32, height: u32);
    /// Stops drawing; the layer is free when this returns.
    igvm_detach => detach();
    /// A finger touched the view.
    igvm_touch => touch();
    /// One finger moved, in pixels.
    igvm_drag => drag(dx: f64, dy: f64);
    /// Two fingers moved, in pixels, and spread by `zoom`.
    igvm_pinch => pinch(dx: f64, dy: f64, zoom: f64);
    /// The finger left, in pixels per second.
    igvm_release => release(vx: f64, vy: f64);
}

/// Reads and shows a file. Free the answer with `igvm_string_free`.
///
/// # Safety
/// `v` is null or a live viewer; `path` is a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igvm_open(v: *const Viewer, path: *const c_char) -> *mut c_char {
    let path = unsafe { string(path) };
    unsafe { v.as_ref() }.map_or(std::ptr::null_mut(), |v| answer(v.open(&path)))
}

/// Runs a command. Free the answer with `igvm_string_free`.
///
/// # Safety
/// `v` is null or a live viewer; `request` is a NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igvm_call(v: *const Viewer, request: *const c_char) -> *mut c_char {
    let request = unsafe { string(request) };
    unsafe { v.as_ref() }.map_or(std::ptr::null_mut(), |v| answer(v.call(&request)))
}

/// The viewer's status. Free the answer with `igvm_string_free`.
///
/// # Safety
/// `v` is null or a live viewer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igvm_status(v: *const Viewer) -> *mut c_char {
    unsafe { v.as_ref() }.map_or(std::ptr::null_mut(), |v| answer(v.status()))
}

/// # Safety
/// `s` is null or an answer from this library that was not freed before.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn igvm_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}
