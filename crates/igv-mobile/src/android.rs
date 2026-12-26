//! JNI entry points of `expo.modules.igv.IgvNative`.
//!
//! The Kotlin side holds a `Viewer` as a `long`. It calls `nDestroy` once, after the last use of the handle.

use crate::Viewer;
use jni::JNIEnv;
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jdouble, jfloat, jint, jlong, jstring};
use std::ffi::c_void;
use std::ptr::NonNull;

#[link(name = "android")]
unsafe extern "C" {
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut c_void;
    fn ANativeWindow_release(window: *mut c_void);
}

/// A reference to the native window of a Java `Surface`.
struct Window(NonNull<c_void>);

// SAFETY: `ANativeWindow` is reference counted and may be used from any thread.
unsafe impl Send for Window {}

impl Window {
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: wgpu::rwh::RawDisplayHandle::Android(wgpu::rwh::AndroidDisplayHandle::new()),
            raw_window_handle: wgpu::rwh::RawWindowHandle::AndroidNdk(wgpu::rwh::AndroidNdkWindowHandle::new(self.0)),
        };
        // SAFETY: the window is valid while `self` is, and the viewer drops the surface before its source.
        unsafe { instance.create_surface_unsafe(target) }.map_err(|e| e.to_string())
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: releases the reference that `ANativeWindow_fromSurface` acquired.
        unsafe { ANativeWindow_release(self.0.as_ptr()) }
    }
}

/// # Safety
/// `handle` is 0 or a live handle from `nCreate`.
unsafe fn viewer<'a>(handle: jlong) -> Option<&'a Viewer> {
    unsafe { (handle as *const Viewer).as_ref() }
}

fn string(env: &mut JNIEnv, s: &JString) -> String {
    env.get_string(s).map(Into::into).unwrap_or_default()
}

fn answer(env: &mut JNIEnv, s: &str) -> jstring {
    env.new_string(s).map_or(std::ptr::null_mut(), |s| s.into_raw())
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nCreate(_: JNIEnv, _: JClass) -> jlong {
    android_logger::init_once(android_logger::Config::default().with_tag("igv").with_max_level(log::LevelFilter::Info));
    match Viewer::new() {
        Ok(v) => Box::into_raw(Box::new(v)) as jlong,
        Err(e) => {
            log::error!("cannot start the render thread: {e}");
            0
        }
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nDestroy(_: JNIEnv, _: JClass, handle: jlong) {
    if handle != 0 {
        // SAFETY: made by `nCreate`, and Kotlin gives it up here.
        drop(unsafe { Box::from_raw(handle as *mut Viewer) });
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nAttach(
    env: JNIEnv,
    _: JClass,
    handle: jlong,
    surface: JObject,
    width: jint,
    height: jint,
    refresh_hz: jfloat,
) {
    let Some(v) = (unsafe { viewer(handle) }) else { return };
    // SAFETY: `env` and `surface` are valid for the duration of this call; the result is checked for null.
    let window = unsafe { ANativeWindow_fromSurface(env.get_raw().cast(), surface.as_raw().cast()) };
    let Some(window) = NonNull::new(window).map(Window) else {
        log::error!("the surface has no native window");
        return;
    };
    v.attach(Box::new(move |i| window.surface(i)), width.max(1) as u32, height.max(1) as u32, refresh_hz);
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nResize(_: JNIEnv, _: JClass, handle: jlong, w: jint, h: jint) {
    if let Some(v) = unsafe { viewer(handle) } {
        v.resize(w.max(0) as u32, h.max(0) as u32);
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nDetach(_: JNIEnv, _: JClass, handle: jlong) {
    if let Some(v) = unsafe { viewer(handle) } {
        v.detach();
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nTouch(_: JNIEnv, _: JClass, handle: jlong) {
    if let Some(v) = unsafe { viewer(handle) } {
        v.touch();
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nDrag(
    _: JNIEnv,
    _: JClass,
    handle: jlong,
    dx: jdouble,
    dy: jdouble,
) {
    if let Some(v) = unsafe { viewer(handle) } {
        v.drag(dx, dy);
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nPinch(
    _: JNIEnv,
    _: JClass,
    handle: jlong,
    dx: jdouble,
    dy: jdouble,
    zoom: jdouble,
) {
    if let Some(v) = unsafe { viewer(handle) } {
        v.pinch(dx, dy, zoom);
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nRelease(
    _: JNIEnv,
    _: JClass,
    handle: jlong,
    vx: jdouble,
    vy: jdouble,
) {
    if let Some(v) = unsafe { viewer(handle) } {
        v.release(vx, vy);
    }
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nOpen(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    path: JString,
) -> jstring {
    let path = string(&mut env, &path);
    let out = unsafe { viewer(handle) }.map_or_else(String::new, |v| v.open(&path));
    answer(&mut env, &out)
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nCall(
    mut env: JNIEnv,
    _: JClass,
    handle: jlong,
    request: JString,
) -> jstring {
    let request = string(&mut env, &request);
    let out = unsafe { viewer(handle) }.map_or_else(String::new, |v| v.call(&request));
    answer(&mut env, &out)
}

#[unsafe(no_mangle)]
extern "system" fn Java_expo_modules_igv_IgvNative_nStatus(mut env: JNIEnv, _: JClass, handle: jlong) -> jstring {
    let out = unsafe { viewer(handle) }.map_or_else(String::new, Viewer::status);
    answer(&mut env, &out)
}
