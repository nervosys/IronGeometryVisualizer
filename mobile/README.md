# IronGeometry for Android and iOS

The IronGeometryVisualizer engine in an Expo app: the interface is TypeScript, everything below it is Rust.

| Part | Where |
| --- | --- |
| App (TypeScript, Expo SDK 58) | `App.tsx`, `src/` |
| Native view (Kotlin, Swift) | `modules/igv/` |
| Render thread, touch, frame pacing (Rust) | `../crates/igv-mobile/` |
| Loaders, scene, wgpu renderer (Rust, shared with the desktop) | `../crates/igv-load`, `igv-scene`, `igv-command`, `igv-render-wgpu` |

## How it stays smooth

- One Rust thread owns the scene and draws straight into the view's surface (Vulkan or OpenGL ES on Android, Metal on
  iOS).
- Touches go from the native view to that thread. JavaScript only hears about taps, so a busy interface cannot make
  the model stutter.
- Files are read on another thread, and the old scene stays usable until the new one is ready.
- If the GPU misses frames while the model moves, moving frames are drawn with fewer pixels (down to half the
  resolution each way). The still picture is always sharp.
- Nothing is drawn while nothing changes.

## Build

The app has native code, so Expo Go cannot run it.

```sh
npm install
npm run rust:android     # needs cargo-ndk, the Android NDK, and the Rust targets below
npm run android
```

`rustup target add aarch64-linux-android x86_64-linux-android` once. Gradle needs JDK 17 or 21 in `JAVA_HOME`.

On Windows, keep the checkout in a folder with a short path. The Android SDK's Ninja cannot see files whose path is
longer than 260 characters, and the build then stops with `manifest 'build.ninja' still dirty after 100 tries`.

For iOS, on a Mac with Xcode: `rustup target add aarch64-apple-ios aarch64-apple-ios-sim`, then `npm run rust:ios` and
`npm run ios`.

## Check

```sh
npm test && npm run typecheck
cargo test -p igv-mobile
```

## Gestures

One finger turns the model, two move it and zoom. A tap picks a point while Measure is on.

To open a model with materials, buffers or textures in files of their own, choose them all together in the picker.
