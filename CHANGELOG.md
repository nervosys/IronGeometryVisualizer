# Changelog

All notable changes to igv are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Start-up

- On Windows, `igv` starts sooner: libraries that only some features need are loaded when first used, so commands that
  draw nothing (`--version`, errors) take about 15 ms instead of 70 ms.
- A PC with an NVIDIA card and a second GPU no longer starts the second one's Vulkan driver to write a picture. Set
  `VK_LOADER_DRIVERS_SELECT` to choose the drivers yourself.
- After `--output` or `--reference` the process ends at once instead of unloading the graphics driver.

### Sequences

- Playing or exporting a file sequence reads the next four files in the background and keeps those it has read, up to
  2 GB, so a loop that fits reads each file once.
- Gaussian splat sequences: frames stay on the GPU, up to 2 GB, and are not uploaded again when they come round.

### Radiance fields

- `.ingp` snapshots of instant-ngp (NeRF) load and render on any GPU wgpu runs on; no CUDA is needed. They open at the
  view they were saved with, and every training image is a camera (`--camera-index`). Meshes and fields cover each
  other. In the window the field is drawn coarsely while the view changes and sharpens when it rests.

### Gaussian splats

- `--output=scene/lod-meta.json` writes a splat scene as chunked SOG: files by place and by level of detail, for web
  viewers that stream large scenes. The levels are made on the way, by merging neighbouring splats.
- `.ply` files with `opacity_linear` (splat-transform writes them after `--decimate`) load as splats; they came up as
  points. Opacities above 1, also in SOG version 3, are no longer cut off: the splat is enlarged to cover the same.

### Mobile app

- `mobile/` is an Expo app for Android and iOS on the same Rust engine: `crates/igv-mobile` draws into the native view
  on a thread of its own, and TypeScript only draws the interface. A model and its material, buffer and texture files
  are opened by choosing them together.

### Drawing

- Point clouds drawn as plain discs go to the graphics card as one list of triangles instead of an instance per point:
  5 million points take 2.8 ms instead of 4.0 ms at 5 px, and 1.8 ms instead of 4.0 ms at 2 px (RTX 3090 Ti,
  1600x1000). At 10 px, where filling the discs dominates, nothing changes.
- From 8 px, big point clouds draw the depth of every eighth point first, so the graphics card skips discs hidden behind
  others: 5 million points take about 20% less time at 10 px and 30-45% less at 20 px, with the same picture.

### Camera walks

- `--camera-walk=walk.json` (command `camera_walk`) moves the camera along waypoints, turning to look at things on the
  way, with optional steps. It plays on the timeline and exports with `{frame}`.
- `--shutter`, `--rolling-shutter` and `--shutter-samples` expose exported frames as a camera would, averaging real
  renders in linear light.
- `--phone-camera` films a walk as a phone does, live in the window and in exports: motion blur, rolling shutter and
  `--lens` (distortion, colour fringes, glow, darker corners, grain). `--shutter` and `--rolling-shutter` now work in
  the window too.
- Click the picture during a walk (or with `--burn-on-click`) and the splats burn down from there: outlines, then
  embers, and after five seconds they come back. The walk goes on meanwhile. Command `burn`; Home restarts the walk.
- The window plays camera walks and other animations at the display's rate instead of 30 frames a second, unless
  `--frame-rate` says otherwise.
- Animations that move only the camera no longer re-hash the scene or upload it again for each frame.

### Formats

- Binary `.ply` meshes of triangles and point clouds are read in parallel straight from the file, with the result the
  converter gives. Other PLY files go through the converter as before.
- Draco (`.drc`) meshes and point clouds are read with the pure-Rust `draco-core` decoder, behind igv-load's
  `draco` feature (on in every igv build). Authored normals are also a `Normals` point array, as in F3D. Formats parity
  is now 53 of 53.
- Draco-compressed glTF and GLB (`KHR_draco_mesh_compression`) load: igv decodes the primitives into a plain GLB in
  memory (no base64 round trip) and hands that to the converter's glTF reader.
- `.laz` (LASzip-compressed LAS, and COPC, which is LAZ) is read natively with the pure-Rust `laz` crate, decompressing
  chunks in parallel.
- LAS and LAZ GPS time is a `GpsTime` scalar for colouring, in seconds since the first return.
- `--point-history=SECONDS` also plays clouds with a time per point (LAS, LAZ, SBET), in the order they were measured.
- E57 laser scans (`.e57`) load, each scan as its own cloud in its registered place, with colour and intensity.
- ROS recordings load: MCAP (`.mcap`), ROS 2 SQLite files (`.db3`) and ROS 1 bags (`.bag`), with lz4, zstd or bz2 chunks. Poses and odometry become
  trajectories on the timeline; point clouds and laser scans are placed by the recorded TF tree into one map, or play
  sweep by sweep with `--point-history=SECONDS` (0 = only the newest sweep).
- ROS recordings show their robot, moving as it did: from a `robot_description` topic, or from `<recording>.urdf` or
  `robot.urdf` beside the file. TF places it; joint states, or else TF, move its joints.
- Playing an animation that only moves things no longer uploads the scene to the GPU again for every frame.
- SLAM and VIO trajectories (TUM, KITTI, EuRoC), g2o pose graphs, COLMAP sparse models and NeRF `transforms.json`
  camera rigs load as geometry, with poses on the timeline; so do KITTI and nuScenes Velodyne sweeps (`.bin`).
- URDF robots load with their meshes and joints. A joint log beside the file (`<robot>.csv`) drives the robot;
  without one a "joint sweep" clip moves each joint through its limits.
- More Gaussian splats: `.ksplat`, PlayCanvas compressed `.ply`, SOG and chunked SOG scenes (`lod-meta.json`), and glTF `KHR_gaussian_splatting`.
- STEP, IGES, BREP and XBF parts carry F3D's per-cell `Colors` array (the face's colour, white when unset), so F3D's
  XCAF colour views (`-csy`) work. `xcaf-colors.xbf` now matches F3D face for face.

- STEP edges take the colour the file gives them (`xcaf-colors.stp` matches its `.xbf` twin), and STEP products keep
  their own named nodes.

### Rendering

- Large splat scenes draw 9% faster at 1080p and 4% at 2160p: near splats go first, and what they cover is skipped.
  Only splats in view are sorted, which halves the sort when much of a scene is out of view.
- Gaussian splats blend in sRGB values, as they do in training, instead of linear light. Scans were too light and hazy.
- `--output=scene.sog` writes Gaussian splats as PlayCanvas SOG, from any splat format igv reads. No GPU needed: 5 million
  splats take about 15 s, where `splat-transform` takes 77 s with one, for a file of nearly the same size (+1.4%) and accuracy.
- Splat `.ply` files load about 30 times faster (5 million splats: 0.7 s instead of 22 s).
- Splat scenes upload faster and need less memory: a degree 3 splat takes 160 bytes on the GPU instead of 256.
- The default look matches F3D 4.0.1: its studio environment (stored as a 137 KB image instead of F3D's 2.5 MB HDR),
  VTK's own light-kit strengths, and linear grey 0.65 for surfaces without a material. glTF surfaces without a
  material stay white, as the format requires, and so do uncoloured CAD faces.

### Platforms

- Linux: the window runs (checked under WSLg), and `scripts/package.ps1` packages a `.tar.gz` there.

### Building

- IronGeometryConverter (`igc-*` 0.2.0) now comes from crates.io instead of a pinned GitHub commit. To build against
  a local checkout, use the `[patch.crates-io]` note in `Cargo.toml`.
- `.cargo/config.toml` no longer sets a machine-specific target directory, which broke `cargo test` on Linux; builds
  go to `./target` unless `CARGO_TARGET_DIR` is set.
- CI passes on Linux: clippy fixes for the Rust 1.88 lints, and igv-load's features are listed explicitly.

## [0.1.0] - 2026-12-14

First public release: a fast, agent-first 3D file viewer that reimplements F3D's viewer behaviour in Rust.
Parity with F3D, from [docs/F3D_PARITY.md](docs/F3D_PARITY.md): options 96%, interactions 100%, commands 100%,
formats 98% (52 of 53).

### Viewer

- Interactive window (winit + egui) with F3D's key and mouse bindings, overlays, console, drag and drop, watch
  mode, native file dialog and interaction recording and playback.
- Headless rendering to PNG with F3D's option names (`--output`, `--resolution`, `--up`, `--edges`, `--grid`,
  `--hdri-file`, `--coloring-array`, ...), config files and F3D command scripts.
- Agent interface: MCP and JSON-RPC server on stdio (`--mcp`), typed commands with JSON schemas, scene diffs in
  tool results, and `--describe` for capabilities.
- Embedding: C ABI (`igv-ffi`, `include/igv.h`) and zero-dependency Python `ctypes` bindings.

### Rendering

- Physically based raster renderer on wgpu: image-based lighting, shadows, SSAO, FXAA, SSAA and TAA, order-independent
  translucency and stochastic blending, edges, grid and axes grid with labels, point sprites, Gaussian splats (GPU
  radix sort), scalar colouring with colour maps, depth display, background blur, final shaders and per-instance
  frustum culling.
- NVIDIA RTX path tracer (Vulkan ray tracing): hardware BVH, next-event estimation with MIS, HDRI importance
  sampling, rough transmission and volume absorption, ray-traced Gaussian splats and an à-trous denoiser. Falls back
  cleanly without ray-tracing hardware.
- Animation: glTF skinning, morph targets and animations, cameras, F3D animation support levels, playback, and
  `{frame}` multi-frame export; armature overlay.

### Scientific visualisation and CFD

- Unstructured VTK volumes, slices, clips, iso-surfaces and contours, probes, line and boundary plots, surface
  reports and a field calculator with vector calculus (`grad`, `div`, `curl`, `Q`, `lambda2`, helicity).
- Streamlines, field lines, pathlines, streaklines and timelines; glyphs, animated flow and line integral
  convolution.
- Time series (`.series` manifests and file groups) with a filter pipeline that follows each snapshot, solver-time
  playback and a colour range shared across time.
- Direct volume rendering of unstructured and image volumes.

### Formats

- Through IronGeometryConverter: glTF/GLB, OBJ, STL, PLY, PCD, 3MF, FBX, COLLADA, 3DS, USD/USDZ, STEP, IGES, BREP,
  ACIS, FreeCAD, Rhino, Creo View and the native CAD formats (`native-cad` build).
- Native in igv: all six VTK XML formats and legacy VTK, VTKHDF, NetCDF-3, EXODUS II, OpenVDB, DICOM, NRRD, MetaImage,
  IFC, OpenCASCADE XBF, Alembic (Ogawa), VRML 2.0, DirectX `.x`, QuakeMDL, CityGML, the PDAL point-cloud formats and
  Esri SLPK, eight 2D image formats, `.splat` and `.spz` Gaussian splats.
- F3D's per-reader OCCT option names (`-D STEP.linear_deflection=...`, `XBF.*`, `IGES.*`, `BREP.*`) now apply, as
  aliases of `OCCT.*`.

### Building

- Rust 1.88 or later. A plain clone builds: IronGeometryConverter is a pinned git dependency, and
  `igv-physicality` (which needs the private Physicality suite) is a separate workspace.

### Known gaps

See the README's "Known gaps" section.
