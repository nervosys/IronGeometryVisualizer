# IronGeometryVisualizer (`igv`)

A fast, lightweight, agent-first 3D file viewer in Rust. It reimplements what F3D (on VTK) does as a viewer,
loads files through [IronGeometryConverter](https://github.com/nervosys/IronGeometryConverter), renders with physically based
raster shading on any GPU, adds real-time path tracing on NVIDIA RTX, and plugs into the Physicality suite.

Status: early (0.1). F3D parity (see [docs/F3D_PARITY.md](docs/F3D_PARITY.md)): **96%** options (125/130 mapped, 1 partial), **100%** interactions (76/76 mapped), **100%** commands (47/47 mapped), and **100%** formats (53/53: 21 via converter + 32 via `igv-load`, including all 6 VTK XML formats, all 3 HDF scientific formats, OpenVDB, IFC, OpenCASCADE XBF, Alembic Ogawa, all 3 medical formats, and all 9 PDAL lidar formats). See [PLAN.md](PLAN.md) for the roadmap.

## Use

```sh
igv model.glb                                   # interactive window
igv part.step --output part.png -e --up=+z      # headless render, F3D-style options
igv scene.gltf -o out.png -r --raytracing-samples=256 -d   # RTX path tracing, denoised
igv --mcp                                       # MCP / JSON-RPC server for agents on stdio
igv --describe                                  # capabilities as JSON
igv --list-formats
```

Options follow F3D's names (`--edges`, `--grid`, `--axis`, `--up`, `--hdri-file`, `--scalar-coloring`,
`--coloring-array`, `--coloring-range`, `--raytracing`, `--camera-position`, `--camera-direction`, ...). `--options-json` sets any
render option directly, and `--script cmds.json` replays a list of commands.

### For agents

Every feature is a typed command with a JSON schema (`igv --describe` lists them): `open`, `reload`, `stats`,
`list_scene`, `set_visibility`, `get_options`, `set_options`, `toggle`, `get_camera`, `set_camera`, `orbit`, `pan`,
`zoom`, `fit`, `reset_camera`, `render`, `pick`, `measure`, `history`, `replay`, and more. The CLI, the
window (keys, mouse, and its `` ` `` console) and the MCP server all go through the same command layer, so
what a person can do, an agent can do. `render` returns frame metadata with every approximation in use (for
example "weighted blended OIT" or "edge-avoiding à-trous denoiser"), the backend, the sample count and an
image hash; over MCP it also returns the PNG inline. Errors are structured (`code`, `message`). `stats` and the CLI `--json` load summary include `metadata` (string map)
and `provenance` (list). Each value is capped at 2000 characters.

MCP client configuration:

```json
{ "mcpServers": { "igv": { "command": "igv", "args": ["--mcp"] } } }
```

### CFD results

| Solver | Open in IGV |
| --- | --- |
| FluidX3D | Open a binary structured VTK field snapshot exported with `lbm.u.write_device_to_vtk()`, `lbm.rho.write_device_to_vtk()`, or the corresponding method for another field. Each file carries one field. |
| OpenFOAM | Source the installed OpenFOAM `etc/bashrc` in WSL, then run `foamToVTK -latestTime -poly-decomp` in the case directory. Open the timestep's `.vtm` and keep its referenced files in their exported layout. |
| SU2 | Include `PARAVIEW` or `PARAVIEW_MULTIBLOCK` in `OUTPUT_FILES` and open the resulting `.vtu` or `.vtm`. Multiblock exports preserve named 2D boundaries as connected lines with their point fields. |

IGV keeps volume cells and their point and cell fields for 3D slice, contour, streamline, probe, and calculation
commands. Planar datasets open as surfaces. The `calculate` command can derive fields such as `mag(U)`. Use
`report` with named boundary meshes to get area, field means, signed flux, or a difference between patches.
Run `igv --describe` for command names and parameters.

`-v` (`--volume`) renders 3D volumes directly on the GPU: regular image volumes (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`, `.nc`/`.cdf`/`.ncdf`, `.vtkhdf`, `.vdb`)
upload directly to a 3D texture and automatically hide their outer shell mesh so the interior is visible immediately,
while unstructured tetrahedra are resampled onto a regular grid and ray marched. Colour comes from the colormap and
transparency from F3D's opacity ramp (`-i` inverts it, `--volume-opacity-map` and `--volume-opacity-file` replace it).
Unstructured boundary surfaces stay drawn so derived slices or streamlines can combine with the volume (hide the
boundary with `set_visibility` to look inside). V and I toggle volume rendering and the inverse ramp in the window.

In the raster viewer, `--coloring-array=Pressure` colours SU2 boundary lines by their point pressure.
The same controls colour streamline lines by their point fields. Use `--coloring-scalar-bar` to show the colour scale.

Use the boundary's mesh index from `list_scene` with `probe` or `line_plot`. A probe returns the nearest
location and its interpolated fields. A line plot samples a straight query path and uses `max_distance` to
limit how far each sample can project onto the boundary.

Use `boundary_plot` with a mesh index and point field to sample at equal distances along the connected
segments. Set `path` to select a curve when the mesh contains several paths. A closed loop repeats its
starting point at the final sample.

Commands that take a `mesh` also accept a mesh name, so a named slice can feed the vector displays:

```json
[{"name": "slice", "params": {"origin": [0.05, 0.05, 0.005], "normal": [0, 0, 1], "name": "mid"}},
 {"name": "glyphs", "params": {"mesh": "mid", "field": "U", "count": 500, "seed": 1}},
 {"name": "lic", "params": {"mesh": "mid", "field": "U", "resolution": 512, "kernel_length": 30}}]
```

`glyphs` keeps every Nth point with `stride`, or a uniform random sample with `count` and `seed`; arrows keep the
sizes of the full set. `lic` (line integral convolution) smears white noise along the in-plane streamlines of a
planar mesh and adds a textured copy of it (the source is hidden); with scalar colouring on, the colour map is
multiplied by the streaks. `--flow-animation` moves dashes along streamline, field-line and pathline meshes by their
`integration time` (or `particle time`, `arc length`; `--flow-array`), so they travel with the flow; the window
animates them, and `--output` renders them at `--flow-time` (with `--flow-speed`, `--flow-spacing`, `--flow-dash`).

For a transient run, open the ParaView `.series` manifest, such as OpenFOAM's `case.vtm.series`.
IGV loads the first snapshot and follows the manifest order. Left and Right step through snapshots.
Hold Ctrl while stepping to retain the camera. The title and `stats` show the declared time. Scripts can
select a zero-based `frame` on the `open` command or use the file-group commands to step.
[ParaView file series format](https://www.kitware.com/paraview-5-5-0-release-notes/)

Slices, clips, iso-surfaces, contours, glyphs, streamlines, LIC and calculated fields follow the time steps: each one
joins a filter pipeline that runs again on every snapshot you load (`list_filters`, `remove_filter`,
`clear_filters`; give a command `"persist": false` to apply it once). Space plays the snapshots over solver time
and Ctrl+Shift+Space plays them backward; at speed 1, one second is one unit of solver time.
`--animation-autoplay`, `--animation-speed-factor`, `--animation-time`, `--animation-progress` and `--frame-rate` work as in F3D, except that the window plays animations and camera walks at the display's rate unless `--frame-rate` is given; `{frame}` / `{frame:W}` in `--output` exports the snapshot sequence as PNGs.

A folder or pattern of files is a sequence too, one file per frame at `--frame-rate`: `igv capture/` or
`igv capture/frame_*.ply` plays a Gaussian splat capture that moves (4D). The next files are read in the background
while the current one shows, and frames already read stay in memory (up to 2 GB, and as much on the GPU), so a loop
that fits reads and uploads each frame once.

`--camera-walk=walk.json` walks the camera through any scene, on the same timeline:

```json
{"waypoints": [[2.5, -2.6, -21.4], [2.3, -2.6, -19.9], [2.2, -2.5, -16.9]], "speed": 1.2, "up": [0, -1, 0],
 "steps": 1, "hold": [0.5, 0.5], "fov": 50,
 "looks": [{"time": 1.2, "target": [-0.8, -2.5, -16.6], "hold": 0.6, "turn": 0.9}]}
```

Only `waypoints` is required. `speed` is in scene units per second; `steps` adds the movement of someone walking (0
glides). `--shutter=0.0125 --rolling-shutter=0.016` give exported frames motion blur and the slant of a phone's sensor,
from `--shutter-samples` (16) real renders per frame.

`--phone-camera` films the walk as a phone would, live in the window too: `--shutter=0.0125 --rolling-shutter=0.016`
and `--lens=1` (distortion, colour fringes, glow, darker corners, grain; 0 to 1). In the window one picture is blurred by
how the camera moves and how far away things are, instead of averaging several.

In the window, Space pauses the walk and Home restarts it. Click the picture and the Gaussian splats burn down from that
point: they turn into the outlines of their own ellipses and then into rising embers, and after five seconds they come
back. The walk goes on meanwhile. `--burn-on-click` does the same in any splat scene, and the command `burn` with an
`age` renders one moment of it.

`--coloring-range-mode=union` keeps one colour range over the snapshots (`coloring_range` with `scan` computes it
at once).

The desktop loads the initial dataset, dropped files, and timestep changes on a background Rust thread.
On Windows, the GPU device and render pipelines start on a worker while the native window processes events.
You can continue using the viewport while a new dataset loads. Add `--loading-progress` to show the loading indicator.
CFD filters, probes, line plots, boundary profiles, patch reports, and direct-volume resampling in the desktop viewer also run on background worker threads so the viewport stays responsive.

FluidX3D displays the six lattice faces for 3D snapshots and uses the origin and spacing stored in the file.
The current volume passes expand each lattice hexahedron into six tetrahedra. The lattice faces describe the
computational domain, and its fields include both fluid and solid sites as exported. The viewer uses the workflow
described by Stokes as a reference for its post-processing tools.
[FluidX3D field export](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md) ·
[Stokes results workflow](https://github.com/dhanninacs/stokes-cfd#what-you-get)

## Build

```sh
cargo build -p igv-cli --release                       # full: window + RTX + native CAD formats
cargo build -p igv-cli --release --no-default-features --features window,rtx   # lean, no native CAD
```

Needs Rust 1.88 or later. IronGeometryConverter (the `igc-*` crates) comes from crates.io; to build against a
local checkout instead, see the `[patch.crates-io]` note in `Cargo.toml`. `crates/igv-physicality` is a separate
workspace that needs the Physicality suite (not public); build it from its own directory.

Features of `igv-cli`: `window` (winit + egui), `rtx` (Vulkan ray tracing; falls back cleanly at run time
without RT hardware), `native-cad` (CATIA, SolidWorks, NX, Creo, Inventor, Fusion 360, Rhino, FreeCAD, IGES,
ACIS, binary USD via IronGeometryConverter and cadmpeg). 3MF, `.splat` and `.spz` are read in every build. The lean
build has no native CAD: loading one of those formats fails with an error that names the `native-cad` feature.
RTX shaders are compiled with `glslc` from the Vulkan
SDK when present; precompiled SPIR-V is committed as a fallback.

Beyond F3D's formats, every build also reads SLAM and VIO trajectories (TUM, KITTI, EuRoC), g2o pose graphs, COLMAP
sparse models, NeRF `transforms.json` camera rigs, trained instant-ngp fields (`.ingp`, drawn by the wgpu backend), Velodyne sweeps, URDF robots (with CSV joint logs), and Gaussian
splats in `.ksplat`, PlayCanvas SOG and compressed `.ply`, and glTF `KHR_gaussian_splatting`. `igv scan.ply --output=scan.sog` writes any of them as SOG, and
`--output=scene/lod-meta.json` as chunked SOG with five levels of detail, which PlayCanvas viewers stream.
ROS recordings (`.mcap`, `.db3`, `.bag`) show their lidar sweeps as one map; `igv drive.bag --point-history=2 --point-size=2` plays them, with the
last two seconds of points in view. The robot is drawn when the recording describes it (`robot_description`) or a `robot.urdf`
lies beside it. LAS and LAZ files with GPS time play the same way: `igv flight.laz --point-history=5` shows the last five
seconds of the survey.

`scripts/package.ps1` (PowerShell 7, also on Linux) builds a release and packages it with the licences: a `.zip` on
Windows, a `.tar.gz` elsewhere, each with a SHA-256 file.

## Layout

| Crate | Role |
|---|---|
| `igv-scene` | GPU-agnostic scene, camera, options, backend and loader traits |
| `igv-load` | IronGeometryConverter adapter (meshes, scene graph, PBR materials, textures, point clouds, Gaussian splats, curves, NURBS) |
| `igv-command` | Typed command layer, picking, history and replay |
| `igv-render-wgpu` | Raster PBR: IBL, shadows, SSAO, FXAA/SSAA, OIT, edges, grid, axes, points, lines, scalar colouring, Gaussian splats (GPU radix sort) |
| `igv-render-rtx` | RTX path tracer: ash, hardware BVH, NEE + MIS, HDRI importance sampling, GGX rough transmission & Beer-Lambert volume absorption, à-trous denoiser; Gaussian splats composited analytically for primary rays and ray-traced via ellipsoid BLAS for reflections, refractions, GI, and soft shadows |
| `igv-agent` | MCP and JSON-RPC server |
| `igv-app` | Interactive window (F3D key and mouse bindings, overlays, console, drag and drop, watch mode) |
| `igv-cli` | The `igv` binary |
| `igv-physicality` | Physicality `Renderer` (including shared-device `wgpu` embedding), `viz.*` tool forwarding bridge, geometric findings/caveat overlays, and VTU/glTF provenance interchange (a separate workspace; needs the Physicality suite) |
| `igv-bench` | Benchmarks against F3D on the same machine |
| `igv-ffi` | C ABI (`include/igv.h`) and zero-dependency Python `ctypes` bindings for embedding |
| `igv-regress` | Golden-image regression suites for the wgpu and RTX backends |

## Measured

Numbers are from a desktop with two RTX 3090 Ti GPUs. See `bench/out/results.md` for the F3D comparison.

| | |
|---|---|
| Binary size | 31 MB with window and ray tracing, about 140 MB with native CAD (F3D 4.0 install: 190 MB); release zip 11 MB lean |
| Load a 1M-triangle binary STL | ~200 ms |
| Raster, 1M triangles, 1920x1080 | ~4 ms/frame (10M: ~12 ms/frame) |
| Path tracing, 1M triangles, 1920x1080 | ~3 ms per sample per pixel |
| Path tracer white furnace (diffuse, metal, glass) | 0.500 / 0.500 / 0.503 against 0.5 expected |
| Gaussian splats, 1M, wgpu | about 9 ms/frame (GPU radix sort) |
| Walk through 5M Gaussian splats, 1920x1080 | 60 fps, the limit of the display, also with `--phone-camera` |
| Cold start to PNG vs F3D 4.0.1, up to 0.4M triangles | 0.72-0.73x F3D time, 0.94-1.01x memory |
| 4M triangles vs F3D 4.0.1 | 0.51 s against 0.98 s, 344 MB against 700 MB |
| 20M triangles vs F3D 4.0.1 | 0.85 s against 2.49 s, 0.84 GB against 2.70 GB |

## Known gaps

See the end of PLAN.md ("Status") for the current list. The main gaps:

- Formats: IGES, binary USD and the proprietary CAD formats need the `native-cad` build.
- STEP colours: MAPPED_ITEM and product colours, non-RGB colour specs and per-face colours on faceted solids are not
  read yet. Per-face materials are in progress. IGES colours are per body only. Face and edge colours of
  F3D's `xcaf-colors.stp` and `xcaf-colors.xbf` match F3D.
- Rendering: meshlets, GPU occlusion culling and LOD are not done (per-instance frustum culling is). The RTX backend
  does not draw volumes, as F3D gives ray tracing precedence over volume rendering.
- RTX: Intel OIDN, OptiX and DLSS-RR are not wired in. The built-in a-trous denoiser ships.
- Platforms: Windows and Linux. On Linux, CI runs the tests and golden images (wgpu and RTX on Mesa's lavapipe), and
  the window has been checked under WSLg. A Linux binary needs glibc of the system it was built on (2.39 on Debian
  13), a Vulkan driver, and Wayland or X11 with libxkbcommon for the window. macOS is unverified.

## Regression

`crates/igv-regress` holds 35 wgpu (9 of them CFD and time-series views, 4 VTK volume filters, plus depth display, bokeh background blur, stochastic blending, TAA + stochastic, and axes-grid labels) and 5 RTX golden images (including rough glass with Beer-Lambert volume absorption and ray-traced Gaussian splat reflections & shadows), compared with a CIE76 dE metric. Mean dE against F3D per
model is in docs/F3D_PARITY.md, section 6.

## Licence

MIT OR Apache-2.0.
