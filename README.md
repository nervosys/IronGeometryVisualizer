# IronGeometryVisualizer (`igv`)

A fast, lightweight, agent-first 3D file viewer in Rust. It reimplements what F3D (on VTK) does as a viewer,
loads files through [IronGeometryConverter](../IronGeometryConverter), renders with physically based
raster shading on any GPU, adds real-time path tracing on NVIDIA RTX, and plugs into the Physicality suite.

Status: early (0.1). See [PLAN.md](PLAN.md) for the roadmap and [docs/F3D_PARITY.md](docs/F3D_PARITY.md) for
feature-by-feature parity with F3D.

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

## Build

```sh
cargo build -p igv-cli --release                       # full: window + RTX + native CAD formats
cargo build -p igv-cli --release --no-default-features --features window,rtx   # lean, no native CAD
```

Features of `igv-cli`: `window` (winit + egui), `rtx` (Vulkan ray tracing; falls back cleanly at run time
without RT hardware), `native-cad` (CATIA, SolidWorks, NX, Creo, Inventor, Fusion 360, Rhino, FreeCAD, IGES,
ACIS, binary USD via IronGeometryConverter and cadmpeg). 3MF, `.splat` and `.spz` are read in every build. The lean
build has no native CAD: loading one of those formats fails with an error that names the `native-cad` feature.
RTX shaders are compiled with `glslc` from the Vulkan
SDK when present; precompiled SPIR-V is committed as a fallback.

## Layout

| Crate | Role |
|---|---|
| `igv-scene` | GPU-agnostic scene, camera, options, backend and loader traits |
| `igv-load` | IronGeometryConverter adapter (meshes, scene graph, PBR materials, textures, point clouds, Gaussian splats, curves, NURBS) |
| `igv-command` | Typed command layer, picking, history and replay |
| `igv-render-wgpu` | Raster PBR: IBL, shadows, SSAO, FXAA/SSAA, OIT, edges, grid, axes, points, lines, scalar colouring, Gaussian splats (GPU radix sort) |
| `igv-render-rtx` | RTX path tracer: ash, hardware BVH, NEE + MIS, HDRI importance sampling, à-trous denoiser; splats composited on the CPU after tracing |
| `igv-agent` | MCP and JSON-RPC server |
| `igv-app` | Interactive window (F3D key and mouse bindings, overlays, console, drag and drop, watch mode) |
| `igv-cli` | The `igv` binary |
| `igv-physicality` | Physicality `Renderer` implementation and scene adapter (built with `-p igv-physicality`) |
| `igv-bench` | Benchmarks against F3D on the same machine |

## Measured

Numbers are from a desktop with two RTX 3090 Ti GPUs. See `bench/out/results.md` for the F3D comparison.

| | |
|---|---|
| Binary size | 15.7 MB lean, 142 MB with native CAD (F3D 4.0 install: 190 MB) |
| Load a 1M-triangle binary STL | ~200 ms |
| Raster, 1M triangles, 1920x1080 | ~4 ms/frame (10M: ~12 ms/frame) |
| Path tracing, 1M triangles, 1920x1080 | ~3 ms per sample per pixel |
| Path tracer white furnace (diffuse, metal, glass) | 0.500 / 0.500 / 0.503 against 0.5 expected |
| Gaussian splats, 1M, wgpu | about 9 ms/frame (GPU radix sort) |
| Cold start to PNG vs F3D 4.0, small and medium models | 0.66-0.85x F3D time |
| Large models vs F3D 4.0 (4M to 20M triangles) | 0.4-0.8x time, 0.35-0.53x memory. Re-benchmark pending |

## Known gaps

See the end of PLAN.md ("Status") for the current list. The main gaps:

- Formats: FBX, COLLADA, VTK and most scientific and image formats are not readable yet (see
  docs/F3D_PARITY.md, section 4). IGES and binary USD need the `native-cad` build.
- STEP colours: MAPPED_ITEM and product colours, non-RGB colour specs and per-face colours on faceted solids are not
  read yet. Per-face materials are in progress. IGES colours are per body only.
- Rendering: glTF skinning and morph targets, `KHR_texture_transform`, the final-shader hook, meshlet and LOD culling,
  rough transmission and volume absorption. Volumes, glyphs, streamlines and animation are not started.
- RTX: Intel OIDN, OptiX and DLSS-RR are not wired in. The built-in a-trous denoiser ships.

## Regression

`crates/igv-regress` holds 17 wgpu and 3 RTX golden images, compared with a CIE76 dE metric. Mean dE against F3D per
model is in docs/F3D_PARITY.md, section 6.

## Licence

MIT OR Apache-2.0.
