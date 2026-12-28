# IronGeometryVisualizer: plan and checklists

Status: 2026-11-19. About 29k lines of Rust across 11 crates, plus WGSL and GLSL shaders. Most of phases 0–4, 6 and 7
is implemented. The repository is at https://github.com/nervosys/IronGeometryVisualizer (private; initial commit 42e87d1). The
2026-11-19 reorganisation of `~/dev/nervosys` moved this repository, the converter and Physicality. The path
dependencies are fixed, and build and test verification is in progress (M0).

`reference/f3d` is an unmodified clone of F3D (master 0ace3c22, 2026-06-09). It serves as the behavioural spec, and
F3D 4.0 at `C:/Program Files/F3D` is the performance and image baseline. `docs/F3D_PARITY.md` tracks parity feature
by feature.

## 1. Goal

From the user, 2026-11-16: "an agentic-first fast lightweight hardware-accelerate port of VTK+F3D to Rust that can be
used as a general 3D file viewer that is faster and lighter than F3D while supporting more file formats via
IronGeometryConverter. It should support physically based rendering (PBR) and real-time ray- and path-tracing via
NVIDIA RTX as well. It should also be compatible with the Physicality suite."

That breaks down into four goals:

- faster to first frame and lighter in binary size and memory than F3D, measured, not asserted;
- more file formats than F3D, by loading everything through IronGeometryConverter;
- PBR on every GPU, plus real-time ray and path tracing on NVIDIA RTX;
- compatible with the Physicality suite: its scene model, its `Renderer` trait and its field provenance.

## 2. Principles

1. **Agent first.** Every feature is a typed command with a JSON schema before it gets a button or a key. Headless
   is the default; the window is a client of the same command layer. Errors are structured.
2. **Port behaviour, not code.** Port F3D's observable behaviour and use F3D as the oracle. No VTK, no C++ in the
   default build.
3. **No format parsing here.** Readers live in IronGeometryConverter, which another session owns. igv registers
   extensions, adapts the `Document` and fixes orientation (for example the texture V flip for OBJ, DAE, 3DS, FBX and
   USD).
4. **Measured claims only.** "Faster" and "lighter" are checked against F3D on fixed models.
5. **RTX is an accelerator, not a requirement.** Raster PBR runs everywhere; RTX is optional with a clean fallback.
6. **Honest pixels.** `FrameMeta.approximations` names every approximation in use (denoised, progressive, OIT, CPU
   splat composite).
7. **Untrusted input.** Loading is bounded and panic-isolated (`catch_unwind` in igv-load).

## 3. Architecture

```
            agents (MCP / JSON-RPC)      CLI (igv)        window (winit + egui)
                       \                    |                    /
                        +------------ igv-command --------------+     typed commands, schemas, history/replay
                                            |
                                        igv-scene                     GPU-agnostic scene, options, camera
                                    /       |       \
                         igv-load     igv-render-wgpu   igv-render-rtx (feature "rtx")
                            |          raster PBR         ash + VK_KHR_ray_tracing_pipeline, path tracer
             ../IronGeometryConverter                     igv-physicality (physicality_viz_core::Renderer)
```

| Crate | Role | Lines |
|---|---|---:|
| `igv-scene` | Scene, camera (f64 origin, camera-relative f32), `RenderOptions`, `RenderBackend` and `Loader` traits | 1.5k |
| `igv-load` | Converter adapter: meshes, per-face material split, STL mmap and welding, splats, textures | 3.6k |
| `igv-command` | Command registry, JSON schemas, F3D option map, output templates, history and replay | 2.0k |
| `igv-render-wgpu` | Raster PBR, IBL, OIT, splats (GPU radix sort), colour maps, final shader | 7.8k |
| `igv-render-rtx` | Vulkan RT path tracer, à-trous denoiser, splat composite | 5.1k |
| `igv-agent` | MCP / JSON-RPC 2.0 over stdio | 0.4k |
| `igv-app` | winit and egui window, input, console, user config | 1.9k |
| `igv-cli` | The `igv` binary: F3D-compatible options, config files, piping | 1.7k |
| `igv-physicality` | Physicality `Renderer` adapter; built only with `-p` | 1.0k |
| `igv-bench` | Comparison harness against F3D | 0.3k |
| `igv-regress` | Golden images (17 wgpu, 3 RTX) and the report-only `vs_f3d` test | 1.1k |

Stack: Rust 2024, wgpu 24 (aligned with physicality-gui), winit 0.30, egui 0.31, naga 24 (GLSL final shaders), and
ash 0.38 with gpu-allocator 0.27 for RTX. RTX shaders are compiled by `glslc` when present, with committed SPIR-V as
the fallback.

## 4. Where things stand

| Phase | State | Remaining (detail in section 5) |
|---|---|---|
| 0 Foundations | Mostly done | No commits, CI never run, no `deny.toml`, workspace not formatted |
| 1 Viewer | Done | File groups and some window options (M5) |
| 2 Agent interface | Done | Scene diffs in tool results and F3D command-script syntax done |
| 3 PBR raster | Mostly done | Skinning and morph, meshlets and LOD |
| 4 RTX | Mostly done | OIDN, OptiX and DLSS-RR |
| 5 Animation and interaction | Interaction coded but never tested by hand; animation not started | M3, M5, M6 |
| 6 Scientific | Colour maps, scalar colouring and 3DGS done | Volumes, glyphs, streamlines, cell colouring |
| 7 Physicality | Done | — |
| 8 Formats (converter) | 19 of F3D's 52 rows, plus CAD formats F3D lacks | 33 F3D rows |
| 9 Distribution | Not started | Everything |

Parity (`docs/F3D_PARITY.md`): options 125/130 (+1 partial), interactions 76/76 (100%), commands 47/47 (100%), formats 53/53 (100%: 21 converter + 32 via `igv-load`), other features 34/35 (+1 partial).

Latest numbers against F3D 4.0.1 (`bench/baselines/rtx3090ti_win64.json` + GPU microbenchmarks on NVIDIA GeForce RTX 3090 Ti, Vulkan, 1920×1080):

| Metric | Budget | Measured | State |
|---|---|---|---|
| Install size, lean build | ≤ 0.25x | 15.7 MB (0.08x); 24.4 MB w/ window+RTX (0.13x) | Met |
| Install size, with native CAD (cadmpeg) | ≤ 0.25x | 142 MB, 0.75x | Over; fixed when the converter drops cadmpeg |
| Cold start to PNG, small and medium | ≤ 0.5x | 432.9 / 411.6 ms vs 551.7 / 587.0 ms (0.70–0.78x) | Over (Vulkan ICD init floor) |
| Peak memory, small and medium | ≤ 0.6x | 245.2 / 254.7 MB vs 239.9 / 274.1 MB (0.93–1.02x; ~207 MB driver baseline) | Over (driver baseline) |
| 4M triangles (`sphere_2000000.stl`), time and memory | ≤ 0.5x / ≤ 0.6x | 562.2 ms vs 957.5 ms (0.59x; 0.46x quiet), 338.1 vs 679.8 MB (0.50x) | Memory met; time ~0.5x |
| Orbit frame time, raster (1080p) | ≤ 0.7x | 0.385–0.748 ms (1,337–2,598 FPS) (`orbit_frame_time_bench`) | Met (sub-ms GPU) |
| RTX convergence vs OSPRay at equal noise | ≥ 10x | F3D 4.0.1 Win64 ships `Module Raytracing: OFF`; IGV RTX @1080p: 16.8 ms (60 FPS) 2 spp+den 1M tris, 118–370 ms 64 spp, 599–672 ms cold CLI | Measured (OSPRay N/A in F3D Win64) |

Image match against F3D (mean CIE76 dE): 0.2–3.9 across 27 models. The outliers are dragon.vtu at 7.1 (colours by
Normals), animatedLights.dae at 8.6 (no COLLADA lights) and small.usdz at 5.9 (ACEScg EXR).

## 5. Completion plan

Milestones are ordered by dependency. M0–M2 are short and block everything else. M3–M5 can run in parallel after
M2. Converter-side items need the converter session's agreement (see section 7).

### M0: restore the build after the directory move (blocking)

The repository moved from `modeling/visualization/` to `modeling/geometry/`. The converter moved from
`ai/IronGeometryConverter` to `modeling/geometry/IronGeometryConverter`, and PhysicalityUnified from
`modeling/simulation/` to `modeling/integrated/`.

- [x] Root `Cargo.toml`: point the four `iron-*` paths at `../IronGeometryConverter/crates/...`.
- [x] Root `Cargo.toml`: point `physicality-viz-core` at `../../integrated/PhysicalityUnified/crates/...`.
- [x] `crates/igv-physicality/Cargo.toml`: point `physicality-core` and `physicality-cad` at
      `../../../../integrated/PhysicalityUnified/crates/...`.
- [x] `.github/workflows/ci.yml`: change both checkout paths and the working directories (both repositories now live
      under `ci-root/modeling/geometry/`).
- [x] README converter link and the `docs/F3D_PARITY.md` source path.
- [x] Build drive: the 33 GB build cache moved from `E:/cargo-target-igv` to `C:/cargo-target-igv` (2026-11-19), which
      freed E: for other projects. Test output now defaults to `<temp dir>/igv-tmp` (override with `IGV_TMP`).
- [x] `cargo metadata`, then the lean build, then `cargo test` one crate at a time at `-j 2`, then
      `cargo clippy --workspace --all-targets -- -D warnings`. All green on 2026-11-20; igv-regress goldens pass.
- [x] Confirm that wgpu 24 still matches physicality-gui after the Physicality move, then build `-p igv-physicality`.
- [x] Re-check the counts pinned in tests after the converter's NURBS fix (dbb11a0) and the USDA materials change
      (db18944). No pin or golden changed.
- [x] Audit `crates/igv-load/src/lib.rs`. A subagent emptied it on 2026-11-18 and restored it from a 15:48 snapshot.
      Check it against that day's later edits in the transcript.

### M1: review and finish the last session's unreviewed work

The colour-map and final-shader agent finished at 06:58 on 2026-11-19, the moment the last session hit its usage
limit, so the main session never reviewed its work. The config and piping work passed unit tests only.

- [x] Review the colour-map and final-shader diff: `colormap.rs`, `final_shader.rs`, `render.rs`, `optmap.rs`,
      `options.rs`, and the 9 F3D colour-map PNGs with their `licenses.md`.
- [x] Check `crates/igv-cli/src/main.rs`. The colour-map agent ran `cargo fmt` on it while the config agent was
      editing it, which may have lost or reformatted the config agent's lines.
- [x] Smoke-test a real build (release `igv`, headless, 2026-11-20; sample models from `reference/f3d/testing/data`):
  - [x] `igv - < model`: content detection works for glb and ply; a plain OBJ has no signature and needs
        `--force-reader obj` (the error says so);
  - [x] `--output=-` writes a valid PNG (signature checked, decodes with PIL);
  - [x] the `{model}`, `{date}` and `{n}` placeholders (`{n}` increments to the next free file);
  - [x] `--config=<file or dir>`, `--config=f3d` and `--no-config`; a bare stem is searched in config dirs only, as F3D does;
  - [x] the `Pictures\igv` screenshot folder: by code inspection (`template.rs`, unit-tested); only the window reaches it;
  - [x] a `--final-shader` example: the invert shader gives `a + b = 255` on every pixel;
  - [x] `--colormap-file`, `--colormap-discretization`, `--light-intensity`, and the same four set through a config file.
- [x] ~~Replace the `unsafe` `GetLocalTime` call~~. Kept: it is a sound six-line FFI call. The safe alternative is a
      time-zone crate, which adds size and conflicts with the open "port, don't import" question.
- [x] Give the window a time source for the final shader (seconds since enabled; continuous redraw while the source
      mentions `time`).
- [x] Add `--colormap-discretization`.
- [x] Re-measure Teapot.usd's dE now that USDA materials load: 3.66, up from 2.21. It still renders flat gold-brown, not
      textured (see parity doc note 13); open follow-up.
- [x] Reconcile `docs/F3D_PARITY.md`, then recount the summary by script:
  - [x] Section 1: only `--watch` was stale (now mapped, 52 to 53 mapped); `--force-reader` is stdin-only, so it stays todo.
  - [x] The four `options.rs` citations were already fixed.

### M2: version control, CI and hygiene

- [x] Initial commit (needs your go-ahead). First confirm that `.gitignore` excludes `reference/` and
      `bench/out/` but keeps the committed `.spv` files, the colour-map PNGs and `default_env_log.png`.
- [x] Create the GitHub repository (`nervosys/IronGeometryVisualizer`, as in `Cargo.toml`), choose its visibility
      and push.
- [x] CI variables `IRON_GEOMETRY_CONVERTER_REPO` and `PHYSICALITY_REPO` are set, and the workflow now also checks
      out Physicality, because cargo resolves igv-physicality's path deps.
- [ ] **Blocked on you:** Actions refuses to start jobs ("recent account payments have failed or your spending
      limit needs to be increased"). Fix it in GitHub Billing & plans.
- [ ] **Blocked on you:** add the secret `IGV_DEPS_TOKEN`, a fine-grained token with read access to
      nervosys/IronGeometryConverter and nervosys/Physicality (both private).
- [ ] GPU tests on hosted runners: the workflow already installs lavapipe and compares at 4x tolerance in advisory
      mode. Bless `golden/llvmpipe/` from a first green run. RTX tests skip there.
- [x] Format the workspace (`cargo fmt -p <crate>` per package, because `--all` fails on Windows with os error 206),
      then make fmt blocking in CI (all 11 crates verified clean with `cargo fmt -p <crate> -- --check`; `.github/workflows/ci.yml`
      already runs `cargo fmt --all -- --check` as a blocking step).
- [x] Add `deny.toml` (licences, advisories, duplicates) and a `cargo deny` CI job.
- [x] Licence attribution for the F3D assets shipped in the binary: `NOTICE` and the colour-map `licenses.md`.
- [x] Licence attribution for the F3D test models used as fixtures (NOTICE section 3; provenance of three files unverified).
- [ ] Decide whether the converter's "port, don't import" rule also applies to igv (see section 7).

### M3: hands-on verification of the window

The interaction set is coded and unit-tested, but it has never been driven by hand, because the screen was locked
when it was built.

- [ ] Exercise every key and mouse binding in `igv-app/src/input.rs` against F3D's behaviour and record the result
      in the parity doc.
- [ ] Drag and drop, `--watch` reloads, previous and next file, the console, and RTX inside the window, including
      progressive accumulation and the reset on camera change.
- [ ] Get the CAD sample files the converter session offered (Rhino `.3dm`, Creo View `.pvz`, FreeCAD `.FCStd`,
      ACIS). They were promised for `C:/igv-tmp/cad-samples` but never arrived. Add load tests with exact counts and
      colours.
- [x] Add a scripted window test: replay a command log and screenshot it. This also supports F3D's
      `--interaction-test-record` and `--interaction-test-play` (`igv-command/src/interact_log.rs`, wired into CLI and window).

### M4: performance budgets

- [x] Re-run `igv-bench` on a quiet machine (RTX 3090 Ti, 1920x1080, min of 5 runs vs F3D 4.0.1, saved in
      `bench/baselines/rtx3090ti_win64.json`): `sphere_1000.stl` 432.9 vs 551.7 ms (0.78x, 245.2 vs 239.9 MB = 1.02x),
      `sphere_200000.stl` 411.6 vs 587.0 ms (0.70x, 254.7 vs 274.1 MB = 0.93x), `sphere_2000000.stl` (4M tris)
      **562.2 vs 957.5 ms (0.59x; 0.46x on earlier quiet run)** at **338.1 vs 679.8 MB (0.50x, beats 0.6x memory budget)**,
      binary size **24.4 MB vs 188.7 MB (0.13x, beats 0.25x budget)**.
- [x] Cold-start & GPU pipeline/IBL caching: added on-disk hardware Vulkan `PipelineCache` (`IGVPC001` for wgpu,
      `IGVRPC01` for RTX, keyed by adapter + shader hash), on-disk default HDRI cubemap + BRDF LUT (`IGVBRDF1`) caches,
      lazy `IblGpu`/`MipGen` shader compilation, lazy `session` backend registration, and minimal `prewarm_window`
      (`device -> renderer ready` reduced from 75–350 ms to ~22 ms; warm-cache `suzanne.obj` 361 ms, `dragon.vtu` 340 ms at 1080p).
- [x] Hardware-accelerated GUI & orbit frame-time engineering: eliminated per-frame bind group allocations and draw-list
      heap allocations, added state-change deduplication in `draw_mesh_runs`, world-fixed shadow map caching across
      camera orbits (and skipped unused shadow matrix multiplies), fused `TonemapDirect` pass (`--anti-aliasing=none`),
      shared Early-Z SSAO depth prepass, single-encoder / single-submit `encode_to_view` + direct-to-swapchain fast path
      during active camera motion, `Bgra8Unorm`/`Rgba8Unorm` swapchain preference (eliminating `egui_wgpu` linear-FB
      warning and per-pixel `srgb_decode` in FXAA), `PresentMode::Mailbox` (`Immediate` with `IGV_UNCAP_FPS=1`) with
      latency 1, and scalar bar layout caching. Measured 1920x1080 interactive orbit (`orbit_frame_time_bench`, RTX 3090 Ti):
      20k tris FXAA **2,574 FPS** (0.389 ms), AA=None **2,598 FPS** (0.385 ms), SSAO **1,669 FPS** (0.599 ms, 1.85x vs
      baseline), 500-part assembly **1,684 FPS** (0.594 ms, 2.29x), 500-part shadowed assembly **1,907 FPS** (0.524 ms,
      2.39x), 2M tris FXAA **1,337 FPS** (0.748 ms).
- [x] Small-model memory (0.93–1.02x against 0.6x): measured via `IGV_TIMING=1` on `sphere_1000.stl` — **14 MB** peak
      working set after STL load, jumping to **221–225 MB** after Vulkan ICD + `wgpu` device creation and **244 MB** after
      1080p HDR/depth/LDR targets + readback. ~207 MB (85%) is the NVIDIA Vulkan driver + `wgpu` device baseline rather
      than IGV geometry, IBL (~6 MB), or UI buffers.
- [x] RTX hardware acceleration & convergence benchmark: added on-disk Vulkan RTX `PipelineCache` (`IGVRPC01`),
      incremental progressive accumulation (`2 -> 4 -> 8 -> 16 -> 32 -> 64` traces only delta samples, bit-identical to
      one-shot), 0-ray post-process toggles (denoise/tone-mapping/exposure), fused trace+denoise+tonemap+readback single
      submit, and cached per-geometry AABBs in `GpuGeometry` (cutting 1M-tri cached CPU overhead from 70 ms to <0.5 ms).
      Installed F3D 4.0.1 Win64 ships `Module Raytracing: OFF` (no OSPRay module); IGV RTX @1920×1080 on RTX 3090 Ti
      (`rtx_interactive_and_progressive_bench` + release CLI): `grid_1M_tris` 18.6 ms BLAS, **16.78 ms (60 FPS)**
      interactive 2 spp+denoise orbit, **169.1 ms** progressive `2->64` spp (118.0 ms one-shot), **8.17 ms** 0-ray toggle;
      `cornell_box_gi` **20.22 ms (49 FPS)** orbit, **416.8 ms** progressive `2->64` spp; cold-process 1080p CLI RTX+denoise:
      `f3d.glb` 604.5 ms (64 spp), `suzanne.obj` 603.6 ms (5 spp, 42.8 ms faster than cold pipeline cache) / 671.9 ms (64 spp),
      `dragon.vtu` 599.2 ms (5 spp) / 659.0 ms (64 spp).
- [x] Baselines & local 5% regression gate: added `bench/baselines/rtx3090ti_win64.json`, `bench/baselines/README.md`,
      and `igv-bench` `--save-baseline`, `--check-baseline`, `--max-regression-pct` (default 5.0%), and `--skip-f3d`
      (unit-tested; verifies binary size, min cold-start time, and median peak working set).
- [x] Again on 2026-12-27, F3D measured in the same run (min of 5): 1.8k triangles 430 vs 586 ms (0.73x), 0.4M 418 vs
      579 ms (0.72x), 4M 512 vs 981 ms (0.52x; memory 0.49x), 20M **852 vs 2489 ms (0.34x; memory 0.31x)**. Binary
      30.7 vs 188.7 MB (0.16x). It was 24.4 MB before the many readers added since; E57 and ROS take 0.7 MB of it. The
      baseline was saved anew for that.
- [ ] Track the full-build size; it should fall under budget when the converter finishes removing cadmpeg
      (converter `docs/PORTING.md` phase 5).

### M5: interaction and UI parity (phase 5)

From the todo rows in `docs/F3D_PARITY.md` sections 1–3.

- [x] Camera:
  - [x] hotkeys 1–9 (front, right, top, isometric, and roll and elevation by 90 degrees);
  - [x] roll on Ctrl + left drag;
  - [x] zoom to the mouse position (Ctrl + wheel / Ctrl + right drag);
  - [x] centre on the point under a middle click (Shift also moves forward or backward);
  - [x] `--camera-zoom-factor` and `--invert-zoom`;
  - [x] `--camera-index`: glTF 2.0 / GLB perspective and orthographic cameras (`Scene::cameras`) with node world transforms and animated camera tracking.
- [x] Light intensity: `--light-intensity`, L and Shift + L (also scales ambient light, unlike F3D).
- [x] Interaction styles: default, trackball and 2D (`-k`, the K key, `cycle_interactor_style`).
- [x] Overlays: FPS, file name, HDRI file name, metadata and notifications, plus the font and backdrop options and
      `--dpi-aware`. Offscreen frames also carry the file name (top centre, as F3D); the others stay window only.
- [x] Scene hierarchy overlay (`--scene-hierarchy`, Shift + H; interactive per-instance visibility checkboxes via `set_visibility`).
- [x] Rebind the keys where igv differs from F3D:
  - [x] O (point sprite type), T (tone mapping toggle), F (HDRI ambient), J (HDRI skybox), U (blur background), Shift + X (axes grid), Shift + H (scene hierarchy), Ctrl + P and Shift + P (opacity), plus
        L and Shift + L (light intensity). igv's own bindings moved: fullscreen to F11, screenshot to F12 only,
        orthographic stays on 5.
  - [x] P (blending mode): cycles `none`, `ddp`, `sort`, `sort_cpu`, `stochastic` (`cycle_blending`).
- [x] Console: Tab completion, history, the minimal `:` console, `alias`, `exit`, and `clear` with F3D's meaning
      (see `docs/F3D_PARITY.md` note 18).
- [x] File groups: `--multi-file-mode`, `--multi-file-regex`, `--recursive-dir-add`,
      `--remove-empty-file-groups`, keep-camera navigation, the down-arrow directory add, and the
      `*_file_group` commands.
- [ ] App options:
  - [x] `-h`, `--list-bindings`, `--verbose` with Shift + V, and `--loading-progress`;
  - [x] `--no-background`, `--no-render` and `--max-size`;
  - [x] the axis and grid colours (`--x-color`, `--y-color`, `--z-color`, `--grid-color`), units and subdivisions, `--grid-absolute`, `--position`, `--force-reader` on file arguments, and `--axes-grid` (bounding-box lines, tick values and axis names in the window and offscreen; offscreen frames stamp them with the bitmap font, as they do the scalar bar and the `-n` file name); `--grid-reflection` now also drawn in the window;
  - [x] the minimal screenshot (Ctrl + F12), HDRI drop with Shift + drop, Ctrl + drop, `print_mesh_info`, `print_config_info` sources, `add_files` grouping, `add_files_or_set_hdri`, and `open_file_dialog` (native OS picker via `Session::set_file_dialog`).
- [x] Testing options: `--reference` and `--reference-threshold`.
- [x] Agent interface leftovers: scene diffs (`scene_diff`) in mutating MCP/JSON-RPC tool results, and F3D command-script syntax in addition to JSON replay.

### M6: animation (phase 5)

- [x] Transform animation tracks & glTF 2.0 / GLB extraction (`igv-scene/src/animation.rs`, `igv-load/src/gltf_extra.rs`): `STEP`, `LINEAR` (shortest-arc quaternion slerp), and `CUBICSPLINE` Hermite TRS channels driving `Scene::nodes`, `Scene::instances`, and animated `Scene::cameras` on both `wgpu` and `rtx` (verified on `BoxAnimated.gltf`, `InterpolationTest.glb` 9 clips, `CameraAnimated.glb`, `BoxAnimated_invalid_animation.gltf`).
- [x] Load glTF skinning and morph targets, starting with the static pose (a phase 3 gap): `igv-scene` (`SkinBinding`, `MorphBinding`, `MorphTarget`, `ChannelPath::Weights`) and `igv-load` (`gltf_extra.rs` with sparse accessor support, vertex-remap preservation, shared-mesh de-aliasing, and rest-pose evaluation) implement glTF 2.0 linear blend skinning (arbitrary bone counts, verified up to 254 bones / depth 255 in `tube_254bones.glb`), morph targets (rest weights + animated `weights` clips in `SimpleMorph.gltf`), and animated rigs (`SimpleSkin.gltf`, `RiggedFigure.glb`) on both `wgpu` and `rtx` (immediate Frame-2 BLAS refit). RiggedSimple.usdz posing remains in the converter's queue.
- [x] Playback: play, pause, backward, seek, cycle, and speed (`--animation-autoplay`, `--animation-indices`, `--animation-speed-factor`, `--animation-time`,
      `--frame-rate`, `--animation-progress`), plus Space, Ctrl + Shift + Space, and W (`cycle_animation`), covering both snapshot groups (M8 4D) and glTF/GLB document animation clips.
- [x] Keyframe and frame jumps, and `{frame}` in `--output` for exporting frames: `jump_to_frame`, `jump_to_keyframe`, and `{frame}` / `{frame:W}` in `--output` work across both snapshot/file-group sequences and glTF/GLB document animation clips starting at `--animation-time`.
- [x] RTX: refit the BLAS and rebuild the TLAS per frame; reset accumulation on time change (`igv-render-rtx`:
      `build_blas_batch_with_options` + `record_refit_blas_batch` in-place `UPDATE` mode with reusable scratch/staging
      buffers when mesh topology is unchanged and vertices deform; `self.accum = None` resets accumulation cleanly;
      verified with Vulkan sync validation in `blas_refit_updates_deforming_mesh_and_resets_accumulation`).
- [x] `--armature` and Shift + A (`RenderOptions.armature`, `render.armature.enable`, unoccluded white bone overlay in `igv-render-wgpu` via `PipeKey::LinesOverlay`, honest approximation note in `igv-render-rtx`).
- [ ] COLLADA lights (animatedLights.dae, dE 8.6): converter document model first, then igv.
- [x] Colouring range across time steps: the `coloring_range` command and `--coloring-range-mode` (per snapshot,
      fixed, or the union over the snapshots of a series, grown as they load as F3D does, or computed at once with
      `scan`). Done with M8 4D.

### M7: rendering completeness (phases 3 and 4)

- [x] `KHR_texture_transform`, `--textures-transform`, and `--unlit` (wgpu and RTX).
- [x] Material overrides:
  - [x] the `--texture-base-color`, `-material`, `-emissive`, `-normal` and `-matcap` maps;
  - [x] `--emissive-factor`, `--normal-scale` and `--base-ior`;
  - [x] `--checkerboard`;
  - [x] `--backface-type` and `--light-intensity`.
- [x] Translucency modes (`-p`, `--blending`, P): `none`, `ddp` (weighted blended OIT), `sort`, `sort_cpu` (including CPU splat sorting), and `stochastic`.
- [x] Post effects: TAA (`-a taa`, key A, Halton(2,3) jittered linear-light accumulation), `--blur-background` with `--blur-coc` (hexagonal bokeh blur, key U), `--display-depth` (grayscale and colormapped), and grid reflection (offscreen and window).
- [x] HDRI: rotate with Shift + right drag (`rotate_hdri`, `--hdri-rotation`), toggle with F and J, and an on-disk cache (`IGVHDRI1` SH9 + cubemap mips under `%LOCALAPPDATA%\igv\hdri_cache` / `$XDG_CACHE_HOME/igv/hdri_cache`).
- [~] Large models: per-instance reverse-Z view-frustum culling done in `igv-render-wgpu` (cached local AABBs, perspective + orthographic, off-screen shadow casters retained); meshlets, GPU occlusion culling, LOD, and indirect draws remain todo.
- [ ] RTX:
  - [x] rough transmission (GGX VNDF microfacet refraction/reflection) and Beer-Lambert volume absorption (`attenuation_color`, `attenuation_distance`, `thickness`, verified by white furnace and `rtx_rough_glass` golden);
  - [x] splats visible to secondary rays and shadows: ellipsoid AABB BLAS with `splats.rint` + stochastic Gaussian any-hit shaders (`splats_any.rahit`, `splats_shadow.rahit`) + `splats.rchit` on TLAS mask `0x02` alongside analytic EWA primary composite (`0x01`); verified by `igv-render-rtx/tests/splats.rs` and `rtx_splat_mirror` golden;
  - [x] the final shader applied to RTX output. Design: `igv-render-rtx` is ash-only and has no wgpu, so do not
        port the pass into it. Instead expose from `igv-render-wgpu` a `apply_final_shader(&Image, src, time) -> Image`
        (upload the RTX RGBA8 image as a texture, run `FinalShaderGpu` with `srgb_out` and `opaque` set as for an
        8-bit target, read back) and call it from the code that dispatches `raytracing: true` renders when
        `options.final_shader` is set. The input is already display-referred, as the pass expects. Needs a wgpu device
        in that path (the CLI and app already have one); skip with a warning where there is none.
- [x] Flaky test: `deterministic_runs_are_bit_identical` ("fresh renderer differs", `igv-render-rtx/tests/rtx.rs:75`).
        Not an uninitialised buffer (poisoning every buffer with 0xCD changed nothing) and not the adaptive batch size
        (the image is identical for batch sizes 1, 2 and the default). With parallel test threads, 8 of 50 full-suite runs
        failed (5 driver segfaults, 1 image mismatch, 2 others); with one test thread, 0 of 20 did, so `.cargo/config.toml`
        was worked around with `RUST_TEST_THREADS=1`. Fixed: `DevShared::shared()` (vkctx.rs) creates the Vulkan instance
        and device once per process and holds it for the process lifetime; `RtxRenderer::new()` reuses it and each
        renderer keeps its own pipelines, buffers and acceleration structures. 0 of 50 parallel runs of the rtx test
        exe failed, so the workaround is removed. Caveat: renderers now share one queue and command pool, so
        concurrent use of several renderers in one process needs external synchronisation (the tests serialise).
- [ ] Denoisers: Intel OIDN as an optional feature (check licence and redistribution), then OptiX and DLSS-RR as
      separately shipped options.
- [ ] Confirm the hybrid ray-query shadows and AO on the raster path, or drop them from scope.

### M8: scientific visualisation (phase 6)

- [x] Cell colouring (`-c`), the point/cell cycle (C), array cycling (S), component `-2` direct values, and
      `print_coloring_info`.
- [ ] dragon.vtu (dE 7.1): colour by the Normals array, as F3D does. Blocked on the converter, whose VTK XML reader turns `Normals` into the normal attribute.
- [~] Volume rendering (`-v`, `-i`, opacity map and file, V and I): GPU ray marching, with the same transfer
      functions on RTX.
  - [x] Unstructured volumes (the tetrahedra of `Scene::volumes`, no converter change): `igv_scene::volume_render`
        resamples the colouring array (component or magnitude; cell data constant per tetrahedron) onto a regular
        grid over the volumes' bounds (`volume_resolution` nodes along the longest side, default 192, 8 to 512) by
        rasterising each tetrahedron with barycentric weights into z slabs on scoped threads; nodes outside every
        tetrahedron are empty. About 1M tets to 256^3 in 0.17 s optimised. The wgpu backend uploads it as an
        `Rg16Float` 3D texture (value times coverage, coverage) cached on the volumes' content, array, component
        and resolution (camera, range and transfer function edits do not resample; a new snapshot does), and ray
        marches it front to back in a fullscreen pass (`shaders/volume.wgsl`) at half the node spacing with early
        termination, stopping at the opaque depth. Colour comes from the colormap LUT over the colouring range
        (fixed, union and per-snapshot modes apply; the volume's range joins the automatic and union ranges),
        opacity from F3D's opacity map (`--volume-opacity-map`, `--volume-opacity-file`, inverted by `-i`) with
        step-length correction. With translucent meshes the volume joins the weighted blended OIT as one layer.
        `-v` forces colouring (first array), V runs `toggle_volume_rendering`, I toggles `volume_inverse` (the
        info panel moved to Shift + I). Golden `cfd_volume`, `cfd_volume_inverse`.
  - [x] Image volumes (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`, multi-frame `.dcm`, `.nc`/`.cdf`/`.ncdf`, `.vtkhdf`, `.vdb`): `igv_scene::ImageVolume`
        (`Scene::image_volumes`) and native `igv-load` readers (`vti.rs`, `metaimage.rs`, `nrrd.rs`, `dicom.rs`, `netcdf.rs`, `vtkhdf.rs`, `vdb.rs`) skip
        tetrahedron resampling and upload regular 3D grids directly to the `Rg16Float` 3D texture (trilinearly
        downsampling only above `volume_resolution`, with `VDB.downsampling_factor` support for OpenVDB), while auto-hiding the 6-face outer `shell_mesh` under `-v`. Stdin
        piping (`igv -`) sniffs `.nrrd`, `.vti`, `.vtr`, `.vts`, `.mha`, `.dcm`, `.mdl`, `.las`, `.nc`, `.ifc`, `.abc`, `.slpk`, `.vtkhdf`, and `.vdb`.
  - [ ] RTX: volumes are not drawn there (F3D also gives ray tracing precedence over volume rendering); the frame
        notes it and the backend logs it once.
  - [ ] Differences from F3D: unstructured surfaces stay drawn with `-v` (while regular image-volume outer shells hide
        automatically), so derived slices and streamlines combine with the volume and an unstructured boundary must be
        hidden to look inside; the opacity unit distance defaults to a quarter of the volume diagonal
        (`volume_unit_distance`; VTK uses one world unit) and opacity is capped at 0.9999 per unit distance; no shading
        or gradient opacity; direct scalars fall back to the magnitude. Window mode offloads CPU volume resampling and
        `Rg16Float` texel packing to a background worker thread (`WgpuRenderer::pending_volume_resample` /
        `install_volume_grid`, `AppEvent::Volume`) so large volumes never stall the interactive UI.
- [x] Normal glyphs (`--normal-glyphs`, `--normal-glyphs-scale`): the CLI adds them once after loading, through the `glyphs` command with `normals`. Not a live render toggle.
- [ ] CFD post-processing, with the feature list taken from stokes-cfd (github.com/dhanninacs/stokes-cfd) as a spec
      and visual reference only. Its code is PolyForm Noncommercial and must not be copied or ported into igv
      (MIT OR Apache-2.0). Each item is a pass over the scalar and vector arrays igv already loads, scriptable as a
      command, with results as ordinary scene meshes so colouring, export and the agent tools apply:
  - [x] slices (planes through the volume, coloured by a field) and clips (half-space cut of the model):
        `igv_scene::volume` (`VolumeMesh` of tets on `Scene::volumes`, `slice_volume`, `clip_volume`, `slice_mesh`,
        `clip_mesh`) and the `slice` and `clip` commands for surfaces and volumes;
  - [x] iso-surfaces of a point field (marching tetrahedra over the cells): `iso_surface` function and command.
        Multi-level contours: `contours` (several iso-surfaces in one mesh) and `contour_lines` (iso-lines on a
        surface mesh), levels explicit or `count` evenly spaced inside the range, a `level` array for colouring, and
        one `contour` command for both (a volume gives surfaces, a mesh gives lines; `iso_surface` stays the
        single-level volume command);
  - [x] retain VTK volume cells and arrays through the converter's validated grid reader. IGV fills
        `Scene::volumes` alongside the boundary surface and copies each cell tuple to its tetrahedra.
  - [x] VTK render goldens for slice, clip and iso-surface: `vtk_slice`, `vtk_clip`, `vtk_iso_surface` and
        `vtk_contours` in `igv-regress`, on a procedural legacy VTK hexahedral cube with a gyroid field
        (`models::write_gyroid_volume`).
  - [x] vector glyphs (arrows scaled and coloured by a vector field): `igv_scene::glyphs` (`glyphs_mesh`, `glyphs_volume`, `glyphs_normals`) and the `glyphs` command;
  - [x] streamlines from seed points, lines, discs, rectangles, magnitude, or inlet/named boundary patches, integrated
        through the cells (RK4), coloured by a field: `igv_scene::streamlines` (`streamlines`, `Seeds` for points,
        line, disc, rectangle, inward-face inlet, magnitude, and `patch_seeds` for named VTM/OpenFOAM boundary surface
        patches via `seeds.type = "patch"` or `seeds.patch` on `"inlet"`; line segments or tubes; forward, backward or
        both; `follow_walls: true` projects onto blocking boundary faces and concave two-wall creases to slide along
        walls until an outlet or near-zero tangential speed). Point location walks tet adjacency with an O(1) CSR 3D
        uniform spatial grid (`TetGrid`) fallback shared by `streamlines`, `field_lines`, `pathlines`, and
        `line_plot_volume`;
  - [x] probes and line plots through `igv_scene::probe` and the `probe` and `line_plot` commands. Volume line plots
        (`>= 64` tets) use the `TetGrid` spatial index; surface triangles and connected line segments use exact closest-point queries;
  - [x] a field calculator: `igv_scene::calc` (`calculate_mesh`, `calculate_volume`; a hand-written parser and
        evaluator for numbers, quoted or bare array names, `U.x` and `U[0]`, coordinates, `+ - * / ^`, unary minus and
        `sqrt abs min max sin cos tan exp log pow mag dot cross vec`, plus the volume-only vector calculus
        `grad div curl Q lambda2 helicity`; scalar or 3-vector results; point and cell data mixed only with an explicit
        location, with averaging between them; errors carry the position) and the `calculate` command (recorded in the
        history);
  - [x] a per-patch report: `igv_scene::report` (`patch_report`, `mean_difference`) and the `report` command (data only).
        Each surface mesh is a patch (a name covers every mesh of that name); area, centroid, area-weighted mean, min
        and max per field, flux of a vector field with the triangles as wound, and the difference of means between two
        patches. Point data is integrated exactly as linear per triangle. IGV uses VTM dataset names for boundary
        patches.
- [x] OpenFOAM exports from `foamToVTK` load as VTU or VTM. A VTM retains named boundary datasets. Use
      `-poly-decomp` for polyhedral cells.
- [x] SU2 ParaView exports load as VTU or VTM, with connected edges and point fields on 2D boundary patches.
- [x] ParaView `.series` manifests open as ordered snapshot groups and expose each snapshot's time.
- [x] FluidX3D binary VTK field snapshots load as a volume on a 3D lattice or a surface on a 2D lattice.
- [x] 4D (time-resolved 3D) visualisation. Ordered by dependency:
  - [x] Derived outputs follow time (`crates/igv-command/src/pipeline.rs`): CFD commands (`slice`, `clip`,
        `iso_surface`, `contour`, `glyphs`, `streamlines`, `field_lines`, `calculate`) join a filter pipeline kept on
        the session and re-run on every load that replaces the scene (snapshot step, file group, `open`, `reload`, playback). A
        filter that fails on a snapshot (missing field) is skipped with a warning in the load result's `filters`; the
        load succeeds. `list_filters`, `remove_filter` and `clear_filters` (they rebuild the current snapshot by
        reading its files again); `"persist": false` keeps a command out. Pipeline edits replay from the history.
        In the window the pipeline runs on the background file-load worker with the snapshot, so a step installs a
        filtered scene at once (instead of a separate `cfd_job` pass after the load). Appending a file with a
        pipeline reads the whole group again so the filters see every file. One colour range across time steps:
        `coloring_range` (per snapshot, fixed, union; `scan` loads every snapshot with the pipeline) and
        `--coloring-range-mode`. Not done: editing a filter's params in place (remove and add again); `scan` runs on
        the event loop in the window; `pathlines` output (not a filter, since it spans the series) is dropped by the
        next snapshot step instead of being kept as static content.
  - [x] Time playback over snapshot groups (`crates/igv-command/src/playback.rs`, `crates/igv-app/src/playback.rs`):
        play, pause, step, loop and speed, keyed to solver time (each snapshot shows until the next one starts; the
        last lasts the mean interval), with the `--frame-rate` fallback for groups without times. Commands
        `animation_status`, `set_animation`, `toggle_animation`, `toggle_animation_backward`, `seek_time`,
        `jump_to_frame`, `advance_animation`; flags `--animation-autoplay`, `--animation-speed-factor`,
        `--animation-time`, `--frame-rate`; Space and Ctrl + Shift + Space. The window prefetches the next snapshot
        on a worker thread, holds the clock rather than skipping a snapshot when a load is slow, and drops loads
        prepared before the user stepped or edited the pipeline (`Session::load_epoch`). The status overlay and title
        show the solver time. W (cycle animations) does not apply to snapshot groups.
  - [x] Unsteady particle tracing across snapshots: `igv_scene::pathlines` and the `pathlines` command. Modes:
        pathline (one particle per seed from `start_time`), streakline (a release from every seed each
        `release_interval`, joined by release time at `end_time`) and timeline (the seeds released together and
        joined at each of `times`; a rect gives one curve per row). Seeds are those of streamlines, magnitude
        seeds included (placed on the snapshot at `start_time`). The field is linear in time between the two
        bracketing snapshots and barycentric in space; RK4 in space and time with the streamline step (a fraction
        of the cell over the larger snapshot speed, capped by the gradient time scale) that also lands on every
        snapshot time, release and timeline time. The integrator reads snapshots from an iterator and holds two at
        a time; the command loads only the snapshots around `[start_time, end_time]` through the loader, in time
        order, and also runs in the background through `cfd_job`. Every snapshot must be on the same mesh (an
        error otherwise). Output is one line or tube mesh with the arrays interpolated in space and time,
        `<field> magnitude`, `particle time`, `release time` and `particle`. A cell-data vector (used when the first
        snapshot has no point array of that name) is averaged to the points in every snapshot, once per source cell
        as for `field_lines`, carried on the curves under its name and reported (`averaged_from_cells`, `note`).
        Not done: moving or changing meshes, a timeline surface for 2D seed sets. Render golden: `cfd_pathlines`
        (see Render goldens).
  - [x] Field lines: `igv_scene::field_lines` and the `field_lines` command, a thin layer over the streamlines
        integrator (RK4, arc-length step). Both directions by default; closed-loop detection (a line that returns
        within a tolerance of its seed after a minimum arc length ends on the seed with stop reason `closed`, and the
        backward part is skipped; tolerance defaults to half the seed cell's size, minimum length to four times that);
        a cell-data vector averaged to the points once per source cell, reported in `note`; `{type: magnitude, count,
        seed}` seeds (also accepted by `streamlines`) with probability proportional to |F| times the cell volume,
        deterministic per seed through an inline SplitMix64. Lines carry `<field> magnitude`, `arc length`,
        `integration time` and `streamline`. Render golden: `cfd_field_lines` (see Render goldens).
  - [x] Derived vector-calculus fields in the calculator: `grad(s)`, `div`, `curl` (vorticity), `Q` criterion,
        `lambda2` (closed-form symmetric 3x3 eigenvalues, robust to repeated roots) and `helicity`, from the
        per-tetrahedron linear gradient (degenerate tetrahedra skipped) averaged to points once per source cell; `Q`,
        `lambda2` and `helicity` at points use the averaged gradient. No tensor value: `grad` of a vector is an error
        pointing to `grad(U.x)` and the dedicated functions. Volumes only: on surface meshes the derivative functions
        return a "needs a volume" error (a tangential surface gradient is not implemented). Vortex identification is
        iso-surfaces of `Q` or `lambda2`, using the existing contour command.
  - [x] Vector-field display. Glyphs on any mesh, slices included (CFD commands take `mesh` as an index or a name,
        the last mesh of that name); subsets: `stride` (every Nth point or cell by index), then `count` + `seed` (a
        uniform random sample, partial Fisher-Yates on the shared SplitMix64) or the old even `max_count` cap; the
        automatic arrow size is over every site, so subsets keep the full set's sizes. Animated flow: render options
        `flow_animation`, `flow_array` (a name or a preference list; default `integration time`, `particle time`,
        `arc length`, resolved per line mesh), `flow_speed`, `flow_spacing` (default 1/30 of the scene diagonal in
        arc length, converted to each mesh's parameter units with its mean d(param)/d(arc length), so lines that loop
        many times still get short dashes; a twentieth of the parameter range when that rate is unknown),
        `flow_dash`, `flow_time`; the parameter goes to a bind group of the lines pipeline and the line shader draws
        dashes moving towards increasing values (head bright, tail dim), phase
        `fract(flow_time * flow_speed)` from the frame uniform; the window advances `flow_time` and redraws
        continuously only while it is on; headless renders use `--flow-time` (golden: two phases differ, a period
        repeats, off matches plain lines). LIC: the `lic` command (pipeline and background job) rasterises a planar
        mesh in its plane, convolves seeded white noise along the projected field in both directions (Hann window,
        `kernel_length` px, RK2 half-pixel steps), contrast-stretches, and adds a copy of the mesh with plane UVs and an
        unlit material whose base colour texture is the LIC image, hiding the source; `PbrMaterial.modulate_scalars`
        multiplies scalar colouring by the texture (wgpu only). Tests: rotation field streaks (autocorrelation along
        the flow > 0.6, across < 0.25), uniform field, determinism, pipeline re-run. Not done: dashes on tube
        meshes (lines only), particles (dashes only), LIC on curved surfaces (planar meshes only; non-planar is an
        error), LIC or flow in the RTX backend and LIC animation (phase-shifted kernels).
  - [x] Render goldens (wgpu, `crates/igv-regress`, 320 x 200, RASTER thresholds, top-down camera with the slab's
        boundary surface hidden). Fixtures are procedural (`models.rs`), not the cavity case: ASCII legacy VTK
        unstructured grids of 20 x 20 x 2 hexahedra over [-1, 1]^2 x [0, 0.3]; a `.series` of three snapshots
        (t = 0, 1, 2) of a Lamb-Oseen vortex (circulation 2 (1 + t / 2), core 0.35) whose centre drifts with a uniform
        (0.3, 0.05) flow, with `U` and a pressure-like `p`; and one static file of two parallel smoothed wires, `B`.
        Cases: `cfd_pathlines` (line seeds, by `particle time`), `cfd_field_lines` (closed loops around each wire and
        around both), `cfd_playback_t0` / `cfd_playback_t2` (a `calculate` of curl(U).z then a named slice, union
        colouring range with `scan`, `seek_time`; the frames differ, the scalar bar and its labels are the same pixel
        for pixel and the setup checks the range does not change on seeking), `cfd_glyphs_slice` (`count` + `seed`
        on the named slice), `cfd_flow_dashes` (streamlines with `flow_animation` at a fixed `flow_time`,
        `flow_spacing` set) and `cfd_lic` (LIC on the slice, modulated by |U|). `IGV_REGRESS_ONLY` runs or blesses a
        subset by name prefix; the suite now clears the filter pipeline and the union range between cases. No RTX
        CFD cases: flow dashes and LIC are wgpu only. Not done: goldens of a real cavity series (needs the OpenFOAM
        import below), streaklines, timelines and tubes.
- [ ] Native OpenFOAM case import (polyMesh and time directories) in the converter and render goldens for a cavity.
- [x] Rendering precedence: ray tracing over volume over point sprites (RTX skips volumes; active `--volume` suppresses `--point-sprites` in `igv-render-wgpu` and records it in `FrameMeta`).
- [x] Physicality field status: non-certified fields (`field.<name>.status != "certified"`) are hatched and dimmed in `igv-render-wgpu` (`FLAG_SCALAR_UNCERTIFIED`) and noted in `FrameMeta`.

### M9: Physicality integration (phase 7)

- [x] Share the wgpu device with physicality-gui so the GUI can embed the viewer (`PhysicalityRenderer::from_wgpu_device`, `render_to_wgpu_view`, `render_igv_to_wgpu_view`).
- [x] Forward Physicality's `viz.*` agent tools to `igv-command`, so one schema serves both (`igv_physicality::VizToolBridge`).
- [x] Draw caveat banners and findings at their geometric locations, not only in metadata (`Scene::annotations`, `Scene::banners`, `add_findings_to_scene`, `stamp_scene_overlays`, and egui overlays in `igv-app`).
- [x] Interchange: VTU and glTF exported by `physicality-viz-core` open in igv with their provenance visible (`igv-load/src/physicality.rs` + `interchange_vtu_and_gltf_preserve_physicality_provenance` test).

### M10: format breadth (phase 8, done in the converter)

For each new converter reader, igv adds the extension, any orientation fixes, a load test and a `vs_f3d` row.

- [x] Images as scenes or backgrounds: PNG, JPEG, BMP, TGA, HDR, WebP, EXR, TIFF (`igv-load/src/img.rs` loads all 8 as
      unlit aspect-correct textured quads with alpha blending and HDR/EXR tone compression, wired into `--list-readers`,
      `--force-reader`, stdin sniffing, and the native file dialog; `.hdr`/`.exr` and Shift+Drop set HDRI backgrounds).
- [x] VTK / Scientific: all 6 VTK XML formats (`.vtp`/`.vtu` via converter; `.vti`, `.vtr`, `.vts` with zlib/LZMA + `.vtm` via `igv-load`), NetCDF-3 (`.nc`/`.cdf`/`.ncdf`), EXODUS II (`.e`/`.ex2`/`.exo`/`.g`), VTKHDF (`.vtkhdf`), and OpenVDB (`.vdb` volumes & `PointDataGrid`) all done.
- [x] Medical: DICOM (`.dcm`, uncompressed 8/16-bit 2D/3D), NRRD (`.nrrd`/`.nhdr`, raw/ascii/gzip), and MetaImage (`.mhd`/`.mha`, raw/ascii/zlib) all done natively in `igv-load`.
- [~] Meshes and scenes: QuakeMDL (`.mdl`), CityGML (`.gml`), VRML 2.0 (`.wrl`/`.vrml`), DirectX (`.x` with `SkinWeights` + `AnimationSet`), and Alembic Ogawa (`.abc` with `IXform`/`IPolyMesh`/`ICurves`/`ICamera` + animations) done natively in `igv-load`; Draco `.drc` and Draco-compressed glTF via `draco-core`).
- [x] CAD and BIM: IFC2x3/IFC4 (`.ifc`) and OCCT XBF (`.xbf`, `igv-load/src/xbf.rs`) done natively in `igv-load`. XCAF colours: every OCCT-family part carries F3D's per-cell `Colors` array, and `xcaf-colors.xbf` and
      `xcaf-colors.stp` match F3D, edges included (igc 0.2.0).
- [x] Point clouds: all 9 F3D PDAL formats done (`.pcd` via converter; `.pts`, `.ptx`, `.las`, `.bpf`, `.bin` TerraScan, `.csd`, `.qi`, `.sbet`, and `.slpk` Esri I3S/LEPCC natively in `igv-load`; `.laz` and COPC through the `laz` crate, decompressed chunk-parallel).
- [ ] Other: OpenVDB and Esri SLPK.
- [x] Reader options (`set_reader_option`, `-D Reader.option=value`): wired through `RenderOptions.reader_options`, F3D scripts, and `Loader::load_with_options`, applying `OCCT.linear_deflection`, `OCCT.angular_deflection`, `OCCT.relative_deflection`, `OCCT.read_wire`, `QuakeMDL.skin_index`, `IGV.surface_samples`, `IGV.curve_samples`, and `STL.weld` in `igv-load`.
- [ ] Re-check the Rhino, PVZ, FCStd and ACIS loaders against real-world files once samples exist (M3).

### M11: distribution (phase 9)

- [~] Build and test on Linux and macOS. Linux done (2026-12-15): CI runs the tests and goldens on Ubuntu with lavapipe,
      the window runs under WSLg, and `package.ps1` makes a `.tar.gz`. A release binary for older distributions needs
      a build on an older glibc (Debian 13 gives 2.39). macOS is unverified.
- [ ] One binary per platform. Ship RTX and the denoisers as optional components.
- [ ] Thumbnailers and shell integration: Windows shell extension, freedesktop thumbnailer, macOS Quick Look, and
      F3D's `thumbnail.d` configs.
- [ ] A WebAssembly and WebGPU build of the raster viewer.
- [x] A library API for embedding, a C ABI and Python bindings, following the converter's FFI approach (`crates/igv-ffi`:
      `igv_ffi` `cdylib`/`staticlib`/`rlib`, single JSON-RPC/bare-call door `igv_call` + `igv_describe` + direct binary
      `igv_render_png`, every `extern "C"` entry point wrapped in `catch_unwind` so no panic crosses the ABI, C header
      `include/igv.h`, C example `examples/abi_smoke.c`, and zero-dependency Python `ctypes` bindings `python/igv.py`
      verified live on both `wgpu` and `rtx` backends).
- [ ] Release packaging and versioning. Decide whether to publish to crates.io, as the igm crates were.

### M12: spatial capture, reconstruction and robotics (beyond F3D)

Requested 2026-12-15: LiDAR, Gaussian splats, NeRF, SLAM/VIO geometry, time series, animation and kinematics. igv
already reads LAS and the other PDAL formats, PTS/PTX, PCD, SLPK, 3DGS `.ply`, `.splat` and `.spz`, glTF/Alembic/`.x`
animation, and file series. Time-stamped data goes onto the existing timeline: poses become transform tracks
(`igv-scene/src/animation.rs`), per-frame clouds and splats become file-series snapshots, and robot joints become nodes
in the transform hierarchy. All readers are native Rust in `igv-load`, each with fixtures, a load test and fuzz cases.

- [ ] **LiDAR.** `.laz` and COPC done (pure-Rust `laz` crate, chunk-parallel). KITTI and nuScenes Velodyne `.bin` done (`capture.rs`).
      E57 done (`e57.rs`, pure-Rust `e57` crate behind the `e57` feature; one cloud per scan, posed; panorama images and
      per-point timestamps are not read). LAS/LAZ GPS time is the `GpsTime` scalar, in seconds since the first return.
      `--point-history` plays clouds with a time per point (`igv-scene/src/timed.rs`: points sorted by time and cut into
      sweeps of about 0.1 s, only when the option is given).
**Priority from 2026-12-24:** once igv is ahead of F3D, Gaussian splats, NeRF and time series come first. The yardstick
is [SplatWalk](https://github.com/willeastcott/splat-walk) (PlayCanvas, WebGPU): igv should be faster both at creating
such a scene and at playing it. Its scene (5.0M splats, SH degree 3, 76 MB of chunked SOG, CC BY 4.0) is the benchmark.

- [ ] **Walkable splat scenes.** Run: chunked SOG (`lod-meta.json`) is read, and off-screen splats are left out of
      the sort's visible set. `IGV_TIMING=1` prints GPU
      timestamps per stage. RTX 3090 Ti, the SplatWalk scene looking down the passage, best of 60 frames: sort 2.2 ms;
      draw 4.6 ms at 1080p, 13.2 ms at 2160p (5.05 and 13.7 before the slices below). PlayCanvas 2.25, the engine SplatWalk uses, on the same view: 7.1 and
      14 ms from submit to done, 4.5 and 11.7 ms by its own profiler. So roughly level at 1080p, a little behind at
      2160p. Tried without gain: smaller quads for faint splats, a 3-pass sort on 24-bit keys. Not worth doing:
      projecting each splat once in a compute pass (a shader that does no projection only takes draw from 3.6 to
      2.9 ms at 270p; SH costs nothing measurable). Splats are drawn 128 to an instance, in eight
      slices from near to far; between slices, pixels and tiles that are 99% covered are closed. A looser limit gains
      nothing: at 2160p the time goes to blending splats that do show. Blending everything front to back needs half
      floats (eight bits come out two levels dark), which blend at half speed and lost the gain; each slice blends in
      eight bits and is laid under a half-float total instead. After the first pass
      only visible splats are sorted: no change down the passage, half the time (0.8 to 0.9 ms) facing a wall or the
      other way. Octagons instead of squares for near splats gain 1 to 2% and change pixels: dropped. Levels of detail
      would not help at 2160p: in this view splats under 2 px are 71% of the splats and 3% of the area drawn; the 6%
      over 8 px are 89%. They could still save vertex work and sorting at 1080p. Splats in ray-traced reflections still blend in linear light. Create: `--output=scene.sog` is done
      (`sog_write.rs`, `webp_write.rs`). The scene as a 1.2 GB `.ply` to SOG, 24 threads shared with other work: igv
      15.5 s on the CPU, 69.4 MB, 38.5 dB against the `.ply` rendered; `splat-transform` 3.13 77 s with the RTX 3090 Ti,
      68.4 MB, 37.0 dB. Most of the time left is the palette search, bound by memory. Still to do: chunked output
      (`lod-meta.json`) and levels of detail. Play: a camera path on the timeline, motion blur and rolling
      shutter, export to video frames.
- [x] **Camera walks.** `igv-scene/src/walk.rs` turns a JSON route into an animated camera, so seeking, playing and
      `{frame}` export are the ordinary ones; `igv-command/src/shutter.rs` averages renders over exposure and readout.
      SplatWalk reprojects one render with a hand-made depth proxy; igv renders every picture. The SplatWalk scene at
      1080p, RTX 3090 Ti, load included: 58 frames in 4.7 s, or 12 frames of 16 pictures each in 6.5 s.
- [ ] **SplatWalk's interactive effects.** Done: its burn (`splat_burn.wgsl`, own code and timing; the lines of
      `splat.wgsl` marked `//#burn` count only in the pipeline used while something burns, so other frames pay nothing).
      Motion blur, rolling shutter and the lens (`lens.wgsl`, `--phone-camera`): one picture, reprojected with the
      distances of the splats themselves. In a fast turn it is 38.3 dB from 32 averaged pictures (the sharp picture:
      18.1 dB). On the 5.0M-splat scene at 1080p the window keeps the display's 60 fps, also with the phone look. Drawing
      the splats takes at most 1.3 times as long early in a burn (median 12.9 vs 10.0 ms) and less than usual later. Not done: sound; motion of objects, of parallel cameras and in the RTX backend.
- [ ] **Gaussian splats.** `.ksplat`, PlayCanvas compressed `.ply` and SOG, and glTF `KHR_gaussian_splatting` done
      (`splat_formats.rs`; linear-light glTF splats keep only their base colour, SOG's fourth SH band is dropped).
      Splat sequences (4D captures) play and export through file series: `igv-command/src/read_ahead.rs` reads ahead,
      and the renderer keeps frames on the GPU. 
      `--output=x/lod-meta.json` writes chunked SOG with five levels (`splat_lod.rs`). At three places of the SplatWalk
      scene, two views each, a half of the splats is 34.9 dB from all of them and an eighth 28.0 dB; splat-transform's
      `--decimate` gets 33.4 and 28.0. All 5.0M splats take 86 s, against 31 s for one `.sog` (busy CPU).
      PlayCanvas 2.25 (WebGL 2, headless Chrome) streams the result without errors: at its default budget it draws
      0.9M to 1.0M splats, 33.4 dB from the single `.sog` over the same six views, and 40.1 dB at the finest level. SPZ-compressed
      glTF splats wait for the extension (`KHR_gaussian_splatting_compression_spz_2`, glTF PR 2531): it is an open
      draft whose axes and SPZ versions are not settled, so igv refuses such files by name rather than guess.
- [x] **SLAM and VIO.** Done (`capture.rs`; ROS recordings in `ros.rs`, behind the `ros` feature: MCAP, ROS 2 `.db3` (`sqlite.rs`, a small reader of our own; the parts of a split recording open one by one) and ROS 1 bags; sweeps form one thinned map, or play one by one with `--point-history`: `PointData::sweeps` gives each a range of points, so a frame only changes what is drawn). Trajectories (TUM, KITTI odometry poses, EuRoC/ASL ground-truth CSV) as a polyline coloured by
      time plus an animated pose (axes or camera frustum) on the timeline; COLMAP sparse models (`cameras`, `images`,
      `points3D`, binary and text) as camera frusta and a coloured cloud; g2o pose graphs (SE2/SE3 vertices, edges and
      loop closures); ROS 2 MCAP and ROS 1 bags for poses, odometry, TF and `PointCloud2`, timestamps driving playback.
- [ ] **Kinematics.** Done for URDF with CSV joint logs (`urdf.rs`). URDF robots (links, joints, limits, visual meshes through the existing loaders, materials) with
      joint states over time (CSV, or a ROS recording's `JointState` and TF, with the robot from its `robot_description` or a URDF beside it) driving the joints; MJCF later.
- [x] **NeRF.** Done. Camera rigs from `transforms.json` (instant-ngp and nerfstudio) as frusta with image thumbnails, and
      instant-ngp `.ingp` snapshots (`igv-load/src/ingp.rs`), rendered by a fragment shader that evaluates the hash grid
      and networks along each ray (`igv-render-wgpu/src/field.rs`). A 13-million-parameter scene at 1080p takes about
      0.65 s a frame on an RTX 3090 Ti, so the window draws at a lower resolution while the view moves. Not covered: the
      path tracer, SDF snapshots, and PyTorch checkpoints (nerfstudio), whose splat, point-cloud and mesh exports
      already load.

## 6. 1.0 acceptance criteria

- [ ] The workspace builds from a clean clone with the converter and Physicality at their documented relative paths.
- [ ] CI is green: fmt, clippy `-D warnings`, tests, deny, and wgpu goldens on a software adapter.
- [x] Every user-visible feature is reachable through a typed command and is tested through `igv-agent` (`every_command_spec_has_valid_mcp_tool_schema` validates all command schemas in `tools/list`, and `end_to_end_agent_workflow_covers_scene_camera_options_cfd_and_render` exercises scene, camera, options, CFD, script/history, and inline PNG rendering over JSON-RPC).
- [x] Every snapshot carries its backend, sample count, denoise flag and approximations.
- [ ] Every budget in section 4 is met, or a written exception is recorded here.
- [ ] Mean dE against F3D is at most 3 on every `vs_f3d` model, or the difference is documented as intentional.
- [x] No Vulkan validation errors on the RTX path. No panic crosses the C ABI (`crates/igv-ffi` wraps all 9 `extern "C"` entry points in `catch_unwind`). Every loader path igv exposes is fuzzed (`crates/igv-load/src/fuzz_tests.rs` runs deterministic hostile/mutation tests across binary STL, FluidX3D VTK, VTM manifests, Physicality provenance, all 8 image loaders with pre-decode `image::Limits`, and `ConverterLoader` dispatch).
- [x] `docs/F3D_PARITY.md` is current, and the README states the parity percentage.

## 7. Constraints, decisions and risks

### Working rules on this machine

- **Converter ownership.** The converter is owned by a separate session, which is porting cadmpeg, zip, XML and
  inflate in-house (converter `docs/PORTING.md`). Don't edit it. Send it requests, and check with it before
  blaming igv for a build break, since igv uses it as a path dependency.
- **Builds.** Use `-j 2`, test one crate at a time, and remember the E:/C: space situation (M0). Several Claude
  sessions share the RAM and the package cache. If cargo blocks on the package-cache lock, use a private
  `CARGO_HOME` with `--offline`.
- **Formatting.** `cargo fmt --all` fails on Windows (os error 206), so run it per package. Clippy is on toolchain
  1.99, which has newer lints.
- **Goldens.** Re-bless one golden by copying its `.actual.png`. Never use `IGV_BLESS=1` across the suite.
- **Texture V.** igv flips texture V for OBJ, DAE, 3DS, FBX and USD. The converter keeps V as authored. The
  converter's colours are linear, so igv must not decode them again.
- **Lean build.** `--no-default-features --features window,rtx` (about 17 MB). The full build adds `native-cad`
  (cadmpeg, about 142 MB, roughly 15 minutes to build). rustc has crashed under LTO on cadmpeg.

### Open decisions for the user

1. Make the initial commit and create the GitHub repository (M2).
2. Does "port, don't import", which the user set for the converter on 2026-11-18, also apply to igv? igv depends on
   wgpu, egui, winit, naga, ash, image, glam and others. Porting those is a different scale of project.
3. Should the cold-start and small-model memory budgets stay at 0.5x and 0.6x? They may be unreachable with a
   wgpu+egui stack against F3D's already-small start-up.
4. Build-drive policy (M0).

### Risks

| Risk | Mitigation |
|---|---|
| The converter is mid-port, so its API and outputs shift under igv | Pin to converter commits once both repositories are on GitHub; re-run `vs_f3d` after each converter merge |
| Hosted CI cannot run GPU or RTX tests | Software-adapter goldens in CI; RTX tests stay local with recorded results |
| Rendering match with F3D is subjective | Per-test dE thresholds; intentional differences documented |
| Footprint creep (egui, denoisers, shaders) | Size budget gate; heavy parts behind features |
| Uncommitted work is lost to disk or agent accidents (a subagent emptied `igv-load/src/lib.rs` once already) | Commit early (M2); agents work in worktrees |
| NVIDIA SDK licensing (OptiX, DLSS) | OIDN by default; NVIDIA components optional and shipped separately |

## 8. History

- **2026-11-16 to 11-19.** The project was built in session `d8e6a39f` under `modeling/visualization/` (transcript:
  `~/.claude/projects/C--Users-adamm-dev-nervosys-modeling-visualization-IronGeometryVisualizer/`). It worked through
  these steps:
  - the plan;
  - the 10-crate implementation, using Sonnet and Haiku subagents;
  - unlit materials, splats, goldens and CI;
  - the converter formats (COLLADA, 3DS, FBX, VTK, IGES, ACIS, USD, BREP, FCStd, PVZ and 3DM);
  - config files and piping;
  - colour maps and the final shader.

  The session ended at the weekly usage limit while it was waiting for the converter's CAD samples.
- **2026-11-19.** The repository moved to `modeling/geometry/`, and this plan was rewritten from the recovered
  transcript and the code.
