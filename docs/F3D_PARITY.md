# F3D parity inventory

Phase 0 deliverable from `PLAN.md` ("Inventory F3D behaviour"). F3D is the behavioural oracle; this file lists what it
does and where IronGeometryVisualizer (igv) stands against it.

Sources (read-only):

- F3D user docs: `reference/f3d/doc/user/` (02 formats, 03 options, 04 interactions, 05 animations, 06 configuration file, 07 commands, 09 colour maps, 10 final shader).
- igv: `crates/igv-scene/src/options.rs` (`RenderOptions`), `crates/igv-command/src/lib.rs` (`specs()` and `Session::dispatch`).
- Converter formats: `../IronGeometryConverter/crates/igc-formats/src/format.rs` (`Format` enum).

## Conventions

- **mapped**: a `RenderOptions` field or igv command exists and does the F3D option's job. Where the mapping is only partial (for example, F3D has more values than igv accepts), the row is `todo` and the igv column names the partial field.
- **todo**: no equivalent yet, or only partial coverage.
- **Interactions**: "mapped" means an igv command performs the action. The key and mouse bindings are in `crates/igv-app/src/input.rs` (Phase 5: done in code, not yet exercised by hand). A key is `mapped` only when it does the same job as the F3D key. A key bound to a different job stays `todo`, and the igv column says what it does.
- **Commands**: "mapped" means an igv command performs the same action, even when the name or arguments differ.
- **Plan phase** uses `PLAN.md` phases 1 to 9. `n/a` marks F3D features that do not apply by design (see notes).
- **Formats**: "yes" only when a matching `Format` variant exists. Supported formats are phase 1 (already loadable). Everything else is phase 8, as requested.

## Summary

| Area | Total rows | Mapped | Partial | Todo |
|---|---:|---:|---:|---:|
| 1. Options (`03-OPTIONS.md`) | 130 | 125 | 1 | 4 |
| 2. Interactions (`04-INTERACTIONS.md`) | 76 | 76 | 0 | 0 |
| 3. Commands (`07-COMMANDS.md`) | 47 | 47 | 0 | 0 |
| 4. Formats (`02-SUPPORTED_FORMATS.md`) | 53 | 53 supported (`yes`: 21 converter + 32 via `igv-load`) | — | 0 not supported (`no`) |
| 5. Other features (requested: animations, config file, colour maps, final shader) | 24 | 23 | 1 | 0 |
| 5b. Other features (additional, from docs 02, 03, 04, 07) | 11 | 11 | 0 | 0 |

Counts are the number of table rows in this file, verified by script after writing (`Mapped + Partial + Todo = Total rows`).

Of the 4 todo options, 3 are plugin options marked `n/a`.

## 1. Options

### Application options (`03-OPTIONS.md`: Application Options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `--input=<input file>` | string | `open` (path) | 1 | mapped |
| `--output=<png file>` | string | `--output` (`render` path with filename templates; `-` writes to stdout; `main.rs:31`, `output.rs`) | 1 | mapped |
| `--no-background` | bool, false | — | 1 | mapped |
| `-h`, `--help` | flag | clap built-in `-h` / `--help` (`main.rs:18`, no `disable_help_flag`) | 1 | mapped |
| `--version` | flag | `describe` (version) | 1 | mapped |
| `--list-readers` | flag | `describe` (formats) | 1 | mapped |
| `--force-reader=<reader>` | string | `--force-reader` (`scene.force_reader`, `RenderOptions.force_reader`): works for both file arguments (bypasses extension detection via `Loader::load_with_format`) and stdin (`-`) | 1 | mapped |
| `--list-bindings` | flag | — | 5 | mapped |
| `--list-rendering-backends` | flag | `describe` (backends) | 1 | mapped |
| `--config=<config file path/name/stem>` | string, `config` | `--config` (path, stem or `f3d`; `config.rs:438` `choose_source`) | 2 | mapped |
| `--no-config` | bool, false | `--no-config` (also drops igv's embedded per-format defaults; `config.rs:438`) | 2 | mapped |
| `--no-render` | bool, false | — | 1 | mapped |
| `--max-size=<size in MiB>` | int, -1 | — | 1 | mapped |
| `--watch` | bool, false | no flag. Window mode always polls loaded files' mtimes every 500 ms and reloads (`app.rs` `poll_files`, `WATCH_PERIOD`); `reload` is the manual form (igv has no off switch, so F3D's `--watch=false` default is not reproduced) | 1 | mapped |
| `--frame-rate=<fps>` | double, 30.0 | `--frame-rate` (`set_animation` `frame_rate`): playback ticks per second in the window and the frame duration of file groups without solver times; it does not pace watch or the UI | 5 | partial |
| `--load-plugins=<paths or names>` | string | — (no plugin system; readers live in IronGeometryConverter) | n/a | todo |
| `--plugins-path=<path>` | string | — | n/a | todo |
| `--scan-plugins` | flag | — | n/a | todo |
| `--screenshot-filename=<png file>` | string, `{app}/{model}_{n}.png` | `--screenshot-filename` (template; used by F12 and Ctrl+P via `userconf.rs` `screenshot_template`; default `%USERPROFILE%\Pictures\igv\{model}_{n}.png`) | 1 | mapped |
| `--rendering-backend=<auto/egl/osmesa/glx/wgl>` | string, `auto` | `render` `backend` (wgpu/rtx; different meaning) | 1 | todo |
| `-D`, `--define=<libf3d.option=value>` | repeatable | `set` (F3D libf3d names and igv keys; repeatable) | 2 | mapped |
| `-R`, `--reset=<libf3d.option>` | repeatable | `reset` (F3D libf3d names and igv keys; repeatable) | 2 | mapped |

### General options (`03-OPTIONS.md`: General Options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `--verbose=<debug/info/warning/error/quiet>` | string, `info` (implicit `debug`) | `--verbose` (`igv-command/src/verbose.rs`; log level, also Shift + V) | 1 | mapped |
| `--loading-progress` | bool, false | `--loading-progress` (`loader_progress`, window only) | 1 | mapped |
| `--animation-progress` | bool, false | `--animation-progress` (`ui.animation_progress`, `RenderOptions.animation_progress`): draws a bottom playback progress bar over snapshot/file groups and glTF/GLB document animations in the window | 5 | mapped |
| `--multi-file-mode=<single/all/dir>` | string, `single` | `--multi-file-mode` (`filegroups.rs`; unknown value warns and means `single`, as in F3D). `single` loads only the first file, so `igv a.stl b.stl -o x.png` now renders `a.stl` only (note 21) | 1 | mapped |
| `--multi-file-regex=<regex>` | string | `--multi-file-regex` (Rust `regex` syntax, not ECMAScript `std::regex`; same `*` key replacement; invalid regex warns and is ignored) | 1 | mapped |
| `--recursive-dir-add` | bool, false | `--recursive-dir-add` (directories add their regular files sorted by path; with the flag also their sub-directories) | 1 | mapped |
| `--remove-empty-file-groups` | bool, false | `--remove-empty-file-groups`. A group "is empty" when a file in it fails to load (igv has no empty-scene result for an unsupported file); it is removed and the next group loads | 1 | mapped |
| `--up=<direction>` | direction, `+Y` | `RenderOptions.up` | 1 | mapped |
| `-x`, `--axis` | bool, false | `RenderOptions.axes` | 1 | mapped |
| `--x-color` | color, `f3d_red` | `--x-color` (`RenderOptions.x_color`, `ui.x_color`; colours the X axis of the triad and, when any axis colour is set, the ground grid origin axis) | 1 | mapped |
| `--y-color` | color, `f3d_green` | `--y-color` (`RenderOptions.y_color`, `ui.y_color`; colours the Y axis of the triad and, when any axis colour is set, the ground grid origin axis) | 1 | mapped |
| `--z-color` | color, `f3d_blue` | `--z-color` (`RenderOptions.z_color`, `ui.z_color`; colours the Z axis of the triad and, when any axis colour is set, the ground grid origin axis) | 1 | mapped |
| `-g`, `--grid` | bool, false | `RenderOptions.grid` | 1 | mapped |
| `--grid-unit=<length>` | double, auto | `--grid-unit` (`grid_unit`) | 1 | mapped |
| `--grid-subdivisions=<count>` | int, 10 | `--grid-subdivisions` (`grid_subdivisions`, min 2) | 1 | mapped |
| `--grid-color=<color>` | color, `0,0,0` | `--grid-color` (`grid_color`; igv default contrasts with the background) | 1 | mapped |
| `--grid-reflection=<strength>` | double, 0 | `--grid-reflection` (`grid_reflection`, 0 to 1). Offscreen renders re-draw the model mirrored about the grid plane and blend it under the frame where no model covers; the window draws it too (same mirrored re-render, blended over the frame by one extra pass, only when the strength is above 0); mirrored surfaces are drawn double sided, shadows off in the mirror | 3 | mapped |
| `--grid-absolute` | bool, false | `--grid-absolute` (`grid_absolute`) | 1 | mapped |
| `--axes-grid` | bool, false | `--axes-grid` (`axes_grid`): five-division gridlines on the three back faces of the model's bounds, depth tested, with tick values and X/Y/Z axis names on silhouette edges at the gridline ends; the window draws the text with egui, offscreen frames with the built-in bitmap font, both from the same anchors and box placement (`--font-color`, `--font-scale`, `--backdrop-color`, `--backdrop-opacity`; see note 24) | 1 | mapped |
| `-e`, `--edges` | bool, false | `RenderOptions.edges` | 1 | mapped |
| `--armature` | bool, false | `--armature` (`RenderOptions.armature`, `render.armature.enable`, Shift + A): draws unoccluded white skeleton bone overlays on skinned glTF/GLB meshes in wgpu (RTX records an omission note in `FrameMeta.approximations`) | 3 | mapped |
| `--camera-index=<idx>` | int, auto | `RenderOptions.camera_index` (`Option<u32>`; CLI flag, config key, `scene.camera.index`, and `Scene::cameras` from glTF/GLB perspective & orthographic cameras, including animated camera nodes) | 3 | mapped |
| `-k`, `--interaction-style=<default/trackball/2d>` | string, `default` | `RenderOptions.interaction_style` (`InteractionStyle`; CLI `-k` / `--interaction-style`, config key `interaction-style`, `cycle_interactor_style`) | 5 | mapped |
| `--invert-zoom` | bool, false | `RenderOptions.invert_zoom` (`interactor.invert_zoom`; inverts the right-button drag, `input.rs` `PointerMode`) | 5 | mapped |
| `--animation-autoplay` | bool, false | `--animation-autoplay` (`set_animation` `playing`): plays snapshot series, file groups, and glTF/GLB document animation clips in the window | 5 | mapped |
| `--animation-indices=<idx1,idx2>` | vector of int, `0` | `--animation-indices` (`RenderOptions.animation_indices`, `scene.animation.indices`; default `0`, `-1` = all clips, `none` = off) | 5 | mapped |
| `--animation-speed-factor=<ratio>` | ratio, 1 | `--animation-speed-factor` (`set_animation` `speed`): timeline/animation seconds per second of wall time; negative plays backward | 5 | mapped |
| `--animation-time=<time>` | double | `--animation-time` (`seek_time`): evaluates snapshot series or glTF/GLB document animations at that time, clamped with a warning as F3D does | 5 | mapped |
| `--font-file=<font file>` | path | `--font-file` (`font_file`, window only) | 5 | mapped |
| `--font-scale=<ratio>` | ratio, 1.0 | `--font-scale` (`font_scale`, window text; also scales the offscreen scalar bar, axes grid and file name text) | 5 | mapped |
| `--font-color=<color>` | color, `0.957,0.957,0.957` | `--font-color` (`font_color`, window text; also the offscreen scalar bar, axes grid and file name text) | 5 | mapped |
| `--dpi-aware` | bool, false (Windows only) | `--dpi-aware` (`dpi_aware`, window only) | 5 | mapped |
| `--command-script=<command script>` | script file | `run_script` (F3D text format, mapped commands in section 3) | 2 | mapped |
| `--backdrop-color=<color>` | color, `f3d_black` | `--backdrop-color` (`backdrop_color`, window text; also behind the offscreen axes grid and file name text) | 5 | mapped |
| `--backdrop-opacity=<opacity>` | double, 0.9 | `--backdrop-opacity` (`backdrop_opacity`, window text; also the offscreen axes grid and file name text, which get a contrasting outline at 0) | 5 | mapped |

### Material options (`03-OPTIONS.md`: Material options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `--normal-glyphs` | bool, false | `RenderOptions.normal_glyphs`; CLI `--normal-glyphs` (config `normal-glyphs`; `set model.normal_glyphs.enable`). After loading, the CLI adds one arrow-glyph mesh per loaded mesh along its vertex normals (the `glyphs` command with `normals: true`). It is a one-off scene addition, not a render-time effect, so toggling it later in a window changes nothing | 6 | mapped |
| `--normal-glyphs-scale` | ratio, 1.0 | `RenderOptions.normal_glyphs_scale`; CLI `--normal-glyphs-scale` (`set model.normal_glyphs.scale`). A multiplier on the default arrow length of 5% of the mesh bounds diagonal | 6 | mapped |
| `-o`, `--point-sprites=<none/sphere/gaussian/circle/stddev/bound/cross>` | string, `none` (implicit `sphere`) | `RenderOptions.point_sprites` (`none` = legacy flat disc, `points_mode` kept; wgpu only, RTX keeps spheres and notes it); CLI `--point-sprites[=type]` (no `-o` short: it is `--output` here) | 1 | mapped |
| `--point-sprites-size=<size>` | double, 10.0 | `RenderOptions.point_sprites_size` | 1 | mapped |
| `--point-sprites-absolute-size` | bool, false | `RenderOptions.point_sprites_absolute_size` | 1 | mapped |
| `--point-size=<size>` | double, model-specified | `RenderOptions.point_size` | 1 | mapped |
| `--line-width=<size>` | double, model-specified | `RenderOptions.line_width` | 1 | mapped |
| `--backface-type=<visible/hidden>` | string, model-specified | `RenderOptions.backface_type` (`visible` draws back faces of every material, `hidden` culls them; unset keeps each material's double-sided flag; wgpu only, the RTX backend always draws both sides and ignores it) | 1 | mapped |
| `--color=<color>` | color, model-specified | `RenderOptions.override_color` (replaces; F3D multiplies with texture) | 3 | mapped |
| `--opacity=<opacity>` | double, model-specified | `RenderOptions.opacity` | 3 | mapped |
| `--roughness=<roughness>` | double 0-1, model-specified | `RenderOptions.override_roughness` (replaces; F3D multiplies) | 3 | mapped |
| `--metallic=<metallic>` | double 0-1, model-specified | `RenderOptions.override_metallic` (replaces; F3D multiplies) | 3 | mapped |
| `--base-ior=<base-ior>` | double 1.0-2.5, model-specified | `RenderOptions.base_ior` (replaces every material's IOR; wgpu only, RTX ignores it) | 3 | mapped |
| `--hdri-file=<HDRI file>` | path | `RenderOptions.hdri_file` | 3 | mapped |
| `--hdri-ambient` | flag | `RenderOptions.hdri_ambient` | 3 | mapped |
| `--texture-matcap=<texture file>` | path, model-specified | `RenderOptions.texture_matcap` (lit only by the image by view-space normal, then tone mapped like other output; unlit materials are not overridden; wgpu only, RTX ignores it) | 3 | mapped |
| `--texture-base-color=<texture file>` | path, model-specified | `RenderOptions.texture_base_color` (replaces every material's map, raw UVs, still multiplied by the colour factor; wgpu only, RTX ignores it) | 3 | mapped |
| `--texture-material=<texture file>` | path, model-specified | `RenderOptions.texture_material` (ORM: R occlusion, G roughness, B metallic, multiplied by the material factors; wgpu only, RTX ignores it) | 3 | mapped |
| `--texture-emissive=<texture file>` | path, model-specified | `RenderOptions.texture_emissive` (factor 1 if the material has none; wgpu only, RTX ignores it) | 3 | mapped |
| `--emissive-factor=<color>` | color, model-specified | `RenderOptions.emissive_factor` (linear factor as written, replaces the material's; wgpu only, RTX ignores it) | 3 | mapped |
| `--texture-normal=<texture file>` | path, model-specified | `RenderOptions.texture_normal` (wgpu only, RTX ignores it) | 3 | mapped |
| `--normal-scale=<color>` | double, model-specified | `RenderOptions.normal_scale` (wgpu only, RTX ignores it) | 3 | mapped |
| `--textures-transform=<transform2d>` | transform2d, importer default | `--textures-transform` (`RenderOptions.textures_transform`, `model.textures_transform`): global 2D affine UV transform (9-element 3x3 matrix or `scale:...;translation:...;angle:...`), composed with glTF `KHR_texture_transform` in wgpu and RTX | 3 | mapped |
| `--checkerboard` | bool, false | `RenderOptions.checkerboard` (8 x 8 grey squares per unit of UV; wgpu only, RTX ignores it) | 3 | mapped |
| `--unlit` | bool | `--unlit` (`RenderOptions.unlit`, `model.unlit`): overrides all materials to unlit display-referred colour in wgpu and RTX (when unset, keeps per-material `KHR_materials_unlit` / OBJ `illum 0`) | 1 | mapped |

### Window options (`03-OPTIONS.md`: Window options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `--background-color=<color>` | color, `0.2, 0.2, 0.2` (sRGB) | `RenderOptions.background` (linear RGBA) | 1 | mapped |
| `--resolution=<width,height>` | vector of double, `1000, 600` | `RenderOptions.width`, `RenderOptions.height` (default 1280x720) | 1 | mapped |
| `--position=<x,y>` | vector of double | `--position` (`AppConfig.window_position`, initial window position in physical pixels; window only) | 1 | mapped |
| `-z`, `--fps` | bool, false | `--fps` (`fps`; key Z toggles; window only) | 5 | mapped |
| `-n`, `--filename` | bool, false | `--filename` (`filename`; key N toggles). The window lists it in the top-left info panel; offscreen frames (`--output`, screenshots, agent renders) carry it at the top centre on the backdrop, as F3D, left out of minimal screenshots (see note 24) | 5 | mapped |
| `-m`, `--metadata` | bool, false | `--metadata` (`metadata`; key M toggles; window only) | 5 | mapped |
| `--scene-hierarchy` | bool, false | `--scene-hierarchy` (`RenderOptions.scene_hierarchy`, `ui.scene_hierarchy`; Shift + H toggles): interactive scene-hierarchy window with per-instance visibility checkboxes (window only) | 5 | mapped |
| `--notifications` | bool, false | `--notifications` (`notifications`; Ctrl + K toggles; window only) | 5 | mapped |
| `--hdri-filename` | bool, false | `--hdri-filename` (`hdri_filename`; Shift + N toggles; window only) | 5 | mapped |
| `--hdri-skybox` | bool, false | `RenderOptions.hdri_skybox` | 3 | mapped |
| `-u`, `--blur-background` | bool, false | `-u` / `--blur-background` (`RenderOptions.blur_background`, `render.background.blur.enable`; key U toggles): two-pass hexagonal bokeh blur over the HDRI skybox in wgpu (see note 25) | 3 | mapped |
| `--blur-coc` | double, 20 | `--blur-coc` (`RenderOptions.blur_coc`, `render.background.blur.coc`, default 20.0): circle-of-confusion radius in pixels for `--blur-background` | 3 | mapped |
| `--light-intensity` | double, 1.0 | CLI `--light-intensity`, config `light-intensity`, `RenderOptions.light_intensity`, `set render.light.intensity`; scales the light kit and ambient light in wgpu and RTX (see note 16) | 1 | mapped |

### Scientific visualization options (`03-OPTIONS.md`: Scientific visualization options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `-s`, `--scalar-coloring` | bool, false | `RenderOptions.scalar_coloring` (`Option<String>`) | 6 | mapped |
| `--coloring-array=<array_name>` | string | `RenderOptions.scalar_coloring` (array name) | 6 | mapped |
| `-y`, `--coloring-component=<comp_index>` | int, -1 (implicit -2) | `RenderOptions.scalar_component` (`Option<i32>`: -1 magnitude, -2 direct values, n component n; a bare `-y` means -2; see note 20) | 6 | mapped |
| `-c`, `--coloring-by-cells` | bool, false | `RenderOptions.coloring_by_cells` (CLI `-c`, config `coloring-by-cells`, option `model.scivis.cells`; see note 20) | 6 | mapped |
| `--coloring-range=<min,max>` | vector of double, auto | `RenderOptions.scalar_range` | 6 | mapped |
| `-b`, `--coloring-scalar-bar` | bool, false | `RenderOptions.scalar_bar` (horizontal bar along the bottom with title and four value labels, window and offscreen; see note 22) | 6 | mapped |
| `--colormap-file=<name>` | string | `--colormap-file` sets `RenderOptions.colormap = "file:<name>"`; path, file name or stem, searched in the current dir, user dir, F3D install dir (`colormap.rs`) | 6 | mapped |
| `--colormap=<colormap>` | colormap spec | `RenderOptions.colormap` (names, or `val,color,val,color,...` / `val,r,g,b,...` stops; named colours are CSS basics only, see note 7) | 6 | mapped |
| `--colormap-discretization=<colors>` | int | `RenderOptions.colormap_discretization` (`Option<u32>`; N > 0 quantises the 256-entry table into N bands as VTK does, `colormap.rs` `lut_rgba8`; below 1 stays smooth) | 6 | mapped |
| `--volume-opacity-file=<name>` | string | `--volume-opacity-file`, `RenderOptions.volume_opacity_file` (first row, channel 0, as F3D's `Read1DMap`; searched like colormap files; resolved by the wgpu renderer, so `set_options` can change it; see note 23) | 6 | mapped |
| `--volume-opacity-map=<value, opacity>` | vector of double, `0.0,0.0,1.0,1.0` | `--volume-opacity-map`, `RenderOptions.volume_opacity_map`, `model.scivis.opacity_map` (piecewise linear over the colouring range, clamped; empty or odd falls back to the ramp; see note 23) | 6 | mapped |
| `-v`, `--volume` | bool, false | `-v`, `RenderOptions.volume`, `model.volume.enable`: direct GPU ray marching for 3D image volumes (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`, auto-hiding the outer shell mesh) and resampled unstructured tetrahedra (`Scene::volumes`) on wgpu (see note 23) | 6 | mapped |
| `-i`, `--volume-inverse` | bool, false | `-i`, `RenderOptions.volume_inverse`, `model.volume.inverse` | 6 | mapped |

### Camera configuration options (`03-OPTIONS.md`: Camera configuration options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `--camera-position=<X,Y,Z>` | vector of double | `set_camera` (`eye`) | 1 | mapped |
| `--camera-focal-point=<X,Y,Z>` | vector of double | `set_camera` (`target`) | 1 | mapped |
| `--camera-view-up=<direction>` | direction | `set_camera` (`up`; stored as given, F3D orthogonalises) | 1 | mapped |
| `--camera-view-angle=<angle>` | double, degrees | `set_camera` (`fov_y_deg`) | 1 | mapped |
| `--camera-direction=<direction>` | direction | CLI `--camera-direction X,Y,Z` (looks at the model centre) | 1 | mapped |
| `--camera-zoom-factor=<factor>` | double (absolute, relative to autozoom) | `RenderOptions.camera_zoom_factor` (`Option<f64>`, > 0): the fraction of the viewport the fitted bounds fill, used by `reset_camera`, `fit`, `camera_view` and `--camera-direction`; default 0.9, or 1.0 in the 2d style (`RenderOptions::fit_fraction`) | 1 | mapped |
| `--camera-azimuth-angle=<angle>` | double, 0.0 | `orbit` (`yaw`) | 1 | mapped |
| `--camera-elevation-angle=<angle>` | double, 0.0 | `orbit` (`pitch`) | 1 | mapped |
| `--camera-orthographic` | bool | `set_camera` (`orthographic`) | 1 | mapped |

### Raytracing options (`03-OPTIONS.md`: Raytracing options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `-r`, `--raytracing` | bool, false | `RenderOptions.raytracing` | 4 | mapped |
| `--raytracing-samples=<samples>` | int, 5 | `RenderOptions.raytracing_samples` (default 64) | 4 | mapped |
| `-d`, `--raytracing-denoise` | bool, false | `RenderOptions.raytracing_denoise` | 4 | mapped |

### PostFX (OpenGL) options (`03-OPTIONS.md`: PostFX (OpenGL) options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `-p`, `--blending=<none/ddp/sort/sort_cpu/stochastic>` | string, `none` (implicit `ddp`) | `-p` / `--blending` (`RenderOptions.blending`, `render.effect.blending.mode`, key P cycles): `none`, `ddp` (weighted blended OIT, igv default), `sort`, `sort_cpu`, `stochastic` (see note 25) | 3 | mapped |
| `-q`, `--ambient-occlusion` | bool, false | `RenderOptions.ambient_occlusion` | 3 | mapped |
| `-a`, `--anti-aliasing=<none/fxaa/ssaa/taa>` | string, `none` (implicit `fxaa`) | `RenderOptions.anti_aliasing` (`none`, `fxaa`, `ssaa`, `taa`; Halton(2,3) jittered accumulation in wgpu; see note 26) | 3 | mapped |
| `-t`, `--tone-mapping` | bool, false | `RenderOptions.tone_mapping` (default Khronos neutral, as in F3D's shipped config; F3D's built-in default is off) | 3 | mapped |
| `--final-shader=<shader>` | string | `RenderOptions.final_shader` (GLSL via naga glsl-in; wgpu, and RTX output via the wgpu pass; `--final-shader=@file.glsl` reads a file; command option `render.effect.final_shader`) | 3 | mapped |
| `--display-depth` | bool, false | `--display-depth` (`RenderOptions.display_depth`, `render.effect.display_depth`): visualises the opaque depth buffer (0 near, 1 far) in grayscale or through the active colormap with `--scalar-coloring` (wgpu only; see note 25) | 3 | mapped |

### Testing options (`03-OPTIONS.md`: Testing options)

| F3D option | Type/default | igv equivalent | Plan phase | Status |
|---|---|---|---|---|
| `--reference=<png file>` | string | `--reference` (`output.rs` `check_reference`, `reference.rs`). Renders offscreen even without `--output`. Missing reference: writes the rendering to `--output` and fails, as F3D. Failing comparison writes `--output` and exits non-zero. F3D's diff image is not written (note 21) | 1 | mapped |
| `--reference-threshold=<threshold>` | double, 0.04 | `--reference-threshold`. The error is 1 - mean SSIM (11 x 11 Gaussian, sigma 1.5, RGB), like F3D's `vtkImageSSIM`, but not bit-identical to it (note 21) | 1 | mapped |
| `--interaction-test-record=<log file>` | string | `--interaction-test-record` (`InteractionRecorder`, `AppConfig.interaction_test_record`): records interactive commands to a replayable JSONL log (see note 26) | 2 | mapped |
| `--interaction-test-play=<log file>` | string | `--interaction-test-play` (`Session::play_interaction_log`, `AppConfig.interaction_test_play`): replays JSONL interaction logs or F3D script lines headlessly or in the window | 2 | mapped |

## 2. Interactions (`04-INTERACTIONS.md`)

### 3D mouse

| Binding | Action | igv command | Phase | Status |
|---|---|---|---|---|
| Left drag | Rotate around the focal point | `orbit` (yaw, pitch) | 1 | mapped |
| Shift + left drag | Translate the camera | `pan` | 1 | mapped |
| Ctrl + left drag | Rotate around the camera axis (roll) | `roll` with the change of the pointer angle about the window centre (`input.rs` `spin_roll_deg`, as VTK `Spin`) | 5 | mapped |
| Shift + right drag, horizontal | Rotate the HDRI | `rotate_hdri` (`hdri_rotation`; 360° per window width, disabled in 2D style) | 3 | mapped |
| Right drag, vertical | Zoom in/out | `zoom` | 1 | mapped |
| Mouse wheel | Zoom in/out | `zoom` | 1 | mapped |
| Ctrl + right drag, vertical | Zoom in/out to mouse position | `zoom` with `anchor` `[u, v]` (`Camera::zoom_at`) | 5 | mapped |
| Ctrl + mouse wheel | Zoom to mouse position | `zoom` with `anchor` `[u, v]` (`Camera::zoom_at`) | 5 | mapped |
| Middle drag | Translate the camera | `pan` | 1 | mapped |
| Middle click | Centre the camera on the point under the cursor | `center_camera` with `u`, `v` (CPU pick, then `Camera::center_on`; a miss changes nothing) | 5 | mapped |
| Shift + middle click | Centre, allowing forward/backward movement | `center_camera` with `depth: true` (see note 17) | 5 | mapped |

### 2D mode

| Binding | Action | igv command | Phase | Status |
|---|---|---|---|---|
| 2D mode: left or middle drag | Pan (rotation disabled in 2D) | `pan` when `interaction_style` is `2d` (`input.rs` `pointer_actions`; no orbit, no roll) | 5 | mapped |
| 2D mode: right drag or mouse wheel | Zoom (default zoom factor 1.0 in 2D) | `zoom`; the default fit fraction is 1.0 in the 2d style | 5 | mapped |

### Bindings (letter and symbol keys)

| Binding | Action | igv command | Phase | Status |
|---|---|---|---|---|
| A | Cycle anti-aliasing mode | key cycles `none`, `fxaa`, `ssaa`, `taa` | 3 | mapped |
| C | Cycle point data / cell data colouring | `cycle_coloring field` (key C) | 6 | mapped |
| S | Cycle the array to colour by | `cycle_coloring array` (key S; alphabetical, ends in off) | 6 | mapped |
| Y | Cycle the colouring component | `cycle_coloring component` (key Y; includes direct values) | 6 | mapped |
| W | Cycle animations | `cycle_animation` (key W cycles `0..N-1`, `all`, `none`) | 5 | mapped |
| B | Toggle scalar bar (colouring only) | key toggles `scalar_bar` | 6 | mapped |
| V | Toggle volume rendering (forces colouring) | `toggle_volume_rendering` (key V) | 6 | mapped |
| I | Invert opacity function (volume) | key I toggles `volume_inverse` (the igv info panel moved to Shift + I) | 6 | mapped |
| O | Cycle point sprite type | `cycle_point_sprites` (key O; cycles none, sphere, gaussian, circle, stddev, bound, cross; see note 18) | 1 | mapped |
| P | Cycle translucency blending mode | `cycle_blending` (key P; cycles `none`, `ddp`, `sort`, `sort_cpu`, `stochastic`; see note 25) | 3 | mapped |
| Q | Toggle ambient occlusion | key toggles `ambient_occlusion` | 3 | mapped |
| T | Toggle tone mapping | key toggles `tone_mapping` between `none` and `khronos` (ACES counts as on; reach it with `set_options`) | 3 | mapped |
| E | Toggle cell edges | key toggles `edges` | 1 | mapped |
| X | Toggle trihedral axes | key toggles `axes` | 1 | mapped |
| G | Toggle horizontal grid | key toggles `grid` | 1 | mapped |
| Shift + X | Toggle axes grid | key Shift + X toggles `axes_grid` | 1 | mapped |
| N | Toggle file name display | key N toggles `filename` (the igv info panel moved to Shift + I) | 5 | mapped |
| Shift + N | Toggle HDRI file name display | key Shift + N toggles `hdri_filename` | 5 | mapped |
| M | Toggle metadata display | `metadata` option (`input.rs`) | 5 | mapped |
| Shift + H | Toggle scene hierarchy display | key Shift + H toggles `scene_hierarchy` | 5 | mapped |
| Z | Toggle FPS counter | key toggles the FPS overlay | 5 | mapped |
| R | Toggle raytracing | key toggles `raytracing` | 4 | mapped |
| D | Toggle raytracing denoiser | key toggles `raytracing_denoise` | 4 | mapped |
| U | Toggle background blur | key U toggles `blur_background` | 3 | mapped |
| K | Cycle interaction modes (default, trackball, 2d) | `cycle_interactor_style` | 5 | mapped |
| F | Toggle HDRI ambient lighting | key toggles `hdri_ambient` (fullscreen moved to F11) | 3 | mapped |
| J | Toggle HDRI skybox display | key J toggles `hdri_skybox` | 3 | mapped |
| L | Increase light intensity | `increase_light_intensity` (key L; F3D step sizes) | 1 | mapped |
| Shift + L | Decrease light intensity | `decrease_light_intensity` (key Shift+L) | 1 | mapped |
| Ctrl + P | Increase opacity | `increase_opacity` (key Ctrl + P; the screenshot moved to F12 only) | 3 | mapped |
| Shift + P | Decrease opacity | `decrease_opacity` (key Shift + P) | 3 | mapped |
| Shift + A | Toggle armature | `set_options` `armature` toggle (key Shift + A) | 3 | mapped |
| Ctrl + Y | Scene up direction to +Y (also under Scene Hotkeys) | `set_options` `up` `+y` (camera resets on change) | 1 | mapped |
| Ctrl + Z | Scene up direction to +Z (also under Scene Hotkeys) | `set_options` `up` `+z` (camera resets on change) | 1 | mapped |

### Camera hotkeys

| Binding | Action | igv command | Phase | Status |
|---|---|---|---|---|
| 1 | Front view camera | `camera_view` `front` (key 1, also with Ctrl or Shift as F3D's `Any`) | 5 | mapped |
| 2 | Roll camera up (elevation) by 90 degrees | `elevation` angle -90 (key 2; F3D binds `elevation_camera -90`) | 5 | mapped |
| 3 | Right view camera | `camera_view` `right` (key 3) | 5 | mapped |
| 4 | Roll camera left by 90 degrees | `roll` angle -90 (key 4; F3D binds `roll_camera -90`) | 5 | mapped |
| 5 | Toggle orthographic projection | key 5 toggles `set_camera` `orthographic` (key O no longer does; it cycles point sprites) | 5 | mapped |
| 6 | Roll camera right by 90 degrees | `roll` angle 90 (key 6) | 5 | mapped |
| 7 | Top view camera | `camera_view` `top` (key 7) | 5 | mapped |
| 8 | Roll camera down (elevation) by 90 degrees | `elevation` angle 90 (key 8; F3D binds `elevation_camera 90`) | 5 | mapped |
| 9 | Isometric view camera | `camera_view` `isometric` (key 9; camera at `-right + forward + up`) | 5 | mapped |
| Enter | Reset camera to initial parameters | `reset_camera` | 1 | mapped |

### Other hotkeys and interactions

| Binding | Action | igv command | Phase | Status |
|---|---|---|---|---|
| H | Toggle cheat sheet | key toggles the cheat sheet | 5 | mapped |
| Ctrl + Q | Close the window and quit | key quits | 5 | mapped |
| Esc | Show the console, or hide console/minimal console | key Esc opens the console or closes it (also the minimal one); backtick does the same; Esc no longer quits, Ctrl + Q does | 5 | mapped |
| : (colon) | Show the minimal console | key `:` opens a one-line console; results appear as toasts; Enter runs the line and closes it (see note 18) | 5 | mapped |
| Ctrl + K | Toggle notifications | `notifications` option (`input.rs`) | 5 | mapped |
| Space | Play/pause the animation | `toggle_animation` over snapshot groups and glTF/GLB document animations (`input.rs`, `playback.rs`) | 5 | mapped |
| Ctrl + Shift + Space | Play/pause the animation backward | `toggle_animation_backward` over snapshot groups and glTF/GLB document animations | 5 | mapped |
| Shift + V | Cycle verbosity levels | `cycle_verbose_level` (key Shift + V) | 1 | mapped |
| Left arrow | Load previous file, reset camera | `Action::StepFile` runs `load_previous_file_group` (wraps around) | 1 | mapped |
| Ctrl + Left arrow | Load previous file, keep camera | `load_previous_file_group` with `keep_camera` | 1 | mapped |
| Right arrow | Load next file, reset camera | `Action::StepFile` runs `load_next_file_group` (wraps around) | 1 | mapped |
| Ctrl + Right arrow | Load next file, keep camera | `load_next_file_group` with `keep_camera` | 1 | mapped |
| Up arrow | Reload the currently loaded files | `reload` | 1 | mapped |
| Down arrow | Add parent directories, reload, reset camera | `add_current_directories` command | 1 | mapped |
| F12 | Take a screenshot | `render` (with `path`) | 1 | mapped |
| Ctrl + F12 | Minimal screenshot: no grid, no overlays, transparent background | `Action::MinimalScreenshot` (`input.rs`) | 1 | mapped |
| Drop file, directory or HDRI | Load the dropped item (HDRI detected by `.hdr`/`.exr`) | a dropped file or directory joins the file groups and its group loads (`app.rs` `drop_file`, `OpenKind::Drop`); `.hdr`/`.exr` sets `hdri_file` | 1 | mapped |
| Ctrl + drop file or directory | Load the dropped item | opens the dropped file or directory as a scene file without checking `.hdr`/`.exr` (`app.rs` `drop_file`) | 1 | mapped |
| Shift + drop HDRI | Use the HDRI with no extension check | sets `hdri_file` directly without checking the extension (`app.rs` `drop_file`) | 3 | mapped |

## 3. Commands (`07-COMMANDS.md`)

F3D commands are a mix of libf3d commands and F3D-specific commands. `add_files` appears twice in F3D's docs (once per
layer); both are listed.

| F3D command | Action | igv command | Phase | Status |
|---|---|---|---|---|
| `set option.name values` | Set a libf3d option by name | `set` (F3D libf3d names such as `render.grid.enable`, or igv keys; values parsed by type) and `set_options` | 2 | mapped |
| `toggle option.name` | Toggle a boolean option | `toggle` (boolean options only; a non-boolean key such as `width` is rejected) | 2 | mapped |
| `reset option.name` | Reset an option to its default | `reset` (F3D name or igv key) | 2 | mapped |
| `clear` | Clear the console | `clear` typed in the app console clears its scrollback; in a command script it does nothing. igv's own `clear` command (empties the scene) is `remove_file_groups` there and stays `clear` in the JSON interface (note 18) | 5 | mapped |
| `print option.name` | Print one option's value | `print` | 2 | mapped |
| `set_reader_option Reader.option value` | Set a reader option | `set_reader_option` command, F3D script, and `-D Reader.option=value` (applied to `OCCT.linear_deflection`/`angular_deflection`/`relative_deflection`/`read_wire`, `QuakeMDL.skin_index`, `VDB.downsampling_factor`, `IGV.surface_samples`/`curve_samples`, `STL.weld`, and stored for all `Reader.option` keys) | 8 | mapped |
| `cycle_anti_aliasing` | Cycle anti-aliasing mode | `cycle_anti_aliasing` (none, fxaa, ssaa, taa) | 3 | mapped |
| `cycle_animation` | Cycle the animation index | `cycle_animation` (cycles `0..N-1`, `all` (`-1`), `none`; key W) | 5 | mapped |
| `cycle_coloring field/array/component` | Cycle colouring | `cycle_coloring` `{target}` (see note 20) | 6 | mapped |
| `roll_camera value` | Roll the camera by degrees | `roll` | 5 | mapped |
| `elevation_camera value` | Tilt the camera by degrees | `elevation` | 1 | mapped |
| `azimuth_camera value` | Rotate the camera by degrees | `azimuth` (`angle`; disabled in the 2d style) | 1 | mapped |
| `increase_light_intensity` | Increase light intensity | `increase_light_intensity` | 1 | mapped |
| `decrease_light_intensity` | Decrease light intensity | `decrease_light_intensity` | 1 | mapped |
| `increase_opacity` | Increase opacity | `increase_opacity` (+0.05, as F3D) | 3 | mapped |
| `decrease_opacity` | Decrease opacity | `decrease_opacity` (-0.05, as F3D) | 3 | mapped |
| `print_scene_info` | Print scene information | `stats` (includes `metadata` and `provenance`; values capped at 2000 chars) | 2 | mapped |
| `print_coloring_info` | Print colouring settings | `print_coloring_info` (F3D-style text) | 6 | mapped |
| `print_mesh_info` | Print importer mesh information | `print_mesh_info` (structured meshes/points/splats/volumes/totals and F3D-style summary text) | 2 | mapped |
| `print_options_info` | Print options that have a value | `get_options` | 2 | mapped |
| `print_config_info` | Print config file information | `print_config_info` (reports loaded config source files via `Session::set_config_sources` and changed options) | 2 | mapped |
| `set_camera front/top/right/back/bottom/left/isometric` | Position the camera at a named view | `camera_view` (`view` names, relative to the up axis) | 5 | mapped |
| `toggle_volume_rendering` | Toggle volume rendering | `toggle_volume_rendering` (returns the state and the colouring description, as F3D prints it) | 6 | mapped |
| `cycle_interactor_style` | Cycle default, trackball, 2d | `cycle_interactor_style` (returns the new style) | 5 | mapped |
| `stop_interactor` | Stop the interactor and quit | same as `exit` (`script.rs:130`) | 5 | mapped |
| `reset_camera` | Reset the camera | `reset_camera` | 1 | mapped |
| `toggle_animation` | Start/stop animation | `toggle_animation` (snapshot groups & glTF/GLB document clips; scripts too) | 5 | mapped |
| `toggle_animation_backward` | Start/stop animation backward | `toggle_animation_backward` (snapshot groups & glTF/GLB document clips; scripts too) | 5 | mapped |
| `jump_to_frame n backward` | Jump to an animation frame | `jump_to_frame` by snapshot index or document animation frame at `--frame-rate` (relative or absolute; negative from end) | 5 | mapped |
| `jump_to_keyframe n backward` | Jump to a keyframe | `jump_to_keyframe` over active document animation keyframes (relative or absolute; negative from end; falls back to snapshots) | 5 | mapped |
| `cycle_verbose_level` | Cycle verbose levels | `cycle_verbose_level` command (also Shift + V) | 1 | mapped |
| `add_files [file...]` (libf3d layer) | Add files to the scene | `open` (`append` true) | 1 | mapped |
| `alias name command` | Create a command alias | `alias` (name, command; scripts and the console expand it on the first word, up to 8 levels) | 2 | mapped |
| `help [command]` | Print command help | `describe` (returns command schemas) | 2 | mapped |
| `exit` | Quit the application | `exit` in a command script ends the script and closes the window (`script.rs:130`, `app.rs` deferred-script `exit`) | 5 | mapped |
| `load_previous_file_group [keep_camera]` | Load previous file or group | `load_previous_file_group` (`keep_camera` param; script and console take `true`/`false`) | 1 | mapped |
| `load_next_file_group [keep_camera]` | Load next file or group | `load_next_file_group` | 1 | mapped |
| `reload_current_file_group` | Reload the current file group | `reload` | 1 | mapped |
| `add_current_directories` | Add the current directories' files | `add_current_directories` (adds the files, reloads the current group, resets the camera) | 1 | mapped |
| `take_screenshot [filename]` | Save a screenshot | `render` (with `path`) | 1 | mapped |
| `take_minimal_screenshot [filename]` | Screenshot with no grid or overlays, transparent background | `render` with `minimal: true` (same logic as Ctrl + F12; script and console command in `script.rs`) | 1 | mapped |
| `add_files [file...]` (F3D layer, grouping logic) | Add files according to current grouping | `add_files` (adds paths to file groups using current `--multi-file-mode` / `--multi-file-regex` and loads the new group) | 1 | mapped |
| `set_hdri [file]` | Set and use an HDRI | `set_options` `hdri_file` (or `set render.hdri.file`); `hdri_ambient` defaults on | 3 | mapped |
| `add_files_or_set_hdri [file...]` | Route each file to HDRI or scene | `add_files_or_set_hdri` (routes `.hdr`/`.exr` to `hdri_file` and other files to file groups) | 3 | mapped |
| `remove_current_file_group` | Remove the current group and load the next | `remove_current_file_group` | 1 | mapped |
| `remove_file_groups` | Remove all files | `clear` (now also drops the file groups) | 1 | mapped |
| `open_file_dialog` | Open a file dialog | `open_file_dialog` (native OS multi-file picker in window mode via `Session::set_file_dialog`, routed through current file grouping; see note 26) | 5 | mapped |

## 4. Formats (`02-SUPPORTED_FORMATS.md`)

Support is "yes" when a converter `Format` variant or an `igv-load` reader (`vtm`, `vti`, `metaimage`, `nrrd`, `dicom`, `mdl`, `pointcloud`, `lidar_bin`, `citygml`, `vrml`, `directx`, `netcdf`, `exodus`, `ifc`, `alembic`, `slpk`, `vtkhdf`, `vdb`, `img`) loads the format. Converter variants: `StlAscii`/`StlBinary`, `PlyAscii`/`PlyBinary`,
`Obj`, `Off`, `Gltf`, `Glb`, `Dxf`, `Step`, `Usda` (ASCII USD), `Pcd` (ASCII), `ThreeMf`, `Splat`, `Spz`, `Iges`, `UsdBinary`, `OcctBrep`, `FreeCad`, `Collada`, `ThreeDs`, `Fbx`, `VtkLegacy`, `VtkPolyData` and `VtkUnstructured`; `igv-load` adds `.vtm`, `.vti`, `.vtr`, `.vts`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`, `.dcm`, `.mdl`, `.pts`, `.ptx`, `.las`, `.bpf`, `.bin` (TerraScan), `.csd`, `.qi`, `.sbet`, `.slpk` (Esri I3S/LEPCC), `.gml`, `.wrl`/`.vrml`, `.x`, `.nc`/`.cdf`/`.ncdf` (NetCDF-3), `.e`/`.ex2`/`.exo`/`.g` (EXODUS II), `.vtkhdf` (HDF5 PolyData/UnstructuredGrid/ImageData/AMR/PDC + Steps), `.ifc` (IFC2x3/IFC4), `.abc` (Alembic Ogawa), `.vdb` (OpenVDB volumes & PointDataGrid), and 8 2D image formats (`PNG`, `JPEG`, `BMP`, `TGA`, `HDR`, `WebP`, `EXR`, `TIFF`). `Xyz` and `Igx` have no F3D row.

| Format | Extensions | F3D plugin | igv / IronGeometryConverter support | Phase |
|---|---|---|---|---|
| Legacy VTK | `.vtk` | `native` | yes (`VtkLegacy`) | 1 |
| VTK XML | `.vtp`, `.vtu`, `.vtr`, `.vti`, `.vts`, `.vtm` | `native` | yes (all 6: `.vtp`, `.vtu` via converter; `.vti`, `.vtr`, `.vts` with zlib/LZMA + `.vtm` via `igv-load`) | 1 |
| VTKHDF | `.vtkhdf` | `hdf` | yes (`igv-load/src/vtkhdf.rs`, pure-Rust HDF5 + VTKHDF PolyData with `Steps` morph animation, UnstructuredGrid, ImageData, OverlappingAMR, and PartitionedDataSetCollection) | 8 |
| EXODUS II | `.e`, `.ex2`, `.exo`, `.g` | `hdf` | yes (`igv-load/src/exodus.rs`, NetCDF-3 EXODUS II HEX/TET/WEDGE/PYRAMID/QUAD/TRI meshes, boundary shell, 3D `VolumeMesh`, nodal & element fields) | 8 |
| NetCDF | `.nc`, `.cdf`, `.ncdf` | `hdf` | yes (`igv-load/src/netcdf.rs`, NetCDF-3 Classic & 64-bit Offset 2D/3D gridded `ImageVolume` & surface shells; Exodus `.nc` auto-delegation) | 8 |
| Polygon File Format | `.ply` | `native` | yes (`PlyAscii`, `PlyBinary`) | 1 |
| Standard Triangle Language | `.stl` | `native` | yes (`StlAscii`, `StlBinary`) | 1 |
| DICOM | `.dcm` | `native` | yes (`igv-load/src/dicom.rs`, uncompressed 8/16-bit MONOCHROME1/2 & RGB, 2D slice & multi-frame 3D `ImageVolume`) | 8 |
| NRRD | `.nrrd`, `.nhdr` | `native` | yes (`igv-load/src/nrrd.rs`, 2D RGB/scalar images and 3D volumes, raw/ascii/gzip, attached/detached) | 8 |
| MetaHeader MetaIO | `.mhd`, `.mha` | `native` | yes (`igv-load/src/metaimage.rs`, 2D/3D MetaImage, raw/ascii/zlib, `LOCAL` or sibling data) | 8 |
| Tag Image File Format 2D/3D | `.tif`, `.tiff` | `native` | yes (2D via `igv-load/src/img.rs`, unlit aspect-correct quad) | 8 |
| PNG Image | `.png` | `native` | yes (`igv-load/src/img.rs`, unlit aspect-correct quad with alpha) | 8 |
| JPEG Image | `.jpg`, `.jpeg` | `native` | yes (`igv-load/src/img.rs`, unlit aspect-correct quad) | 8 |
| BMP Image | `.bmp` | `native` | yes (`igv-load/src/img.rs`, unlit aspect-correct quad) | 8 |
| TGA Image | `.tga` | `native` | yes (`igv-load/src/img.rs`, unlit aspect-correct quad) | 8 |
| HDR Radiance Image | `.hdr` | `native` | yes (`igv-load/src/img.rs`, tone-mapped quad; Drop sets HDRI, Ctrl+Drop opens as scene) | 8 |
| WebP Image | `.webp` | `native` | yes (`igv-load/src/img.rs`, unlit aspect-correct quad with alpha) | 8 |
| OpenEXR Image | `.exr` | `native` | yes (`igv-load/src/img.rs`, tone-mapped quad; Drop sets HDRI, Ctrl+Drop opens as scene) | 8 |
| QuakeMDL | `.mdl` | `native` | yes (`igv-load/src/mdl.rs`, `IDPO` v6, single/group skins, `QuakeMDL.skin_index`, frame morph animation clips) | 8 |
| CityGML | `.gml` | `native` | yes (`igv-load/src/citygml.rs`, ear-clipped 3D building polygons + `X3DMaterial`, UTM precision via `origin`) | 8 |
| Point Cloud | `.pts` | `native` | yes (`igv-load/src/pointcloud.rs`, ASCII count header, XYZ + optional intensity & RGB) | 8 |
| STEP | `.step`, `.stp`, `.stpnc`, `.p21`, `.210` | `occt` | yes (`Step`; `.step`, `.stp`, `.p21` only) | 1 |
| IGES | `.iges`, `.igs` | `occt` | yes (`Iges`; the converter's own reader, every build) | 1 |
| OpenCASCADE BRep | `.brep` | `occt` | yes (`OcctBrep`, detected by content; exact B-reps, CAD colours; also `.brp`) | 1 |
| FreeCAD | `.FCStd` | `occt` | yes (`FreeCad`, the converter's own port; exact B-reps, CAD colours; F3D's test data has no sample) | 1 |
| OpenCASCADE XBF | `.xbf` | `occt` | yes (`igv-load/src/xbf.rs`, `BinXCAFDrivers` OCAF container with `BinTools` v4 shapes, XCAF colours, names, locations and length unit; exact B-reps through the shared OCCT tessellation, `XBF.*`/`OCCT.*` options, stdin with `--force-reader=XBF`; some XCAF face colours on `xcaf-colors.xbf` still differ from F3D) | 8 |
| Alembic | `.abc` | `alembic` | yes (`igv-load/src/alembic.rs`, Ogawa `IXform` hierarchy & TRS animation, `IPolyMesh`/`ISubD` with UVs/normals/morph animation, `ICurves`, `IPoints`, `ICamera`) | 8 |
| Wavefront OBJ | `.obj` | `native` | yes (`Obj`) | 1 |
| glTF 2.0 | `.gltf` | `native` | yes (`Gltf`) | 1 |
| glTF 2.0 binary | `.glb` | `native` | yes (`Glb`) | 1 |
| Draco | `.drc` | `draco` | yes (`igv-load/src/drc.rs`, pure-Rust `draco-core` decoder behind the `draco` feature; EdgeBreaker and sequential meshes, KD-tree point clouds; normals, colours, UVs, generic attributes). Draco-compressed glTF (`KHR_draco_mesh_compression`) is decoded by `igv-load/src/gltf_draco.rs` into a plain in-memory GLB before the converter reads it | 8 |
| Autodesk 3D Studio | `.3ds` | `native` | yes (`ThreeDs`) | 1 |
| VRML | `.wrl`, `.vrml` | `native` | yes (`igv-load/src/vrml.rs`, VRML 2.0/97 scene graphs, `DEF`/`USE`, `Transform`, `Material`, `IndexedFaceSet` & primitives) | 8 |
| Autodesk Filmbox | `.fbx` | `assimp` | yes (`Fbx`) | 1 |
| COLLADA | `.dae` | `assimp` | yes (`Collada`) | 1 |
| Object File Format | `.off` | `assimp` | yes (`Off`) | 1 |
| Drawing Exchange Format | `.dxf` | `assimp` | yes (`Dxf`) | 1 |
| DirectX | `.x` | `assimp` | yes (`igv-load/src/directx.rs`, ASCII `xof txt`, `Frame` hierarchy, `Mesh`, `SkinWeights` LBS + `--armature`, `AnimationSet`) | 8 |
| 3D Manufacturing Format | `.3mf` | `assimp` | yes (`ThreeMf`) | 1 |
| Universal Scene Description | `.usd`, `.usda`, `.usdc`, `.usdz` | `usd` | yes (`Usda` ASCII, geometry only; binary `.usdc`/`.usdz`/`.usd` as `UsdBinary`: meshes, Xform hierarchy, UsdPreviewSurface materials, GeomSubset materials, textures read from the `.usdz` package; any build). Texture V is flipped for both; Z-up stages use the stage's up axis; materials are drawn double-sided as F3D does | 1 |
| VDB | `.vdb` | `vdb` | yes (`igv-load/src/vdb.rs`, OpenVDB 5-4-3 float/half-float `ImageVolume` with `VDB.downsampling_factor` + Blosc-LZ4 `PointDataGrid`) | 8 |
| Industry Foundation Classes | `.ifc` | `webifc` | yes (`igv-load/src/ifc.rs`, IFC2x3/IFC4 STEP placements, B-reps, face/polygonal sets, extrusions, half-space boolean clipping, mapped items & surface styles) | 8 |
| 3D Gaussian splatting | `.splat` | `native` | yes (`Splat`) | 1 |
| Compressed 3D Gaussian splatting | `.spz` | `native` | yes (`Spz`) | 1 |
| LASer lidar | `.las`, `.laz` | `pdal` | yes (`igv-load/src/pointcloud.rs`, LAS 1.0–1.4, RGB, Intensity, Classification; `.laz` and COPC through the pure-Rust `laz` crate, chunk-parallel) | 8 |
| Binary Point File | `.bpf` | `pdal` | yes (`igv-load/src/lidar_bin.rs`, BPF v1–v3, interleaved/non-interleaved, raw/zlib, Intensity & RGB) | 8 |
| TerraScan binary | `.bin` | `pdal` | yes (`igv-load/src/lidar_bin.rs`, `20010712`/`20020715` `CXYZ` header, RGB, Intensity, Classification) | 8 |
| Optech Corrected Sensor Data | `.csd` | `pdal` | yes (`igv-load/src/lidar_bin.rs`, 69-byte airborne pulses projected to local ENU + Intensity) | 8 |
| Point Cloud Data | `.pcd` | `pdal` | yes (`Pcd`, ASCII) | 1 |
| Leica Cyclone | `.ptx` | `pdal` | yes (`igv-load/src/pointcloud.rs`, multi-scan registered PTX with 4x4 transform, intensity & RGB) | 8 |
| Airborne Topographic Mapper QFIT | `.qi` | `pdal` | yes (`igv-load/src/lidar_bin.rs`, 10/12/14-word big/little-endian tracks + Intensity) | 8 |
| Smoothed Best Estimate of Trajectory | `.sbet` | `pdal` | yes (`igv-load/src/lidar_bin.rs`, 17-double 136-byte trajectory records + `GpsTime`) | 8 |
| Esri Scene Layer Package | `.slpk` | `pdal` | yes (`igv-load/src/slpk.rs`, ZIP/ZIP64 I3S `3dSceneLayer` + LEPCC `pccxyz`/`pccint` + gzipped attributes) | 8 |

Converter-only formats with no F3D row: `Xyz` (plain XYZ point list) and `Igx` (IronGeometryConverter container).

## 5. Other features

### 5a. Requested: animations, configuration file, colour maps, final shader

| Feature | Source | Summary | Phase | Status |
|---|---|---|---|---|
| Interactive playback | 05 | Space plays/pauses; Ctrl+Shift+Space plays backward for both snapshot groups (prefetched on worker) and glTF/GLB document animations (evaluated in-place) | 5 | mapped |
| Cycling animations | 05 | W (`cycle_animation`) cycles `0..N-1`, `all` (`-1`), `none` | 5 | mapped |
| Animation selection | 05 | `--animation-indices` (`scene.animation.indices`) picks animations; `-1` plays all at once, `none` disables | 5 | mapped |
| Exporting animation frames | 05 | `{frame}` / `{frame:W}` in `--output` exports snapshot/file-group sequences or glTF/GLB document animation clips at `--frame-rate` starting from `--animation-time` | 5 | mapped |
| Time units | 05 | Animation time is in seconds; `--animation-speed-factor` scales playback rate for both snapshot solver time and glTF/GLB clip seconds | 5 | mapped |
| Coloring range over time | 05 | Colouring range expands across loaded time values. igv: `coloring_range` `union` (or `--coloring-range-mode=union`); the default stays per snapshot | 6 | mapped |
| Animation support levels | 05, 02 | `AnimationSupport` (`none`/`unique`/`single`/`multi`) on every `FormatInfo` (`--list-readers` / `describe`); warns on log, scene provenance, and `open` JSON `animation_warning` when mixing `SINGLE` (`.fbx`/`.dae`/`.usd*`) and non-`SINGLE` files | 5 | mapped |
| Keyframe jumping | 05, 07 | `jump_to_keyframe` steps across sorted keyframe timestamps of active glTF/GLB animation clips | 5 | mapped |
| Config JSON structure | 06 | Array of blocks with `match`, `match-type`, `options`, `bindings` | 2 | mapped |
| Config match types | 06 | Regex (default), glob (`**` and `{a,b}`), exact | 2 | mapped |
| Config option blocks | 06 | Long option names and libf3d option syntax per block | 2 | mapped |
| Config precedence and imperative options | 06 | CLI and interactive changes override config; `!` prefix forces an option | 2 | mapped |
| Config restrictions | 06 | Some options cannot be set in config; some only apply on first load | 2 | mapped |
| Config discovery | 06 | `--config` (path or stem), `--no-config`, per-OS locations, `config.d` read alphabetically with override | 2 | mapped |
| Config bindings blocks | 06, 04 | Map keys (`Ctrl+Shift+O`, `Any+3`, `None+I`, `Drop`) to one or more commands | 5 | mapped |
| Shipped config directories | 06 | `config.d` and `thumbnail.d` embedded in the binary and searched beside it; `--config=thumbnail` loads the borderless thumbnail profile | 9 | mapped |
| Colour map image files | 09 | `--colormap-file` takes a path, file name or stem; first existing file in search dirs wins | 6 | mapped |
| Bundled colour maps | 09 | cividis, cubehelix, gist_earth, hot, inferno, magma, plasma, seismic, viridis | 6 | mapped |
| User colour maps | 09 | Custom RGB image copied to `~/.config/f3d/colormaps` or `%APPDATA%\f3d\colormaps` | 6 | mapped |
| Colour map image formats | 09 | png, pnm/pgm/ppm, tif/tiff, bmp, hdr, jpg/jpeg, tga, exr, webp (mapped via `image` + `IMAGE_EXTS`); slc, pic, MR, CT, mhd/mha todo | 8 | partial |
| Custom colour stops | 09 | `--colormap=value,rgb(r,g,b),...` interpolated; the default map is built in as `f3d` | 6 | mapped |
| Final shader entry | 10 | `--final-shader` GLSL with `vec4 pixel(vec2 uv)`, run last in the pipeline | 3 | mapped |
| Final shader uniforms | 10 | `source` (sampler2D), `resolution` (ivec2), `time` (float) | 3 | mapped |
| Final shader examples | 10 | Negative, vignette, box blur, oscillating colours (usable as regression fixtures) | 3 | mapped |

### 5b. Additional F3D features from docs 02, 03, 04 and 07 (not in the requested list)

| Feature | Source | Summary | Phase | Status |
|---|---|---|---|---|
| Command script | 07, 03 | `--command-script` file, one command per line, `#` comments | 2 | mapped |
| Interactive console | 07, 04 | Esc opens it; Tab completion; Up/Down history; Esc closes | 5 | mapped |
| Command syntax | 07 | Shell-like tokens, quoting, escapes, `#` comments in scripts only | 2 | mapped |
| Filename templating | 03 | `{app}`, `{version}`, `{model}`, `{model.ext}`, `{model_ext}`, `{date}`, `{n}`, `{frame}`, brace escaping | 1 | mapped |
| Piping | 03, 02 | stdin with `-` (needs `--force-reader` on older VTK), stdout with `--output=-` | 1 | mapped |
| HDRI cache | 03 | Cache dir `%LOCALAPPDATA%\igv\hdri_cache`, `$XDG_CACHE_HOME/igv/hdri_cache`, `~/Library/Caches/igv/hdri_cache` (`IGVHDRI1` SH9 + prefiltered cubemap mips; disable via `IGV_NO_HDRI_CACHE`) | 3 | mapped |
| Screenshot directories | 04 | Default `%USERPROFILE%\Pictures\F3D`, `$XDG_PICTURES_DIR` or `~/F3D` | 1 | mapped |
| Reader options | 02 | Per-reader `-D`/`set_reader_option`: `OCCT.linear_deflection`, `OCCT.angular_deflection`, `OCCT.relative_deflection`, `OCCT.read_wire`, `QuakeMDL.skin_index`, `IGV.surface_samples`, `IGV.curve_samples`, `STL.weld`, plus generic `Reader.option` storage forwarded to `Loader::load_with_options` | 8 | mapped |
| Rendering precedence | 03 | Raytracing overrides volume, which overrides point sprites (RTX skips volumes; active `--volume` suppresses `--point-sprites` on wgpu, noted in `FrameMeta`) | 6 | mapped |
| Colour space | 03 | Colour options are sRGB, converted to linear internally (`srgb_to_linear` in `igv-cli/src/main.rs` and `Conv::Srgb3`/`Conv::SrgbBackground` in `igv-command/src/optmap.rs`; overlay `--font-color`/`--backdrop-color` stay display sRGB) | 1 | mapped |
| CLI option syntax | 03 | `--opt=true/false` (and `1/0/yes/no/on/off`) across all CLI boolean and mode flags (`Option<bool>` with `require_equals = true`), implicit values (`-y`, `-a`, `-t`, `-p`, `--point-sprites`, `--verbose`), short-flag clustering (`-gx`, `-scy`), `-D`/`-R` syntax, and F3D `--opt value` pitfall; `--flag=false` overrides config files while `!` imperative config still wins | 1 | mapped |

## 6. Image comparison with F3D

`crates/igv-regress` holds the golden images. The `vs_f3d` test is an ignored report test (`--test vs_f3d -- --ignored`). It passes F3D's `10_occt.json` CAD colouring flags for STEP, IGES and BREP (and FCStd). Mean CIE76 dE against F3D, same camera and options (Teapot.usd re-measured on 2026-11-20 with the release CLI and F3D's `f3d-console` using the harness's arguments; the CLI recipe reproduced suzanne.usd's 1.20 exactly):

| Model | Mean dE |
|---|---:|
| sphere.stl | 0.66 |
| sphere_smooth.obj | 0.46 |
| cube.obj | 2.21 |
| cloud.ply | 0.71 |
| checkerboard_colorful.obj | 2.44 |
| f3d.glb | 0.16 |
| PinkEggFromLW.dxf | 1.08 |
| cheese.stp | 1.31 |
| cheese.igs | 1.63 |
| cheese.brep | 0.80 |
| f3d.brep / f3d.bin.brep | 0.75 |
| duck.dae | 2.74 |
| animatedLights.dae | 8.62 |
| iflamigm.3ds | 0.52 |
| duck.fbx | 1.05 |
| AnimatedCube.usdz | 1.86 |
| RiggedSimple.usdz | 3.14 |
| small.usdz | 3.53 |
| suzanne.usd | 1.31 |
| purpose.usdc | 1.73 |
| Teapot.usd | 2.62 (flat gold-brown: the converter's USDA reader supplies no UVs, note 13) |
| cow.vtk / cow.vtp / (ノಠ益ಠ )ノ.vtp | 0.49 |
| cowlow.vtp | 0.48 |
| bluntfin_t.vtu | 3.88 |
| from_abq.vtu | 1.08 |
| dragon.vtu | 7.03 |
| pointsCloud.vtp | 2.10 |

Measured 2026-12-24 against F3D 4.0.1, whose default look igv now follows: the studio environment, VTK's light kit and linear grey 0.65 for surfaces without a material. `duck.dae` and `animatedLights.dae` differ mainly because the converter does not read COLLADA lights, so igv lights them with the default kit.

Notes: Z-up `.usd*` stages (suzanne, small) are rendered Z-up with the same camera direction as `.3ds` in igv, because F3D's USD reader rotates them upright itself. RiggedSimple differs because F3D poses the skeleton while igv reads the bind pose. `.3ds` is rendered Z-up with `--camera-direction=-1,1,-0.5` in both viewers, as F3D's `10_native.json` does (the test mirrors it; igv's default up axis is unchanged). `.vtp`/`.vtu` use `--coloring-mode=scivis`; igv's default colormap is now `f3d` (black, red, yellow, white; F3D's default `--colormap`), and an empty scalar array name picks the first point-data array, falling back to cell data, as F3D does. `dragon.vtu` still differs: its only point array is `Normals` (constant magnitude 1), which F3D colours uniformly red but the converter (`igc-formats` VTK XML reader) turns into the normal attribute, so igv never sees it as an array. That is a converter item. F3D draws `pointsCloud.vtp` point squares larger than igv.

The regression goldens are 35 wgpu (`axes_grid_labels`, `display_depth`, `blur_background`, `blending_stochastic`, `taa_stochastic`; 9 CFD: two volume renderings, pathlines, field lines, two playback frames, glyphs, flow dashes, LIC; 4 VTK volume filters on a gyroid cube: slice, clip, iso-surface, contours; 4 on F3D test models, skipped without `reference/`) and 5 RTX cases (`rtx_sphere`, `rtx_glass`, `rtx_rough_glass`, `rtx_cornell`, `rtx_splat_mirror`) with CIE76 dE thresholds. `IGV_BLESS=1` re-blesses them. The light-kit intensity (key 0.1, head = key, ambient/HDRI 0.9) and the DXF default grey (linear 0.35) are fitted to F3D renders, not derived.

Notes on configuration, templating and piping (`crates/igv-cli/src/{config,output,pipe}.rs`, `crates/igv-command/src/template.rs`, `crates/igv-app/src/userconf.rs`): igv reads its own config only (embedded per-format defaults from `crates/igv-cli/configs/config.d`, then next to the binary, `/etc/igv`, `%APPDATA%\igv` or `$XDG_CONFIG_HOME/igv`); F3D's directories are read only with `--config=f3d`, because its `05_all.json` turns on grid/axes/overlays and plugin options. Config option names map through F3D's CLI-to-libf3d table and then `optmap`; options igv lacks (`load-plugins`, ...) are ignored at debug level. `coloring-mode=scivis` turns on scalar colouring, `direct` is igv's default. Command-line options beat config (including `--grid=false` / `=0` / `=no` / `=off` negation); `!` options beat the command line. Bindings are stored and wired into the window (`Drop` binds and interactively changed options are not). `{date}` uses local time on Windows and UTC elsewhere. `--force-reader` applies to both file arguments and stdin. `--output` templates support `{n}` uniqueness and `{frame}` / `{frame:W}` multi-frame animation export over snapshot/file groups. Interactive screenshots go to `%USERPROFILE%\Pictures\igv\{model}_{n}.png` (F3D uses `F3D`; `{app}` is `igv`). `--config=thumbnail` loads the embedded `thumbnail.d` profile plus any on-disk `thumbnail.json` / `thumbnail.d` overrides.

## Notes

1. **Counts vs plan.** `PLAN.md` says "about 106" options and "about 45" formats. The F3D docs list 130 options (verified: 130 `###` option headings in `03-OPTIONS.md`) and 52 format rows in `02-SUPPORTED_FORMATS.md`. Use 130 and 52 as the parity denominators and update the plan.
2. **Converter formats.** `Format` has 29 variants. Twenty-one F3D rows are marked `yes` (the VTK XML row only for `.vtp` and `.vtu`). `.pts` is routed to `Xyz` by extension, but `Xyz` is plain XYZ, not PTS, so the row is marked `no`.
3. **Phase 8 vs Phase 6.** Per your instruction, every unsupported format is phase 8. `PLAN.md` puts 3D Gaussian splats and volumes (DICOM, NRRD, MetaImage, VDB) in Phase 6, because they need new `Document` data. Splats are now read and rendered: 3DGS `.ply` on wgpu, with `.splat` and `.spz` read through the converter. The RTX path tracer composites splats analytically (EWA) for primary camera rays while tracing ellipsoid AABB BLAS with stochastic Gaussian alpha/shadow any-hit shaders for secondary reflections, refractions, GI, and soft shadows (noted in FrameMeta). Regular 3D image volumes (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`) and unstructured volume cells are rendered directly with `-v` on wgpu (notes 23, 29); DICOM and VDB remain todo.
4. **Doc-comment errors in `options.rs`: resolved.** The doc comments no longer cite non-F3D names (`crates/igv-scene/src/options.rs`):
   - `shadows` is documented as an igv extension with no F3D equivalent (line 149).
   - The `flow_*` options (animated flow dashes on line meshes, CLI `--flow-animation`, `--flow-array`,
     `--flow-speed`, `--flow-spacing`, `--flow-dash`, `--flow-time`) and `PbrMaterial.modulate_scalars` (used by the
     `lic` command) are igv extensions with no F3D equivalent.
   - `scalar_bar` cites `--coloring-scalar-bar` (line 185), `scalar_component` cites `--coloring-component` (line 172), and `scalar_range` cites `--coloring-range` (line 174).
5. **Default differences.** These are not parity bugs by themselves but affect image comparison:
   - Frame rate: 03 says 30.0; 05 says 60 FPS.
   - Resolution: F3D 1000x600; igv 1280x720.
   - Raytracing samples: F3D 5; igv 64.
   - Tone mapping: F3D's built-in default is off, but its shipped config (`05_all.json`) turns it on with Khronos neutral. igv defaults to Khronos neutral.
   - Point size: F3D model-specified; igv 3.0.
   - Background: F3D 0.2 in sRGB; igv stores linear, so the same number is a different colour.
6. **Colour space.** F3D colour options are sRGB. `RenderOptions` documents linear values. The conversion belongs at the CLI and command boundary. This is the source of the background default difference above.
7. **Final shader language.** Resolved: F3D GLSL runs unchanged (wrapped in a GLSL 450 fragment shader, translated by naga `glsl-in` to WGSL; `texture(source, uv)` is v-flipped to emulate OpenGL's bottom-left origin; `textureLod`/`texelFetch` are not remapped). It runs after the normal final pass on display-referred values, in the wgpu backend and its headless `--output` path. RTX output is read back, run through the same pass on a wgpu device (`WgpuRenderer::apply_final_shader`, called from `Session::render_frame`) and skipped with a warning where there is none. `time` is `RenderOptions.final_shader_time` (0 headless). Compile errors are returned as `RenderError::Unsupported`. Fixtures: `crates/igv-render-wgpu/tests/final_shaders/*.glsl`. Colour map notes: the nine bundled maps are F3D's own 256x1 PNGs embedded in the binary; colour names cover CSS basics and `f3d_*` only, not the full VTK list; only formats the `image` crate decodes are read (no slc/MR/CT/mhd/pic), so the row "Colour map image formats" stays todo.
8. **igv-only fields** (not in F3D 03): `edge_color`, `shadows`, `exposure`, `max_bounces`, `deterministic`, `seed`.
9. **igv-only commands** (not in F3D 07): `list_scene`, `set_visibility`, `get_camera`, `fit`, `pick`, `measure`, `history`, `replay`, `describe` (partly). Two names clash with F3D with different meanings: `set_camera` (vectors, not named views) and `clear` (scene, not console).
10. **Partial mappings marked todo.** `points_mode` (on/off only), `scalar_component` (no `-2` direct values originally; now mapped), `--camera-index` (stored, no scene cameras to select; note 17).
11. **Replace vs multiply.** `override_color`, `override_roughness` and `override_metallic` replace material values. F3D multiplies them with texture values. Revisit once textures exist in Phase 3.
12. **Repeated rows.** Ctrl+Y and Ctrl+Z appear under Bindings and Scene Hotkeys, counted once. C/S/Y appear under Bindings and Cycling Coloring, counted once. K appears under 2D Mode and Bindings, counted once. The F3D `add_files` command appears in both layers and is listed twice.
13. **USD.** `Usda` is the ASCII layer. Binary USD (`.usdc`, `.usdz`) is `UsdBinary`, read by the converter's own port in every build (no `native-cad` needed). igv binds `.usdz` texture paths to the package's members itself (`bind_usdz_textures`), flips V (USD `st` is bottom-up; checked against F3D with an asymmetric texture), and forces double-sided materials. The ASCII reader now reads UsdPreviewSurface materials and loose texture files resolve against the stage's directory. Teapot.usd (textured porcelain) still renders with a flat gold-brown colour instead of F3D's cream with flowers (mean dE 3.66, up from 2.21 when it rendered with a default material). Root cause (diagnosed 2026-11-20, a converter fault, not igv's V flip): the loaded scene has the material bound correctly (base-colour texture 0, metallic-roughness and occlusion texture 1, both 2048x2048) but the mesh has `uvs: None`. `igc_formats::usda::UsdaImporter::read_in` (`IronGeometryConverter/crates/igc-formats/src/usda.rs`, mesh loop ending near line 617) reads only `points`, `faceVertexCounts`, `faceVertexIndices` and the GeomSubset material ids; it never reads `primvars:st` (here a `texCoord2f[]` with `interpolation = "faceVarying"` and `primvars:st:indices = None`). With no UVs every texel lookup is (0,0), which is a gold-brown pixel, and the metallic-roughness texture's value there (metallic 1) adds the metal look. The fix belongs in the converter: set `names::UV` (`"uv"`) as a `Domain::Corner` attribute (igv's `igv-load` already unwelds Corner-domain `uv`; the binary reader does this in `igc-cad/src/usd/mesh.rs` near line 322), expanding `primvars:st:indices` when present and handling `vertex` interpolation. Once the converter supplies UVs, igv's existing V flip (USD `st` is bottom-up) applies and should be re-measured. Repro: load Teapot.usd (or any `.usda` with `texCoord2f[] primvars:st`) with `ConverterLoader` and check `scene.meshes[0].uvs.is_none()`.
14. **Plugin options.** `--load-plugins`, `--plugins-path` and `--scan-plugins` are `n/a` by design (principle 3 in `PLAN.md`: all readers live in IronGeometryConverter).
15. **Unlit colours.** Unlit materials (glTF `KHR_materials_unlit`, OBJ `illum 0`) are display-referred, as in VTK 9.6.2 and later. B-rep edges are drawn black.
16. **Camera views, light intensity and Ctrl gestures (branch `feat/camera-light-parity`).**
    - Named views follow F3D's `SetViewOrbit` in the environment frame of `--up` (`environment_frame`: right, forward = right x up, up). For +Y up that is front = +Z, right = +X, top = +Y looking with -Z up, isometric from (-1, 1, 1); for +Z up front = -Y, isometric from (-1, -1, 1). The camera is then fitted to the bounds, keeping the projection. The earlier `camera_view` put isometric on the +X side and used an arbitrary up for top and bottom; both are fixed.
    - `elevation` rotates eye and up rigidly about the view-right axis through the target. F3D keeps the up vector fixed and orthogonalises it (with an epsilon workaround at exactly +-90 degrees); the two agree for angles below 90 degrees and igv is well defined at 90. F3D also sets a temporary up for later orbits; igv's `orbit` always uses the camera up.
    - Light intensity: step sizes and the clamp at 0 are F3D's `IncreaseLightIntensity` (+0.01 below 0.5, +0.02 below 1, +0.05 below 5, +0.10 below 10, else +0.25, in whole percent). F3D scales only its lights; igv also scales the ambient light (default environment and `--hdri-ambient`), because igv's ambient term is part of its calibrated light kit. Default 1.0 renders identically to before. The RTX path tracer takes the factor through the previously unused `envDims.z` uniform.
    - Key conflicts: none. Keys 1 to 9 and L were unbound in igv except 5 (orthographic, as in F3D), so nothing moved. The digits also work with Ctrl or Shift held (F3D `Any`). Key O used to toggle orthographic as an igv extra; note 18 rebinds it.
    - Ctrl + left drag now rolls (it zoomed before); right drag still zooms. Ctrl + wheel and Ctrl + right drag use `zoom` with `anchor`: a perspective camera translates eye and target towards the point under the cursor on the focal plane (F3D `DollyToPosition`, which does not change the eye-target distance). F3D's version does not scale an orthographic view; igv's orthographic zoom with an anchor halves the height about the cursor.
17. **Interaction styles, middle click, zoom factor and camera index (branch `feat/camera-parity-2`).**
    - Styles: `RenderOptions.interaction_style` is `default`, `trackball` or `2d`. Trackball only changes the left drag: `orbit` with `trackball: true` (`Camera::orbit_trackball`) rotates about the focal point with no pole limit and turns the up vector, so the view can go upside down. It also becomes the `orbit` default when the style is trackball. Pure yaw is identical to the default style. F3D's trackball style is VTK's `vtkInteractorStyleTrackballCamera`, whose other gestures match the default ones.
    - 2D: left, middle and Shift + left drags pan; Ctrl + left drag no longer rolls; right drag and the wheel zoom; the default fit fraction is 1.0. `roll`, `elevation`, `azimuth` and `camera_view` (the commands behind F3D's `roll_camera`, `elevation_camera`, `azimuth_camera` and `set_camera`) fail with code `invalid_state`. Deviation: `orbit` and the CLI `--camera-azimuth-angle` / `--camera-elevation-angle` (which use it) still work in 2D, and switching to 2D does not refit the camera.
    - Middle click is a press and release without a drag (egui `button_clicked`). `center_camera` picks the surface point under the cursor and translates eye and focal point together so that point sits at the screen centre. Without Shift the translation stays in the view plane, so the focal distance is unchanged; with Shift the eye and focal point both move by the full offset to the point, which also moves the camera forward or backward. That reading of F3D's "hold Shift to allow forward or backward movement" is igv's own: F3D's source was not consulted. It does not orbit or change the view direction, and a click that misses the model does nothing. `center_camera` also takes a world `point`.
    - `--camera-zoom-factor` follows F3D's wording for the 2D default (1.0 instead of 0.9): the value replaces the 0.9 fit fraction. It applies when the camera is fitted (reset, `fit`, a named view, `--camera-direction`), not to `--camera-position`, which overrides it as in F3D. An orthographic camera scales its height by 0.9 / factor.
    - `--invert-zoom` flips the right-button drag (and Ctrl + right drag) only, as F3D documents; the wheel is unchanged.
    - `--camera-index` is partial: the option, CLI flag, config key and `scene.camera.index` set `RenderOptions.camera_index`, but `igc_geom::Document` has no cameras, so no camera is selected and the row stays todo. F3D also ignores the index when the file has no cameras. Selecting a glTF camera needs a converter-side `Document.cameras`.
    - K is bound in `key_action` (Ctrl + K, notifications, stays todo).
18. **Key rebinds and console (branch `feat/keys-console`).** F3D's `04-INTERACTIONS.md` and `07-COMMANDS.md` were not available as local copies; the semantics below come from the rows in sections 2 and 3 of this file.
    - Keys that moved. O was orthographic (5 still is). P was an opacity 0.5 toggle (Ctrl + P and Shift + P step the opacity by 0.05 instead, as F3D's `increase_opacity` and `decrease_opacity`; P itself is unbound). T cycled none, ACES, Khronos (now a toggle between none and Khronos; ACES is still available through `set_options`). F was fullscreen (now F11, the usual key). Ctrl + P was a screenshot (F12 remains). Esc quit when no console was open (now it shows or hides the console as in F3D; Ctrl + Q quits).
    - O cycles `RenderOptions.point_sprites` through none, sphere, gaussian, circle, stddev, bound and cross (`cycle_point_sprites`). F3D's own set of types may be smaller; igv cycles every type it renders, including `none`.
    - P is now bound to `cycle_blending` (see note 25).
    - Console. Tab completes the command word (igv commands, F3D script commands, `clear`, `exit`, `help`, aliases), the option name after `set`, `toggle`, `reset` and `print`, and `key=` parameter names from the command schema; several matches extend to the common prefix and are listed. Up and Down browse a 500-line history (de-duplicated against the previous line, and the unfinished line is kept as a draft). Lines are either igv syntax (`name`, `name key=value`, `name {json}`) or F3D syntax (`set render.grid.enable true`, `roll_camera 30`; run through `run_script`). `exit` and `stop_interactor` close the window. `help` lists the commands.
    - Deviations. The minimal console closes after Enter and has no scrollback (output is a toast; F3D's behaviour on Enter was not checked). Completion does not complete option values or file names, and does not complete inside a JSON object. `clear` means two things: in the console it is F3D's (clear the console); the igv JSON command `clear` still empties the scene, because agents already call it. An alias applies only to the first word of a line and is not stored across sessions. `alias` with one argument shows that alias and with none lists them (an igv extension). `Ctrl + K` toggles notifications.
19. **`--light-intensity` and f3d.glb.** `--light-intensity 2` leaves `reference/f3d/testing/data/f3d.glb` unchanged by design: its only material is `KHR_materials_unlit` with no emissive term (`f3d_glb_is_unlit`), so it is drawn from base colour alone and no light, kit or ambient, reaches it. F3D ignores lights for unlit materials the same way. Lit models such as `suzanne.stl` do brighten.
20. **Colouring arrays, fields and components (`igv-scene/src/coloring.rs`).** Arrays are listed alphabetically, as F3D does; the field defaults to points and `-c` selects cells. A named array that is missing on the requested field falls back to the other field (F3D is strict). An empty array name with no `-c` keeps the earlier point-first, else-cell choice. Component -1 is magnitude, -2 direct values, n >= 0 a component. Direct values are read as RGB (3 or 4 components) or luminance (1 or 2); igv-scene keeps no element type, so values above 1 are taken as 0..255, otherwise 0..1. Alpha is ignored and the values are treated as sRGB display colours. No scalar bar is drawn for direct values. The component cycle skips index 0 for 1-component arrays and skips direct values above 4 components (order inferred from F3D's documentation). The RTX backend ignores scalar colouring.
21. **File groups and `--reference` (`igv-command/src/filegroups.rs`, `reference.rs`).** Groups are built by pure functions: `single` makes one group per file, `all` one group, `dir` one per parent directory, and `--multi-file-regex` overrides the mode for files it matches (captures become `*`, so `part(\d+)` joins `foo-part1.xyz` and `foo-part2.xyz`). The first group loads at start-up and Left / Right step through the rest, wrapping. Differences from F3D: with the default `single` mode only the first file loads (as F3D; igv used to merge every file), the regex is Rust `regex` syntax, `--remove-empty-file-groups` treats a failed load as empty, and `add_files` still appends to the current group instead of regrouping. `--reference` uses mean SSIM like F3D's `vtkImageSSIM` but not its exact border and channel handling, so errors are close to, not identical to, F3D's; the 0.04 default keeps its meaning. F3D's `--reference` writes only the rendering on failure, and igv does the same, with no diff image. `igv-regress` keeps its delta-E metric for goldens.
22. **Scalar bar (`igv-render-wgpu/src/scalar_bar.rs`).** Laid out as F3D configures `vtkScalarBarActor` (`vtkF3DRenderer::ConfigureScalarBarActorForColoring`): a horizontal bar along the bottom of the view, low values on the left, the title `<array> (<component>)` (`Magnitude`, `Component #n`) above it and four value labels between the two, centred on the bar ends and thirds and printed with VTK's default `%-#6.3g` (`0.00`, `0.333`, `-161.`, `1.20e+04`). The range is the effective colouring range (`--coloring-range` or the automatic one). One `ScalarBarLayout` gives the GPU bar rectangle and the text anchors: the window draws the text with egui, offscreen frames (`--output`, goldens) burn it into the read-back image with a built-in 5 x 7 bitmap font (drawn for igv), in `--font-color` with a contrasting one-pixel outline. Differences: the text is an integer multiple of that font (about 2% of the shorter frame side times `--font-scale`, a little larger than F3D's), upright rather than F3D's bold italic title, and the bar has a thin dark border; component names stored in a file are not kept by igv-scene, so components are always `Component #n`; offscreen text is drawn after a final shader (F3D's final shader sees the bar text). The RTX backend draws no scalar bar.
23. **Volume rendering (`igv-scene/src/volume_render.rs`, `igv-render-wgpu/src/volume.rs`, `shaders/volume.wgsl`).** F3D renders 3D image data with `vtkSmartVolumeMapper`; igv renders both regular 3D image volumes (`Scene::image_volumes`, loaded from `.vti`, `.mhd`/`.mha`, and `.nrrd`/`.nhdr` with zero-resampling GPU 3D texture upload when within `volume_resolution` or trilinear downsampling when larger) and unstructured tetrahedra (`Scene::volumes`, VTK unstructured grids resampled onto a regular grid up to `volume_resolution`, default 192) via GPU ray marching. As in F3D: `-v` forces colouring with the first array, colour comes from the colormap over the colouring range, opacity from the opacity map over the same range (default ramp `0,0,1,1`, `-i` uses `1 - opacity`), unshaded with linear interpolation, and V / I toggle it. For regular image volumes, the auto-generated 6-face outer boundary surface (`ImageVolume::shell_mesh`) is hidden automatically while `-v` is active so the interior is visible immediately; derived slices, streamlines, and unstructured boundary meshes stay drawn so they combine with the volume. Differences: DICOM and OpenVDB are not read yet; the opacity unit distance (VTK `ScalarOpacityUnitDistance`, one world unit) defaults to a quarter of the volume's diagonal so the look does not depend on the model's units (`volume_unit_distance` sets it), and the opacity per unit distance is capped at 0.9999; direct scalars (`-y -2`) fall back to the magnitude; with translucent meshes the volume is one layer of the weighted blended OIT; the RTX backend does not draw volumes (F3D also gives ray tracing precedence).
24. **Offscreen overlay text (`igv-scene/src/text.rs`, `igv-render-wgpu/src/axes_grid.rs`, `igv-command/src/overlay.rs`).** Offscreen frames burn text into the read-back image with the 5 x 7 bitmap font of note 22 at an integer scale (one font pixel per 400 frame pixels of the shorter side, times `--font-scale`): the scalar bar (note 22), the `--axes-grid` labels and the `-n` file name, in `--font-color`, after any final shader. Axes grid: each axis's six tick values and its name sit on one silhouette edge of the bounding box, the one of the two back-face silhouette edges parallel to the axis that is lower on screen (left for an edge running up the screen), so they are at gridline ends and outside the model; the text boxes are pushed out across the edge until they clear it, and the name goes beyond its ticks (`place_labels`, shared with the window's egui text). Tick values use the fewest decimals that write the step; names are `X`, `Y`, `Z` (F3D's `vtkGridAxesActor3D` titles are `X Axis`, `Y Axis`, `Z Axis` and its labels follow VTK's own placement), drawn about 1.5 times the tick size, on the `--backdrop-color` box like the window. File name: the window's text (`name`, `name (+N more)` for several files, `(no file)`), centred at the top on the backdrop box as F3D's `vtkF3DImguiActor::RenderFileName` (the window shows it in its top-left info panel instead), stamped by `Session::render_frame` for any backend and dropped by the minimal screenshot. Window-only text that offscreen frames still lack: the HDRI file name, metadata, FPS, notifications, the cheat sheet and console; the axes triad (`-x`) has no X/Y/Z letters in either.
25. **M5/M7 rendering & UI parity batch (blending modes, bokeh blur, depth display, HDRI rotation & cache, transforms, unlit, axis colours, hierarchy, agent diffs).**
    - Translucency blending (`-p` / `--blending`, `cycle_blending`, key P): `none` draws translucent surfaces with standard premultiplied alpha without sorting; `ddp` (igv default) runs weighted blended OIT (McGuire & Bavoil) so existing scenes stay order-independent in a single pass; `sort` and `sort_cpu` sort translucent instances back-to-front by view-space centre depth (`sort_cpu` also switches Gaussian splat sorting to CPU); `stochastic` discards fragments against interleaved gradient noise (seeded by `seed` in deterministic mode) with opaque depth writes. Every approximation is recorded in `FrameMeta.approximations`.
    - Background blur (`-u` / `--blur-background`, `--blur-coc`, key U): ports F3D's two-pass hexagonal bokeh blur (`vtkF3DHexagonalBokehBlurPass`, `fs_bokeh_dir` + `fs_bokeh_rhomboid` in `shaders/post.wgsl`) over the HDRI skybox in wgpu before scene geometry is rendered over it.
    - Depth display (`--display-depth`, `shaders/display_depth.wgsl`): renders opaque depth to reverse-Z, maps `1.0 - z_rev` to `[0, 1]` (0 near, 1 far/background matching OpenGL/F3D), and displays grayscale or the active colormap when `--scalar-coloring` is enabled.
    - HDRI rotation & on-disk cache: `--hdri-rotation`, `rotate_hdri`, and `Shift + right drag` rotate the environment about the scene up axis in wgpu and RTX; prefiltered SH9 + GGX cubemap mips are cached under `%LOCALAPPDATA%\igv\hdri_cache` (`$XDG_CACHE_HOME/igv/hdri_cache`, `~/Library/Caches/igv/hdri_cache`) in `IGVHDRI1` binary files keyed by canonical path, size, mtime and parameters (`IGV_NO_HDRI_CACHE` disables caching).
    - Global UV transform & unlit override: `--textures-transform` accepts 9-element 3x3 matrices or F3D `scale:...;translation:...;angle:...` syntax and composes with per-texture `KHR_texture_transform` in wgpu and RTX; `--unlit` overrides every material to unlit display-referred shading in wgpu and RTX.
    - Axis colours, scene hierarchy & agent scene diffs: `--x-color`, `--y-color`, `--z-color` tint the triad and (when set) the ground grid's world origin axes; `--scene-hierarchy` (Shift + H) opens an interactive egui hierarchy window whose visibility checkboxes dispatch `set_visibility` through `Session::execute`; `igv-agent` attaches compact `scene_diff` records to mutating MCP/JSON-RPC responses whenever `scene.revision` advances.
26. **TAA, native file dialog, interaction logs & RTX rough transmission/absorption.**
    - TAA (`-a taa`, `cycle_anti_aliasing`, key A): applies centered Halton(2,3) subpixel projection jitter (`fs_taa` in `shaders/post.wgsl`) and blends frames in linear light into ping-pong history targets (`TaaState`). Window mode converges progressively over 16 samples whenever camera/scene/options settle (resetting immediately on change so motion has no ghosting); offscreen renders run 8 deterministic jittered samples and advance the stochastic noise seed per sample so `-p stochastic -a taa` smooths stochastic transparency cleanly.
    - Native file dialog (`open_file_dialog`): `igv-app/src/dialog.rs` calls Win32 `GetOpenFileNameW` (`comdlg32`, multi-select) on Windows, `osascript` on macOS, and `zenity`/`kdialog` on Linux with zero extra crates, wired via `Session::set_file_dialog` and routed through current file grouping (`add_path` + `load_file_group`).
    - Interaction test logs (`--interaction-test-record`, `--interaction-test-play`): `igv-command/src/interact_log.rs` records executed interactive commands as portable line-flushed JSONL (`{"command":...,"params":...}`) and plays back both JSONL logs and plain F3D command-script lines headlessly (`--output` / `--reference`) or after startup in the window.
    - RTX rough transmission & Beer-Lambert volume absorption: `PbrMaterial` carries `KHR_materials_volume` fields (`attenuation_color`, `attenuation_distance`, `thickness`), loaded from converter extras in `igv-load/src/material.rs`. `igv-render-rtx` samples GGX VNDF microfacet normals for rough dielectrics (`roughness > 0.01`, keeping smooth glass bit-identical and passing the 0.5 white furnace test at `0.5026`) and attenuates rays travelling inside a transmissive medium by `exp(-sigma_a * t)` where `sigma_a = -ln(attenuation_color) / attenuation_distance`.
27. **Animation progress & frame export, RTX secondary-ray Gaussian splats & wgpu frustum culling.**
    - `--animation-progress` & `{frame}` export: `RenderOptions.animation_progress` (`ui.animation_progress`, CLI `--animation-progress`) renders an egui bottom progress bar in the window tracking the current snapshot/file-group position and solver time (offset above the scalar bar when both are visible). Headless `--output` detects `{frame}` / `{frame:W}` placeholders (`template::has_frame_placeholder`), steps through the snapshot/file-group timeline from `--animation-time` (or frame 0) while preserving the camera, and writes one PNG per frame.
    - RTX secondary-ray Gaussian splats: each `SplatData` geometry builds a tight rotated-ellipsoid AABB BLAS (with `NO_DUPLICATE_ANY_HIT_INVOCATION` so any-hit shaders run) and uploads `GpuSplat` descriptors on binding 15 (`textures[]` shifted to binding 16 to stay the highest variable-count binding). Primary rays (`it == 0`) trace mask `0x01` (meshes and points only) so primary splats retain crisp analytic EWA compositing; secondary bounce and shadow rays trace mask `0xFF`, hitting splat TLAS instances (`mask = 0x02`) via `splats.rint` (peak-response ray-ellipsoid intersection), `splats_any.rahit` / `splats_shadow.rahit` (stochastic Gaussian opacity test), and `splats.rchit` (linear DC radiance). Verified by `igv-render-rtx/tests/splats.rs` (mirror reflection, soft shadow, glass refraction) and golden `rtx_splat_mirror`.
    - Per-instance view-frustum culling (`igv-render-wgpu`): `MeshGpu` and `PointsGpu` cache local-space AABBs at upload; `Frustum::from_proj` extracts the six reverse-Z clip planes in `f64` (perspective and orthographic) and applies a conservative Arvo view-space AABB test per instance, skipping off-screen meshes, lines, edges and points from main/OIT/AO passes while preserving off-screen opaque shadow casters in `shadow_runs`.
28. **Physicality M9 integration, field status hatching, rendering precedence, `thumbnail.d`, and Windows stack reserve.**
    - Physicality field status (`igv-render-wgpu`, `FLAG_SCALAR_UNCERTIFIED`): when the active scalar array carries `scene.metadata["field.<name>.status"]` with any value other than `"certified"`, `mesh.wgsl` desaturates the colour by 35% and overlays 45-degree screen-space hatching stripes, noting the status in `FrameMeta.approximations`.
    - Geometric annotations & caveat banners (`igv-scene`, `igv-render-wgpu`, `igv-render-rtx`, `igv-app`, `igv-physicality`): `Scene` now carries world-space `annotations` and top warning `banners`, stamped into offscreen frames via `igv_scene::text::stamp_scene_overlays` and drawn via egui in the window. `igv-physicality::add_findings_to_scene` turns `Finding`s (`Point`, `Node`, `WitnessPair`, `PathSample`, `Tag`, `Time`) into 3D marker/witness lines, projected annotations, and caveat banners.
    - Shared wgpu device, `viz.*` forwarding, & VTU/glTF interchange (`igv-physicality`, `igv-load`): `PhysicalityRenderer::from_wgpu_device` and `render_to_wgpu_view` embed IGV directly on `physicality-gui`'s shared wgpu device; `VizToolBridge` exposes `viz.load_scene`, `viz.add_findings`, `viz.snapshot`, and every `igv-command` command under `viz.<name>` from one schema; `igv-load/src/physicality.rs` extracts Physicality VTU XML field attributes/`provenance_caveats` and glTF `extras.physicality` provenance and banners automatically on load.
    - Rendering precedence & `--config=thumbnail`: active volume rendering in `igv-render-wgpu` suppresses `--point-sprites` (matching F3D's ray tracing > volume > point sprites hierarchy); `crates/igv-cli/configs/thumbnail.d/10_igv_thumbnail.json` ships embedded for `--config=thumbnail`; `crates/igv-cli/build.rs` sets `/STACK:8388608` on MSVC builds so debug desktop launches never overflow Windows's 1 MiB default main stack.
29. **Direct regular 3D image volumes (`.vti`, `.mhd`/`.mha`, `.nrrd`/`.nhdr`) & F3D animation support levels.**
    - `igv_scene::ImageVolume` (`Scene::image_volumes`) stores regular 3D grids (`dims`, `origin`, `spacing`, `scalars`, optional `shell_mesh`) alongside `Scene::volumes`; `image_volume_grid` copies directly when dimensions fit `volume_resolution` and trilinearly downsamples when larger (supporting both point and cell arrays). `igv-render-wgpu` uploads `ImageVolume` directly to the `Rg16Float` 3D texture (sync and background worker) and hides `shell_mesh` instances automatically whenever volume rendering is active.
    - `igv-load` implements native readers for MetaImage (`.mhd`/`.mha`, `LOCAL` + sibling raw, ASCII/binary, zlib), NRRD (`.nrrd`/`.nhdr`, `NRRD0001`..`NRRD0005`, `raw`/`ascii`/`gzip`, `little`/`big`, 2D RGB images + 3D volumes), and VTK XML ImageData (`.vti`, ASCII/binary/appended raw & base64, `vtkZLibDataCompressor` split-base64 headers, `UInt32`/`UInt64` headers, `PointData`/`CellData` with active `Scalars="..."` ordering), all wired into `--list-readers`, `--force-reader`, `.vtm` manifests, stdin piping (`igv -`), and the native file dialog.
    - `igv_scene::AnimationSupport` (`none`/`unique`/`single`/`multi`) is populated on every `FormatInfo` (matching F3D `02-SUPPORTED_FORMATS.md`) and `mixed_animation_support_warning` emits a warning to logs, `scene.provenance`, and `open` JSON (`animation_warning`) whenever a multi-file group mixes `SINGLE` and non-`SINGLE` animated files.
30. **Structured VTK XML (`.vtr`/`.vts`), DICOM (`.dcm`), Quake MDL (`.mdl`), and Lidar/Point Clouds (`.pts`/`.ptx`/`.las`).**
    - `igv-load/src/vti.rs` now handles all three structured VTK XML types (`ImageData` `.vti`, `RectilinearGrid` `.vtr`, `StructuredGrid` `.vts`) with both `vtkZLibDataCompressor` and `vtkLZMADataCompressor` (`lzma-rs`, already in `Cargo.lock`), fixing exact-block-multiple `last_block_size == 0` headers; `.vtr` and `.vts` emit both outward-wound outer boundary meshes and tetrahedralized `VolumeMesh` cells (`Scene::volumes`) for `-v` volume rendering and CFD filters, completing 100% of the VTK XML row (`.vtp`, `.vtu`, `.vtr`, `.vti`, `.vts`, `.vtm`).
    - `igv-load/src/dicom.rs` reads Part-10 and raw uncompressed DICOM (`.dcm`) in Explicit/Implicit VR LE and Explicit VR BE, 8/16-bit signed/unsigned `MONOCHROME1`/`MONOCHROME2`/`RGB`, `RescaleSlope`/`Intercept`, `PixelSpacing`, and multi-frame 3D `ImageVolume` stacks, completing 100% of Medical formats (`DICOM`, `NRRD`, `MetaImage`).
    - `igv-load/src/mdl.rs` reads Quake 1 `IDPO` v6 `.mdl` models with single/group skins, `QuakeMDL.skin_index` reader option, Quake 256-color palette decoding, seam UV splitting, outward CCW winding, and `MorphBinding` + named `AnimationClip` tracks (`AnimationSupport::Single`).
    - `igv-load/src/pointcloud.rs` reads `.pts` (count-header ASCII), `.ptx` (Leica Cyclone multi-scan registered grids with 4x4 transforms), and uncompressed ASPRS `.las` 1.0–1.4 (preserving UTM precision via `PointData::origin`, linear RGB `colors`, `Intensity`, `Classification`, and `NormalizedColor`). All formats wire into `--list-readers`, `--force-reader`, stdin piping/sniffing (`pipe.rs`), `10_igv_formats.json`, and the native file dialog.
31. **PDAL binary lidar (`.bpf`, `.bin`, `.csd`, `.qi`, `.sbet`), CityGML (`.gml`), VRML 2.0 (`.wrl`), and DirectX (`.x`).**
    - `igv-load/src/lidar_bin.rs` adds native readers for NGA `.bpf` (v1–v3, raw/zlib, interleaved/non-interleaved), TerraScan `.bin` (`CXYZ` magic-guarded so non-TerraScan `.bin` files still return `UnsupportedFormat`), Optech `.csd` (airborne pulse projection into local metric ENU), NASA ATM `.qi` (10/12/14-word BE/LE), and Applanix `.sbet` (17-double trajectory records with `GpsTime`), covering 8 of F3D's 9 PDAL formats.
    - `igv-load/src/citygml.rs` triangulates arbitrary 3D CityGML `<Polygon>` rings on their Newell plane via ear clipping with `X3DMaterial` lookup and `f64` UTM origin centering; `igv-load/src/vrml.rs` parses VRML 2.0/97 scene graphs (`DEF`/`USE`, `Transform`, `Group`/`Switch`/`LOD`, `Material`, `ImageTexture`, `IndexedFaceSet`, and `Box`/`Sphere`/`Cylinder`/`Cone`); `igv-load/src/directx.rs` parses ASCII `xof txt` `Frame` hierarchies, `Mesh`/`MeshNormals`/`MeshTextureCoords`/`MeshMaterialList`, `SkinWeights` (wired into `Scene::skins` for LBS + `--armature`), and `AnimationSet`/`AnimationKey` (`AnimationSupport::Single`). All 8 formats wire into `--list-readers`, `--force-reader`, stdin sniffing, `10_igv_formats.json`, and the native file dialog.
