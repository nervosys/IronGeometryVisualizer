//! Render options. Names follow F3D's command-line options where one exists (see `docs/F3D_PARITY.md`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AntiAliasing {
    None,
    #[default]
    Fxaa,
    /// Supersampling (render at 2x and downsample).
    Ssaa,
    /// Temporal anti-aliasing (Halton(2,3) subpixel jitter + progressive accumulation).
    Taa,
}

/// Translucency blending mode (F3D `-p`, `--blending`, key P and `cycle_blending`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendingMode {
    /// Standard unsorted alpha blending (F3D `--blending=none`).
    None,
    /// Order-independent translucency (weighted blended OIT; F3D `-p` / `--blending=ddp`, igv's default).
    #[default]
    Ddp,
    /// Back-to-front sorted translucency (GPU radix sort for splats, view-depth sort for translucent meshes).
    Sort,
    /// Back-to-front sorted translucency using the CPU sort path for splats and translucent meshes.
    SortCpu,
    /// Stochastic screen-door transparency (alpha-hashed depth-tested discard).
    Stochastic,
}

impl BlendingMode {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "" | "ddp" => Self::Ddp,
            "sort" => Self::Sort,
            "sort_cpu" | "sort-cpu" => Self::SortCpu,
            "stochastic" => Self::Stochastic,
            _ => return None,
        })
    }

    /// Cycle none -> ddp -> sort -> sort_cpu -> stochastic -> none (F3D P key).
    pub fn next(self) -> Self {
        match self {
            Self::None => Self::Ddp,
            Self::Ddp => Self::Sort,
            Self::Sort => Self::SortCpu,
            Self::SortCpu => Self::Stochastic,
            Self::Stochastic => Self::None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ddp => "ddp",
            Self::Sort => "sort",
            Self::SortCpu => "sort_cpu",
            Self::Stochastic => "stochastic",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapping {
    /// Clamp only (F3D `--tone-mapping=false`).
    None,
    Aces,
    /// Khronos PBR Neutral: F3D's tone mapping (VTK `NeutralPBR`). The default, as in F3D's shipped config.
    #[default]
    Khronos,
}

/// Point sprite type (F3D `--point-sprites`).
///
/// `None` keeps the pre-sprite behaviour: point sets (and mesh vertices when `points_mode` is on) are drawn as flat
/// round discs `point_size` pixels wide. Any other value draws point sets and mesh vertices (it implies
/// `points_mode`) as F3D-style sprites whose size is `point_sprites_size` (scaled by the scene diagonal unless
/// `point_sprites_absolute_size`), shaped per type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointSprites {
    #[default]
    None,
    Sphere,
    Gaussian,
    Circle,
    Stddev,
    Bound,
    Cross,
}

impl PointSprites {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            // F3D's implicit value for a bare `-o`.
            "" | "sphere" => Self::Sphere,
            "gaussian" => Self::Gaussian,
            "circle" => Self::Circle,
            "stddev" => Self::Stddev,
            "bound" => Self::Bound,
            "cross" => Self::Cross,
            _ => return None,
        })
    }

    /// The next type in the cycle none, sphere, gaussian, circle, stddev, bound, cross, none.
    pub fn next(self) -> Self {
        match self {
            Self::None => Self::Sphere,
            Self::Sphere => Self::Gaussian,
            Self::Gaussian => Self::Circle,
            Self::Circle => Self::Stddev,
            Self::Stddev => Self::Bound,
            Self::Bound => Self::Cross,
            Self::Cross => Self::None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Sphere => "sphere",
            Self::Gaussian => "gaussian",
            Self::Circle => "circle",
            Self::Stddev => "stddev",
            Self::Bound => "bound",
            Self::Cross => "cross",
        }
    }
}

/// Up direction of the model (F3D `--up`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpAxis {
    #[serde(rename = "+x")]
    PosX,
    #[serde(rename = "-x")]
    NegX,
    #[default]
    #[serde(rename = "+y")]
    PosY,
    #[serde(rename = "-y")]
    NegY,
    #[serde(rename = "+z")]
    PosZ,
    #[serde(rename = "-z")]
    NegZ,
}

impl UpAxis {
    pub fn vector(self) -> [f64; 3] {
        match self {
            Self::PosX => [1.0, 0.0, 0.0],
            Self::NegX => [-1.0, 0.0, 0.0],
            Self::PosY => [0.0, 1.0, 0.0],
            Self::NegY => [0.0, -1.0, 0.0],
            Self::PosZ => [0.0, 0.0, 1.0],
            Self::NegZ => [0.0, 0.0, -1.0],
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "+x" | "x" => Self::PosX,
            "-x" => Self::NegX,
            "+y" | "y" => Self::PosY,
            "-y" => Self::NegY,
            "+z" | "z" => Self::PosZ,
            "-z" => Self::NegZ,
            _ => return None,
        })
    }
}

/// Interaction style (F3D `-k`, `--interaction-style`, the K key and `cycle_interactor_style`).
///
/// `Default` orbits about the focal point with the up direction kept fixed. `Trackball` rotates freely (the up
/// direction turns with the camera). `TwoD` disables rotation: left and middle drags pan, and the default fit
/// fraction is 1.0 instead of 0.9.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InteractionStyle {
    #[default]
    #[serde(rename = "default")]
    Default,
    #[serde(rename = "trackball")]
    Trackball,
    #[serde(rename = "2d")]
    TwoD,
}

impl InteractionStyle {
    pub const ALL: [InteractionStyle; 3] = [Self::Default, Self::Trackball, Self::TwoD];

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|v| v.name() == s.trim().to_ascii_lowercase())
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Trackball => "trackball",
            Self::TwoD => "2d",
        }
    }

    /// The next style in F3D's cycle: default, trackball, 2d.
    pub fn next(self) -> Self {
        match self {
            Self::Default => Self::Trackball,
            Self::Trackball => Self::TwoD,
            Self::TwoD => Self::Default,
        }
    }
}

/// F3D `--backface-type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackfaceType {
    Visible,
    Hidden,
}

impl BackfaceType {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "visible" => Some(Self::Visible),
            "hidden" => Some(Self::Hidden),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Visible => "visible",
            Self::Hidden => "hidden",
        }
    }
}

/// Gaussian splats burning: a front spreads from `at`, the splats behind it turn into outlines and then embers, and
/// [`Burn::RETURN`] seconds later a second front puts them back.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Burn {
    /// World position it starts at.
    pub at: [f64; 3],
    /// Which way embers rise.
    pub up: [f64; 3],
    /// How far it spreads, in world units.
    pub reach: f32,
    /// Seconds since it started.
    pub age: f32,
}

impl Burn {
    /// How many are drawn at a time.
    pub const MAX: usize = 2;
    /// When the way back starts, in seconds.
    pub const RETURN: f32 = 5.0;
    /// When everything is as it was, in seconds.
    pub const DURATION: f32 = 10.1;
}

/// How the camera moves while a frame is taken, for motion blur and rolling shutter in one picture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Motion {
    /// Where the camera was a unit of time ago.
    pub from: crate::Camera,
    /// How long each row gathers light, in those units.
    pub exposure: f32,
    /// How long after the first row the last one starts.
    pub readout: f32,
}

/// Everything that affects how a frame looks, apart from the scene and camera.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    /// Linear RGBA background (F3D `--background-color`, which is sRGB: the CLI converts).
    pub background: [f32; 4],
    /// F3D `--grid`.
    pub grid: bool,
    /// F3D `--axis`.
    pub axes: bool,
    /// F3D `--x-color` (`ui.x_color`), linear RGB. `None` uses the default axis red.
    pub x_color: Option<[f32; 3]>,
    /// F3D `--y-color` (`ui.y_color`), linear RGB. `None` uses the default axis green.
    pub y_color: Option<[f32; 3]>,
    /// F3D `--z-color` (`ui.z_color`), linear RGB. `None` uses the default axis blue.
    pub z_color: Option<[f32; 3]>,
    /// F3D `--grid-unit` (`render.grid.unit`): size of one major grid square in world units. `None` picks one from
    /// the scene size.
    pub grid_unit: Option<f32>,
    /// F3D `--grid-subdivisions` (`render.grid.subdivisions`, default 10): minor lines per major square (at least 2).
    pub grid_subdivisions: u32,
    /// F3D `--grid-color` (`render.grid.color`), linear RGB. `None` (igv default) picks a light or dark grey that
    /// contrasts with the background; F3D's own default is black.
    pub grid_color: Option<[f32; 3]>,
    /// F3D `--grid-absolute` (`render.grid.absolute`): put the grid on the world origin plane instead of under the
    /// model.
    pub grid_absolute: bool,
    /// F3D `--grid-reflection` (`render.grid.reflection`, default 0): strength in [0, 1] of the model's reflection in
    /// the grid plane. Offscreen renders only (the window does not draw it).
    pub grid_reflection: f32,
    /// F3D `--axes-grid` (`render.axes_grid`): gridlines on the back faces of the model's bounding box (VTK cube
    /// axes style) with tick values and axis names.
    pub axes_grid: bool,
    /// F3D `-z`, `--fps` (`ui.fps`): FPS counter overlay (window only).
    pub fps: bool,
    /// F3D `-n`, `--filename` (`ui.filename`): file name overlay (window, and offscreen frames at the top centre).
    pub filename: bool,
    /// F3D `-m`, `--metadata` (`ui.metadata`): scene metadata overlay (window only).
    pub metadata: bool,
    /// F3D `--hdri-filename` (`ui.hdri_filename`): HDRI file name overlay (window only).
    pub hdri_filename: bool,
    /// F3D `--scene-hierarchy` (`ui.scene_hierarchy`): interactive scene tree overlay with visibility checkboxes (window only).
    pub scene_hierarchy: bool,
    /// F3D `--force-reader` (`scene.force_reader`): force a specific format/reader by name or extension, ignoring the file extension.
    pub force_reader: Option<String>,
    /// F3D `--notifications` (`ui.notifications.enable`): show notifications (toasts) at the bottom left. Errors always
    /// show (window only).
    pub notifications: bool,
    /// F3D `--font-file` (`ui.font_file`): TrueType or OpenType font for the overlay text (window only).
    pub font_file: Option<String>,
    /// F3D `--font-scale` (`ui.font_scale`): overlay text scale (window, and the offscreen scalar bar, axes grid and
    /// file name text).
    pub font_scale: f32,
    /// F3D `--font-color` (`ui.font_color`): overlay text colour, sRGB as written (window and offscreen text).
    pub font_color: [f32; 3],
    /// F3D `--backdrop-color` (`ui.backdrop.color`): colour behind overlay text, sRGB as written (window, and the
    /// offscreen axes grid and file name text).
    pub backdrop_color: [f32; 3],
    /// F3D `--backdrop-opacity` (`ui.backdrop.opacity`): opacity of the backdrop (window, and the offscreen axes grid
    /// and file name text).
    pub backdrop_opacity: f32,
    /// F3D `--dpi-aware` (`ui.dpi_aware`): scale the initial window size by the display scale factor. Overlay text is
    /// always scaled by it (window only).
    pub dpi_aware: bool,
    /// F3D `--loading-progress` (`ui.loader_progress`): show a progress bar while loading (window only).
    pub loader_progress: bool,
    /// F3D `--animation-progress` (`ui.animation_progress`): show an animation progress bar (window only).
    #[serde(default)]
    pub animation_progress: bool,
    /// F3D `--edges`.
    pub edges: bool,
    /// F3D `--armature` (`render.armature.enable`): draw skeleton bone lines over skinned meshes.
    pub armature: bool,
    /// Edge colour, linear RGB.
    pub edge_color: [f32; 3],
    /// F3D `--point-size`, in pixels.
    pub point_size: f32,
    /// Draw only the sweeps of a recorded cloud from the last seconds up to the time shown, and at least the newest one
    /// (0 = just that one). Clouds with a time per point are cut into sweeps for it. `None` draws all points.
    #[serde(default)]
    pub point_history: Option<f32>,
    /// F3D `--line-width`, in pixels.
    pub line_width: f32,
    /// Render mesh vertices as legacy flat discs (implied on by any `point_sprites` other than `none`).
    pub points_mode: bool,
    /// F3D `--point-sprites`. `None` (default) is the legacy flat disc controlled by `point_size`.
    pub point_sprites: PointSprites,
    /// F3D `--point-sprites-size` (default 10): sprite radius is this times 0.001 of the scene diagonal.
    pub point_sprites_size: f32,
    /// F3D `--point-sprites-absolute-size`: `point_sprites_size` is a radius in world units.
    pub point_sprites_absolute_size: bool,
    /// F3D `--normal-glyphs`: the CLI adds arrow glyphs along the vertex normals of every mesh it loads (the
    /// `glyphs` command with `normals`). Renderers ignore it.
    pub normal_glyphs: bool,
    /// F3D `--normal-glyphs-scale`: multiplier on the default glyph size (longest arrow = 5% of the mesh bounds
    /// diagonal).
    pub normal_glyphs_scale: f32,
    /// F3D `--up`.
    pub up: UpAxis,
    /// F3D `--ambient-occlusion`.
    pub ambient_occlusion: bool,
    /// F3D `--light-intensity` (`render.light.intensity`, default 1): scales the light kit and the HDRI ambient light.
    pub light_intensity: f32,
    /// F3D `--camera-zoom-factor`: the fraction of the viewport the fitted bounds fill when the camera is reset
    /// (F3D's autozoom is 0.9; 1.0 in 2D). `None` uses that default. Must be positive.
    pub camera_zoom_factor: Option<f64>,
    /// F3D `--camera-index`: scene camera index to use (from document `Scene::cameras`).
    pub camera_index: Option<u32>,
    /// F3D `--animation-indices`: document animation clip indices to play (`[0]` default, `[-1]` = all, `[]` = none).
    #[serde(default = "default_animation_indices")]
    pub animation_indices: Vec<i32>,
    /// Per-reader options set via `set_reader_option` or `-D Reader.option=value` (e.g. `OCCT.linear_deflection`,
    /// `OCCT.angular_deflection`, `OCCT.relative_deflection`, `OCCT.read_wire`, `STL.weld`).
    #[serde(default)]
    pub reader_options: std::collections::BTreeMap<String, String>,
    /// F3D `--invert-zoom`: invert the direction of the right-button zoom drag.
    pub invert_zoom: bool,
    /// F3D `-k`, `--interaction-style`.
    pub interaction_style: InteractionStyle,
    /// Key-light shadows (igv extension; F3D has no equivalent option).
    pub shadows: bool,
    /// F3D `--tone-mapping`.
    pub tone_mapping: ToneMapping,
    /// Exposure in stops.
    pub exposure: f32,
    /// F3D `--anti-aliasing`.
    pub anti_aliasing: AntiAliasing,
    /// F3D `-p`, `--blending` (`render.effect.blending.mode`): translucency blending mode.
    pub blending: BlendingMode,
    /// F3D `--hdri-file`: equirectangular HDR environment for image-based lighting.
    pub hdri_file: Option<String>,
    /// F3D `--hdri-skybox`: draw the HDRI as background.
    pub hdri_skybox: bool,
    /// F3D `--hdri-ambient`: light with the HDRI (true when an HDRI is given).
    pub hdri_ambient: bool,
    /// Horizontal rotation of the HDRI environment about the scene up axis, in degrees (F3D Shift + right drag).
    pub hdri_rotation: f32,
    /// F3D `-u`, `--blur-background` (`render.background.blur.enable`): hexagonal bokeh blur of the HDRI skybox.
    pub blur_background: bool,
    /// F3D `--blur-coc` (`render.background.blur.coc`, default 20): circle-of-confusion radius in pixels for `--blur-background`.
    pub blur_coc: f32,
    /// F3D `--display-depth` (`render.effect.display_depth`): render the opaque depth buffer as grayscale (or with the active colormap if `--scalar-coloring` is enabled).
    pub display_depth: bool,
    /// Ignore material colours and use a single colour (F3D `--color`), linear RGB.
    pub override_color: Option<[f32; 3]>,
    /// Override material metallic / roughness (F3D `--metallic`, `--roughness`).
    pub override_metallic: Option<f32>,
    pub override_roughness: Option<f32>,
    /// F3D `--opacity`.
    pub opacity: Option<f32>,
    /// F3D `--texture-base-color` (`model.material.texture.base_color`): image file that replaces every material's
    /// base colour texture (still multiplied by the colour factor).
    pub texture_base_color: Option<String>,
    /// F3D `--texture-material` (`model.material.texture.material`): ORM image (R occlusion, G roughness, B
    /// metallic) that replaces every material's occlusion and metallic-roughness textures.
    pub texture_material: Option<String>,
    /// F3D `--texture-emissive` (`model.emissive.texture`): image file that replaces every material's emissive
    /// texture.
    pub texture_emissive: Option<String>,
    /// F3D `--texture-normal` (`model.normal.texture`): tangent-space normal map that replaces every material's.
    pub texture_normal: Option<String>,
    /// F3D `--texture-matcap` (`model.matcap.texture`): matcap image. Surfaces are shaded only from it, by view-space
    /// normal; lights, IBL, shadows and AO are skipped.
    pub texture_matcap: Option<String>,
    /// F3D `--emissive-factor` (`model.emissive.factor`): linear RGB that replaces every material's emissive factor
    /// (it multiplies the emissive texture).
    pub emissive_factor: Option<[f32; 3]>,
    /// F3D `--normal-scale` (`model.normal.scale`): normal-map strength that replaces every material's.
    pub normal_scale: Option<f32>,
    /// F3D `--base-ior` (`model.material.base_ior`): index of refraction, 1.0 to 2.5, that replaces every material's
    /// (sets the dielectric specular reflectance).
    pub base_ior: Option<f32>,
    /// F3D `--checkerboard` (`model.checkerboard`): replace the base colour with a checkerboard in UV space (8 x 8
    /// squares per unit square), to inspect UVs.
    pub checkerboard: bool,
    /// F3D `--unlit` (`model.unlit`): override model lighting (`Some(true)` draws all surfaces unlit, `Some(false)` forces lit, `None` keeps each material's flag).
    pub unlit: Option<bool>,
    /// F3D `--textures-transform` (`model.textures_transform`): global 2x3 row-major affine UV transform applied before each material's per-slot transform.
    pub textures_transform: Option<[[f32; 3]; 2]>,
    /// F3D `--backface-type` (`render.backface_type`): `visible` draws back faces of every material, `hidden` culls
    /// them. `None` leaves each material's own double-sided setting.
    pub backface_type: Option<BackfaceType>,
    /// F3D `--scalar-coloring` + `--coloring-array`: colour by the named array (`None` = off). Empty string = first array.
    pub scalar_coloring: Option<String>,
    /// F3D `--coloring-component`: `None` (F3D's -1) = magnitude, `Some(n >= 0)` = that component, `Some(-2)` =
    /// direct scalars (values used as L, LA, RGB or RGBA colours). Normalise with [`crate::ColorComponent`].
    pub scalar_component: Option<i32>,
    /// F3D `--coloring-by-cells`: look for the colouring array on the cells instead of the points.
    pub coloring_by_cells: bool,
    /// F3D `--coloring-range`.
    pub scalar_range: Option<[f32; 2]>,
    /// Colour map spec: a built-in (`f3d` [default, black-red-yellow-white], F3D's bundled `cividis`, `cubehelix`,
    /// `gist_earth`, `hot`, `inferno`, `magma`, `plasma`, `seismic`, `viridis`, plus `turbo`, `coolwarm`),
    /// `file:<path, name or stem>` (F3D `--colormap-file`) or custom stops `val,color,val,color,...` (F3D `--colormap`).
    pub colormap: String,
    /// F3D `--colormap-discretization` (`model.scivis.discretization`): number of distinct colours (`None`, 0 = smooth).
    pub colormap_discretization: Option<u32>,
    /// F3D `--final-shader`: GLSL defining `vec4 pixel(vec2 uv)` (uniforms `source`, `resolution`, `time`), run last
    /// in the wgpu post pipeline. Ignored by the RTX backend.
    pub final_shader: Option<String>,
    /// Value of the final shader's `time` uniform, in seconds (0 for headless renders).
    pub final_shader_time: f32,
    /// Animated flow along line meshes (igv extension): dashes move along every line mesh (streamlines, field lines,
    /// pathlines) that carries a flow parameter array, towards increasing values, so with `integration time` they
    /// travel with the flow. Off by default; the window redraws continuously while it is on.
    pub flow_animation: bool,
    /// Flow parameter: a point array name, or a comma-separated preference list (each line mesh uses the first it
    /// has). `None` is `integration time,particle time,arc length`.
    pub flow_array: Option<String>,
    /// Dash periods per second of `flow_time`.
    pub flow_speed: f32,
    /// Distance between dash starts, in units of the flow parameter. `None`: one thirtieth of the scene diagonal in
    /// arc length, converted to each mesh's parameter units with its mean rate of change along the lines (a
    /// twentieth of the parameter range when that is unknown).
    pub flow_spacing: Option<f32>,
    /// Lit fraction of each dash period, in (0, 1].
    pub flow_dash: f32,
    /// Animation clock of the flow dashes, in seconds. The window advances it; headless renders use the value as set
    /// (0 by default, `--flow-time`), so a given time renders the same image.
    pub flow_time: f32,
    /// Gaussian splats burning down to embers and coming back, oldest first; the last two are drawn. The window
    /// advances their age and drops them when they are over (igv extension; not in the RTX backend).
    pub burns: Vec<Burn>,
    /// Clicking splats in the window starts a [`Burn`] there. Loading a camera walk turns it on.
    pub burn_on_click: bool,
    /// The look of a phone's lens and sensor, 0 to 1: distortion, colour fringes, glow around bright light, darker
    /// corners and grain (igv extension; not in the RTX backend).
    pub lens: f32,
    /// Blurs and slants the picture; the window sets it from `shutter` and `rolling_shutter` as the camera walks.
    pub motion: Option<Motion>,
    /// Seconds each row of a played frame is exposed.
    pub shutter: f32,
    /// Seconds between the first and the last row of a played frame.
    pub rolling_shutter: f32,
    /// F3D `--coloring-scalar-bar`: draw a scalar bar.
    pub scalar_bar: bool,
    /// F3D `-v`, `--volume` (`model.volume.enable`): direct volume rendering of the scene's volumes (tetrahedra),
    /// resampled onto a regular grid and ray marched. It forces colouring: without `scalar_coloring` the first array
    /// is used. Surfaces stay drawn (F3D hides them); hide the boundary with `set_visibility` to see inside.
    pub volume: bool,
    /// F3D `-i`, `--volume-inverse` (`model.volume.inverse`): invert the opacity function.
    pub volume_inverse: bool,
    /// F3D `--volume-opacity-map` (`model.scivis.opacity_map`): `value, opacity` pairs, values normalised to the
    /// colouring range. An empty map or an odd number of entries is the linear ramp `0,0,1,1`.
    pub volume_opacity_map: Vec<f32>,
    /// F3D `--volume-opacity-file`: image whose first row (first channel) is the opacity over the colouring range.
    /// Replaces `volume_opacity_map` when it can be read. Path, file name or stem, searched like colormap files.
    pub volume_opacity_file: Option<String>,
    /// Grid nodes along the longest side of the volume when it is resampled for volume rendering (igv; 8 to 512).
    pub volume_resolution: u32,
    /// Distance over which a sample's opacity applies (VTK `ScalarOpacityUnitDistance`), in world units (igv).
    /// `None` is a quarter of the volume's bounding box diagonal, so the look does not depend on the model's units;
    /// VTK and F3D use 1.
    pub volume_unit_distance: Option<f32>,
    /// F3D `--raytracing`: use the ray/path-tracing backend.
    pub raytracing: bool,
    /// F3D `--raytracing-samples`.
    pub raytracing_samples: u32,
    /// F3D `--raytracing-denoise`.
    pub raytracing_denoise: bool,
    /// Maximum path depth for the path tracer.
    pub max_bounces: u32,
    /// Fixed seeds and no temporal accumulation: equal inputs give equal images on the same backend and GPU.
    pub deterministic: bool,
    pub seed: u64,
}

fn default_animation_indices() -> Vec<i32> {
    vec![0]
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            // F3D's default background, sRGB 0.2, in linear.
            background: [0.0331, 0.0331, 0.0331, 1.0],
            grid: false,
            axes: false,
            x_color: None,
            y_color: None,
            z_color: None,
            grid_unit: None,
            grid_subdivisions: 10,
            grid_color: None,
            grid_absolute: false,
            grid_reflection: 0.0,
            axes_grid: false,
            fps: false,
            filename: false,
            metadata: false,
            hdri_filename: false,
            scene_hierarchy: false,
            force_reader: None,
            notifications: false,
            font_file: None,
            font_scale: 1.0,
            // F3D white (#F4F4F4) and F3D black (#141414).
            font_color: [0.957, 0.957, 0.957],
            backdrop_color: [0.078, 0.078, 0.078],
            backdrop_opacity: 0.9,
            dpi_aware: false,
            loader_progress: false,
            animation_progress: false,
            edges: false,
            armature: false,
            edge_color: [0.0, 0.0, 0.0],
            // F3D's generic importer draws points 10 px wide unless `--point-size` says otherwise.
            point_size: 10.0,
            point_history: None,
            line_width: 1.0,
            points_mode: false,
            point_sprites: PointSprites::None,
            point_sprites_size: 10.0,
            point_sprites_absolute_size: false,
            normal_glyphs: false,
            normal_glyphs_scale: 1.0,
            up: UpAxis::PosY,
            ambient_occlusion: false,
            light_intensity: 1.0,
            camera_zoom_factor: None,
            camera_index: None,
            animation_indices: default_animation_indices(),
            reader_options: std::collections::BTreeMap::new(),
            invert_zoom: false,
            interaction_style: InteractionStyle::Default,
            shadows: false,
            tone_mapping: ToneMapping::Khronos,
            exposure: 0.0,
            anti_aliasing: AntiAliasing::Fxaa,
            blending: BlendingMode::Ddp,
            hdri_file: None,
            hdri_skybox: false,
            hdri_ambient: true,
            hdri_rotation: 0.0,
            blur_background: false,
            blur_coc: 20.0,
            display_depth: false,
            override_color: None,
            override_metallic: None,
            override_roughness: None,
            opacity: None,
            texture_base_color: None,
            texture_material: None,
            texture_emissive: None,
            texture_normal: None,
            texture_matcap: None,
            emissive_factor: None,
            normal_scale: None,
            base_ior: None,
            checkerboard: false,
            unlit: None,
            textures_transform: None,
            backface_type: None,
            scalar_coloring: None,
            scalar_component: None,
            coloring_by_cells: false,
            scalar_range: None,
            colormap: "f3d".into(),
            colormap_discretization: None,
            final_shader: None,
            final_shader_time: 0.0,
            flow_animation: false,
            flow_array: None,
            flow_speed: 0.5,
            flow_spacing: None,
            flow_dash: 0.35,
            flow_time: 0.0,
            burns: Vec::new(),
            burn_on_click: false,
            lens: 0.0,
            motion: None,
            shutter: 0.0,
            rolling_shutter: 0.0,
            scalar_bar: false,
            volume: false,
            volume_inverse: false,
            volume_opacity_map: vec![0.0, 0.0, 1.0, 1.0],
            volume_opacity_file: None,
            volume_resolution: 192,
            volume_unit_distance: None,
            raytracing: false,
            raytracing_samples: 64,
            raytracing_denoise: false,
            max_bounces: 6,
            deterministic: false,
            seed: 0,
        }
    }
}

/// Convert an sRGB component in `[0, 1]` to linear light.
pub fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Parse an F3D sRGB colour string: `r,g,b` floats in `[0, 1]`, `#RRGGBB`, or a named F3D/CSS basic colour.
pub fn parse_srgb_color(s: &str) -> Option<[f64; 3]> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix('#') {
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            return Some([f64::from(r) / 255.0, f64::from(g) / 255.0, f64::from(b) / 255.0]);
        }
        return None;
    }
    let named = match t.to_ascii_lowercase().as_str() {
        "f3d_red" => Some([249.0 / 255.0, 67.0 / 255.0, 6.0 / 255.0]),
        "f3d_green" => Some([122.0 / 255.0, 1.0, 122.0 / 255.0]),
        "f3d_blue" => Some([120.0 / 255.0, 139.0 / 255.0, 1.0]),
        "f3d_yellow" => Some([1.0, 224.0 / 255.0, 74.0 / 255.0]),
        "f3d_white" => Some([244.0 / 255.0, 244.0 / 255.0, 244.0 / 255.0]),
        "f3d_black" => Some([20.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0]),
        "black" => Some([0.0, 0.0, 0.0]),
        "white" => Some([1.0, 1.0, 1.0]),
        "red" => Some([1.0, 0.0, 0.0]),
        "green" => Some([0.0, 0.50196078, 0.0]),
        "lime" => Some([0.0, 1.0, 0.0]),
        "blue" => Some([0.0, 0.0, 1.0]),
        "yellow" => Some([1.0, 1.0, 0.0]),
        "cyan" | "aqua" => Some([0.0, 1.0, 1.0]),
        "magenta" | "fuchsia" => Some([1.0, 0.0, 1.0]),
        "gray" | "grey" => Some([0.50196078, 0.50196078, 0.50196078]),
        "orange" => Some([1.0, 165.0 / 255.0, 0.0]),
        "purple" => Some([0.50196078, 0.0, 0.50196078]),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    let parts: Result<Vec<f64>, _> = t.split([',', ' ']).filter(|p| !p.is_empty()).map(str::parse::<f64>).collect();
    let v = parts.ok()?;
    if v.len() == 3 && v.iter().all(|x| x.is_finite()) {
        Some([v[0].clamp(0.0, 1.0), v[1].clamp(0.0, 1.0), v[2].clamp(0.0, 1.0)])
    } else {
        None
    }
}

/// F3D's light-intensity step (`IncreaseLightIntensity`): percentage points added or removed per key press, chosen
/// from the current value (when going down the thresholds are compared against `intensity - 1e-6`), then clamped at 0.
pub fn step_light_intensity(intensity: f64, increase: bool) -> f64 {
    let reference = if increase { intensity } else { intensity - 1e-6 };
    let offset_pp: i64 = if reference < 0.5 {
        1
    } else if reference < 1.0 {
        2
    } else if reference < 5.0 {
        5
    } else if reference < 10.0 {
        10
    } else {
        25
    };
    let pct = (intensity * 100.0).round() as i64 + if increase { offset_pp } else { -offset_pp };
    pct.max(0) as f64 / 100.0
}

/// Default flow parameter arrays, in order of preference.
pub const FLOW_ARRAYS: [&str; 3] = ["integration time", "particle time", "arc length"];

impl RenderOptions {
    /// The flow parameter array names in order of preference (`flow_array` split at commas, or [`FLOW_ARRAYS`]).
    pub fn flow_arrays(&self) -> Vec<&str> {
        match self.flow_array.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(list) => list.split(',').map(str::trim).filter(|s| !s.is_empty()).collect(),
            None => FLOW_ARRAYS.to_vec(),
        }
    }

    /// Phase of the flow dashes in [0, 1): `flow_time * flow_speed` modulo one period, computed in double precision so
    /// a long-running clock keeps its resolution.
    pub fn flow_phase(&self) -> f32 {
        let p = (f64::from(self.flow_time) * f64::from(self.flow_speed)).rem_euclid(1.0);
        if p.is_finite() { p as f32 } else { 0.0 }
    }

    /// Fraction of the viewport the fitted bounds fill: `camera_zoom_factor`, else 1.0 in 2D and 0.9 otherwise.
    pub fn fit_fraction(&self) -> f64 {
        match self.camera_zoom_factor {
            Some(f) if f.is_finite() && f > 0.0 => f,
            _ if self.interaction_style == InteractionStyle::TwoD => 1.0,
            _ => crate::camera::F3D_FIT_FRACTION,
        }
    }

    /// Apply a JSON object of option overrides (unknown keys are an error). Used by `set_option` and config files.
    pub fn apply_json(&mut self, patch: &serde_json::Value) -> Result<(), String> {
        let mut current = serde_json::to_value(&*self).map_err(|e| e.to_string())?;
        let (Some(cur), Some(p)) = (current.as_object_mut(), patch.as_object()) else {
            return Err("options patch must be a JSON object".into());
        };
        for (k, v) in p {
            if !cur.contains_key(k) {
                return Err(format!("unknown option '{k}'"));
            }
            cur.insert(k.clone(), v.clone());
        }
        *self = serde_json::from_value(current).map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_intensity_steps_follow_f3d() {
        let step = |v: f64, up: bool| (step_light_intensity(v, up) * 1000.0).round() / 1000.0;
        assert_eq!(step(1.0, true), 1.05);
        assert_eq!(step(1.0, false), 0.98);
        assert_eq!(step(0.5, true), 0.52);
        assert_eq!(step(0.5, false), 0.49);
        assert_eq!(step(0.0, true), 0.01);
        assert_eq!(step(0.0, false), 0.0, "clamped at zero");
        assert_eq!(step(0.01, false), 0.0);
        assert_eq!(step(5.0, true), 5.1);
        assert_eq!(step(5.0, false), 4.95);
        assert_eq!(step(10.0, true), 10.25);
        assert_eq!(step(10.0, false), 9.9);
        assert_eq!(RenderOptions::default().light_intensity, 1.0);
        let mut o = RenderOptions::default();
        o.apply_json(&serde_json::json!({"light_intensity": 2.0})).unwrap();
        assert_eq!(o.light_intensity, 2.0);
    }

    #[test]
    fn interaction_style_and_fit_fraction() {
        let mut o = RenderOptions::default();
        assert_eq!(o.interaction_style, InteractionStyle::Default);
        assert_eq!(o.fit_fraction(), 0.9);
        o.apply_json(&serde_json::json!({"interaction_style": "2d"})).unwrap();
        assert_eq!(o.interaction_style, InteractionStyle::TwoD);
        assert_eq!(o.fit_fraction(), 1.0, "2D defaults to no padding");
        o.apply_json(&serde_json::json!({"camera_zoom_factor": 0.5})).unwrap();
        assert_eq!(o.fit_fraction(), 0.5);
        o.apply_json(&serde_json::json!({"camera_zoom_factor": -1.0})).unwrap();
        assert_eq!(o.fit_fraction(), 1.0, "a non-positive factor is ignored");
        assert!(o.apply_json(&serde_json::json!({"interaction_style": "orbit"})).is_err());
        let names: Vec<_> = (0..4)
            .scan(InteractionStyle::Default, |s, _| {
                *s = s.next();
                Some(s.name())
            })
            .collect();
        assert_eq!(names, ["trackball", "2d", "default", "trackball"]);
        assert_eq!(InteractionStyle::parse("TRACKBALL"), Some(InteractionStyle::Trackball));
        assert_eq!(InteractionStyle::parse("x"), None);
    }

    #[test]
    fn flow_arrays_and_phase() {
        let mut o = RenderOptions::default();
        assert!(!o.flow_animation);
        assert_eq!(o.flow_arrays(), FLOW_ARRAYS.to_vec());
        o.flow_array = Some(" arc length , particle time ".into());
        assert_eq!(o.flow_arrays(), vec!["arc length", "particle time"]);
        o.flow_array = Some(" ".into());
        assert_eq!(o.flow_arrays(), FLOW_ARRAYS.to_vec());
        assert_eq!(o.flow_phase(), 0.0);
        o.flow_time = 3.0;
        o.flow_speed = 0.25;
        assert!((o.flow_phase() - 0.75).abs() < 1e-6);
        o.flow_time = -1.0;
        assert!((o.flow_phase() - 0.75).abs() < 1e-6, "negative times wrap into [0, 1)");
        o.apply_json(&serde_json::json!({"flow_animation": true, "flow_time": 1.5, "flow_spacing": 0.2})).unwrap();
        assert!(o.flow_animation);
        assert_eq!(o.flow_spacing, Some(0.2));
    }

    #[test]
    fn patch_options() {
        let mut o = RenderOptions::default();
        o.apply_json(&serde_json::json!({"edges": true, "up": "+z", "width": 64})).unwrap();
        assert!(o.edges);
        assert_eq!(o.up, UpAxis::PosZ);
        assert_eq!(o.width, 64);
        assert!(o.apply_json(&serde_json::json!({"nope": 1})).is_err());
        assert!(o.apply_json(&serde_json::json!({"width": "x"})).is_err());
    }

    #[test]
    fn color_and_blending_parsing() {
        assert_eq!(parse_srgb_color("f3d_red").unwrap()[0].round(), 1.0);
        assert_eq!(parse_srgb_color("#00ff00"), Some([0.0, 1.0, 0.0]));
        assert_eq!(parse_srgb_color("0.2, 0.4, 0.6"), Some([0.2, 0.4, 0.6]));
        assert_eq!(parse_srgb_color("blue"), Some([0.0, 0.0, 1.0]));
        assert!(parse_srgb_color("notacolor").is_none());
        assert!(parse_srgb_color("1,2").is_none());

        assert_eq!(BlendingMode::default(), BlendingMode::Ddp);
        assert_eq!(BlendingMode::parse(""), Some(BlendingMode::Ddp));
        assert_eq!(BlendingMode::parse("SORT_CPU"), Some(BlendingMode::SortCpu));
        assert_eq!(BlendingMode::parse("stochastic"), Some(BlendingMode::Stochastic));
        assert_eq!(BlendingMode::parse("invalid"), None);
        let cycle: Vec<_> = (0..5)
            .scan(BlendingMode::None, |b, _| {
                *b = b.next();
                Some(b.name())
            })
            .collect();
        assert_eq!(cycle, ["ddp", "sort", "sort_cpu", "stochastic", "none"]);
    }
}
