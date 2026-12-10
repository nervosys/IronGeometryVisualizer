//! Window GPU state: surface, device, the persistent scene texture, the blit and egui renderers.

use igv_command::Session;
use igv_render_wgpu::WgpuRenderer;
use std::sync::Arc;
use winit::window::Window;

/// Matching offscreen scene cache format for a swapchain format: `Rgba8Unorm` when the swapchain is non-sRGB
/// (preferred for `egui_wgpu` gamma accuracy and skipping per-pixel `srgb_decode` in FXAA), else `Rgba8UnormSrgb`.
pub fn scene_format_for(surface_format: wgpu::TextureFormat) -> wgpu::TextureFormat {
    if surface_format.is_srgb() { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm }
}

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
struct VO { @builtin(position) p: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
    let u = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VO;
    o.p = vec4<f32>(u.x * 2.0 - 1.0, 1.0 - u.y * 2.0, 0.0, 1.0);
    o.uv = u;
    return o;
}
@fragment fn fs(v: VO) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSample(t, s, v.uv).rgb, 1.0);
}
"#;

pub struct SceneTex {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub bind_group: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
}

pub struct Gfx {
    pub window: Arc<Window>,
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    pub scene_format: wgpu::TextureFormat,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_name: String,
    pub renderer: WgpuRenderer,
    pub egui_renderer: egui_wgpu::Renderer,
    pub egui_state: egui_winit::State,
    pub scene_tex: Option<SceneTex>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// How a window redraw paints the 3D scene underneath egui inside a single command encoder and `queue.submit`.
pub enum ScenePresent<'a> {
    /// Blit the cached persistent `scene_tex` (idle UI hover, ray tracing upload, or grid reflection).
    BlitCached,
    /// Encode the 3D scene into `scene_tex`, then blit + draw egui onto the swapchain in one submission.
    RenderToCacheAndBlit {
        scene: &'a igv_scene::Scene,
        camera: &'a igv_scene::Camera,
        options: &'a igv_scene::RenderOptions,
    },
    /// Encode the 3D scene directly onto the swapchain texture and draw egui on top with `LoadOp::Load` (skips the
    /// intermediate `scene_tex` write and fullscreen blit during active orbit/zoom/animation).
    RenderDirect { scene: &'a igv_scene::Scene, camera: &'a igv_scene::Camera, options: &'a igv_scene::RenderOptions },
}

/// Pick the lowest-latency tear-free present mode supported by the surface (`Mailbox` -> `FifoRelaxed` -> `Fifo`,
/// or `Immediate` first when `IGV_UNCAP_FPS` is set).
fn select_present_mode(modes: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    let preferred: &[wgpu::PresentMode] = if std::env::var_os("IGV_UNCAP_FPS").is_some() {
        &[
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::FifoRelaxed,
            wgpu::PresentMode::Fifo,
        ]
    } else {
        &[wgpu::PresentMode::Mailbox, wgpu::PresentMode::FifoRelaxed, wgpu::PresentMode::Fifo]
    };
    preferred
        .iter()
        .copied()
        .find(|m| modes.contains(m))
        .or_else(|| modes.first().copied())
        .unwrap_or(wgpu::PresentMode::Fifo)
}

/// A surface created on the thread that owns the native window, ready for GPU selection.
pub struct GraphicsTarget {
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
}

impl GraphicsTarget {
    pub fn new(window: Arc<Window>, backends: wgpu::Backends) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            flags: igv_render_wgpu::instance_flags(),
            ..Default::default()
        });
        let surface = instance.create_surface(window).map_err(|e| format!("cannot create surface: {e}"))?;
        Ok(Self { instance, surface })
    }
}

/// GPU resources prepared before installing the window's input and swapchain state.
pub struct PreparedGfx {
    surface: wgpu::Surface<'static>,
    format: wgpu::TextureFormat,
    present_mode: wgpu::PresentMode,
    alpha_mode: wgpu::CompositeAlphaMode,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_info: wgpu::AdapterInfo,
    renderer: WgpuRenderer,
    egui_renderer: egui_wgpu::Renderer,
    blit_pipeline: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl PreparedGfx {
    pub fn prepare(target: GraphicsTarget) -> Result<Option<Self>, String> {
        let GraphicsTarget { instance, surface } = target;
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
        })) else {
            return Ok(None);
        };
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("igv-app"),
                required_features: igv_render_wgpu::required_features(&adapter),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("device creation failed on {}: {e}", info.name))?;
        device.on_uncaptured_error(Box::new(|e| log::error!("wgpu error: {e}")));
        let (device, queue) = (Arc::new(device), Arc::new(queue));

        let caps = surface.get_capabilities(&adapter);
        // Prefer non-sRGB 8-bit swapchain formats (`Bgra8Unorm` / `Rgba8Unorm`): egui blends in sRGB space without
        // gamma warning, and `WgpuRenderer` outputs sRGB-encoded pixels directly without per-pixel `pow(2.4)` decode.
        let format =
            caps.formats
                .iter()
                .copied()
                .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
                .or_else(|| {
                    caps.formats.iter().copied().find(|f| {
                        matches!(f, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb)
                    })
                })
                .or_else(|| caps.formats.first().copied())
                .ok_or("surface reports no formats")?;
        let scene_format = scene_format_for(format);
        let present_mode = select_present_mode(&caps.present_modes);
        let alpha_mode = caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let mut renderer = WgpuRenderer::from_device(device.clone(), queue.clone(), info.clone());
        // Prewarm only the core swapchain + scene pipelines and cached default IBL (optional effects stay lazy).
        renderer.prewarm_window(format, scene_format);
        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);

        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit"),
            bind_group_layouts: &[&blit_layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: renderer.pipeline_cache(),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Ok(Some(Self {
            surface,
            format,
            present_mode,
            alpha_mode,
            device,
            queue,
            adapter_info: info,
            renderer,
            egui_renderer,
            blit_pipeline,
            blit_layout,
            sampler,
        }))
    }
}

impl Gfx {
    /// Configure presentation at the latest window size and install the native input state on the event loop.
    pub fn attach(window: Arc<Window>, prepared: PreparedGfx, session: &mut Session, ctx: &egui::Context) -> Self {
        let PreparedGfx {
            surface,
            format,
            present_mode,
            alpha_mode,
            device,
            queue,
            adapter_info,
            renderer,
            egui_renderer,
            blit_pipeline,
            blit_layout,
            sampler,
        } = prepared;
        let adapter_name = adapter_info.name.clone();
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            desired_maximum_frame_latency: 1,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        log::info!(
            "swapchain configured: {}x{} {:?} ({:?}, latency=1) on {}",
            config.width,
            config.height,
            config.format,
            config.present_mode,
            adapter_name
        );

        // Screenshots and explicit renders share the window's device, instantiated lazily on first offscreen render.
        let (dev, q, info) = (device.clone(), queue.clone(), adapter_info);
        session.add_backend_factory("wgpu", Box::new(move || Ok(Box::new(WgpuRenderer::from_device(dev, q, info)))));
        let egui_state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(device.limits().max_texture_dimension_2d as usize),
        );

        let scene_format = scene_format_for(format);
        Self {
            window,
            surface,
            config,
            scene_format,
            device,
            queue,
            adapter_name,
            renderer,
            egui_renderer,
            egui_state,
            scene_tex: None,
            blit_pipeline,
            blit_layout,
            sampler,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
    }

    /// The scene texture at the current surface size, (re)created when the size changed. True when it was recreated.
    pub fn ensure_scene_tex(&mut self) -> bool {
        let (w, h) = (self.config.width, self.config.height);
        if self.scene_tex.as_ref().is_some_and(|t| t.width == w && t.height == h) {
            return false;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.scene_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene blit"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.scene_tex = Some(SceneTex { texture, view, bind_group, width: w, height: h });
        true
    }

    /// Upload an RGBA8 image (sRGB-encoded, top row first) into the scene texture. False if the size differs.
    pub fn upload_image(&self, rgba8: &[u8], w: u32, h: u32) -> bool {
        let Some(t) = &self.scene_tex else { return false };
        if t.width != w || t.height != h || rgba8.len() != (w as usize) * (h as usize) * 4 {
            return false;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &t.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba8,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        true
    }

    /// Render the scene (directly or via `scene_tex`) and draw egui on top in ONE `CommandEncoder` and ONE
    /// `queue.submit`, then present. Returns `None` when the swapchain frame could not be acquired (`Outdated`/`Lost`)
    /// or when `scene_action` was `BlitCached`, otherwise `Some(render_result)`.
    pub fn present_with(
        &mut self,
        scene_action: ScenePresent<'_>,
        ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        textures: &egui::TexturesDelta,
        ppp: f32,
    ) -> (bool, Option<Result<igv_scene::FrameMeta, igv_scene::RenderError>>) {
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.surface.configure(&self.device, &self.config);
                return (false, None);
            }
            Err(e) => {
                log::warn!("surface: {e}");
                return (false, None);
            }
        };
        let (w, h) = (self.config.width, self.config.height);
        let swap_view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let jobs = ctx.tessellate(shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [w, h], pixels_per_point: ppp };
        for (id, delta) in &textures.set {
            self.egui_renderer.update_texture(&self.device, &self.queue, *id, delta);
        }
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("igv frame + present") });
        let extra = self.egui_renderer.update_buffers(&self.device, &self.queue, &mut encoder, &jobs, &screen);

        let mut render_result = None;
        let mut draw_blit = true;
        let mut egui_load = wgpu::LoadOp::Clear(wgpu::Color::BLACK);

        match scene_action {
            ScenePresent::RenderDirect { scene, camera, options } => {
                let res = self.renderer.encode_to_view(
                    &mut encoder,
                    scene,
                    camera,
                    options,
                    &swap_view,
                    self.config.format,
                    w,
                    h,
                );
                if res.is_ok() {
                    draw_blit = false;
                    egui_load = wgpu::LoadOp::Load;
                }
                render_result = Some(res);
            }
            ScenePresent::RenderToCacheAndBlit { scene, camera, options } => {
                self.ensure_scene_tex();
                let view = &self.scene_tex.as_ref().expect("scene tex").view;
                let res =
                    self.renderer.encode_to_view(&mut encoder, scene, camera, options, view, self.scene_format, w, h);
                render_result = Some(res);
            }
            ScenePresent::BlitCached => {}
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if draw_blit { "blit + egui" } else { "egui" }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: egui_load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if draw_blit {
                if let Some(t) = &self.scene_tex {
                    pass.set_pipeline(&self.blit_pipeline);
                    pass.set_bind_group(0, &t.bind_group, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            let mut pass = pass.forget_lifetime();
            self.egui_renderer.render(&mut pass, &jobs, &screen);
        }
        self.queue.submit(extra.into_iter().chain(Some(encoder.finish())));
        for id in &textures.free {
            self.egui_renderer.free_texture(id);
        }
        self.window.pre_present_notify();
        frame.present();
        (true, render_result)
    }
}
