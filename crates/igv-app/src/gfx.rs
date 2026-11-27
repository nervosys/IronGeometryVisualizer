//! Window GPU state: surface, device, the persistent scene texture, the blit and egui renderers.

use igv_command::Session;
use igv_render_wgpu::WgpuRenderer;
use std::sync::Arc;
use winit::window::Window;

/// The scene is rendered (or uploaded, for ray tracing) into this sRGB texture and blitted to the surface, so
/// egui-only redraws (hover, overlays) cost a blit instead of a scene render.
pub const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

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

/// A surface created on the thread that owns the native window, ready for GPU selection.
pub struct GraphicsTarget {
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
}

impl GraphicsTarget {
    pub fn new(window: Arc<Window>, backends: wgpu::Backends) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends, ..Default::default() });
        let surface = instance.create_surface(window).map_err(|e| format!("cannot create surface: {e}"))?;
        Ok(Self { instance, surface })
    }
}

/// GPU resources prepared before installing the window's input and swapchain state.
pub struct PreparedGfx {
    surface: wgpu::Surface<'static>,
    format: wgpu::TextureFormat,
    alpha_mode: wgpu::CompositeAlphaMode,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    renderer: WgpuRenderer,
    session_renderer: WgpuRenderer,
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
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("device creation failed on {}: {e}", info.name))?;
        device.on_uncaptured_error(Box::new(|e| log::error!("wgpu error: {e}")));
        let (device, queue) = (Arc::new(device), Arc::new(queue));

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb))
            .or_else(|| caps.formats.iter().copied().find(wgpu::TextureFormat::is_srgb))
            .or_else(|| caps.formats.first().copied())
            .ok_or("surface reports no formats")?;
        let alpha_mode = caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let session_renderer = WgpuRenderer::from_device(device.clone(), queue.clone(), info.clone());
        let mut renderer = WgpuRenderer::from_device(device.clone(), queue.clone(), info.clone());
        if let Err(e) = renderer.prepare_pipelines(SCENE_FORMAT) {
            log::warn!("pipeline preparation: {e}");
        }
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
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Ok(Some(Self {
            surface,
            format,
            alpha_mode,
            device,
            queue,
            adapter_name: info.name,
            renderer,
            session_renderer,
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
            alpha_mode,
            device,
            queue,
            adapter_name,
            renderer,
            session_renderer,
            egui_renderer,
            blit_pipeline,
            blit_layout,
            sampler,
        } = prepared;
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        // Screenshots and explicit renders share the window's device.
        session.add_backend("wgpu", Box::new(session_renderer));
        let egui_state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(device.limits().max_texture_dimension_2d as usize),
        );

        Self {
            window,
            surface,
            config,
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
            format: SCENE_FORMAT,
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

    /// Blit the scene texture to the surface, then draw egui on top, and present.
    pub fn present(
        &mut self,
        ctx: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        textures: &egui::TexturesDelta,
        ppp: f32,
    ) {
        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(e) => {
                log::warn!("surface: {e}");
                return;
            }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let jobs = ctx.tessellate(shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: ppp,
        };
        for (id, delta) in &textures.set {
            self.egui_renderer.update_texture(&self.device, &self.queue, *id, delta);
        }
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("present") });
        let extra = self.egui_renderer.update_buffers(&self.device, &self.queue, &mut encoder, &jobs, &screen);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit + egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(t) = &self.scene_tex {
                pass.set_pipeline(&self.blit_pipeline);
                pass.set_bind_group(0, &t.bind_group, &[]);
                pass.draw(0..3, 0..1);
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
    }
}
