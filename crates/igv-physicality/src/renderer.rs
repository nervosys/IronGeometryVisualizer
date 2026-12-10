use crate::convert::{add_findings_to_scene, to_igv_scene};
use igv_scene::{RenderBackend, RenderError};
use physicality_viz_core::{Finding, Renderer, RendererError, Snapshot};
#[cfg(feature = "wgpu")]
use std::sync::Arc;

/// Adapts an IronGeometryVisualizer backend (wgpu, RTX, ...) to Physicality's `Renderer` trait.
pub struct PhysicalityRenderer<B: RenderBackend> {
    backend: B,
    name: String,
}

impl<B: RenderBackend> PhysicalityRenderer<B> {
    pub fn new(backend: B) -> Self {
        let name = format!("igv-{}", backend.name());
        Self { backend, name }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn into_inner(self) -> B {
        self.backend
    }

    /// Render a snapshot of `scene` with verifier [`Finding`] markers and 3D callout annotations drawn at their
    /// geometric locations alongside any field caveat banners.
    pub fn snapshot_with_findings(
        &mut self,
        scene: &physicality_viz_core::Scene,
        findings: &[Finding],
        width: u32,
        height: u32,
    ) -> Result<Snapshot, RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::InvalidScene(format!("zero-sized snapshot {width}x{height}")));
        }
        let (mut s, camera, mut options) = to_igv_scene(scene);
        add_findings_to_scene(&mut s, findings, None);
        s.touch();
        options.width = width;
        options.height = height;
        let out = self.backend.render(&s, &camera, &options).map_err(map_err)?;
        let expect = width as usize * height as usize * 4;
        if out.image.width != width || out.image.height != height || out.image.rgba8.len() != expect {
            return Err(RendererError::Backend(format!(
                "backend returned {}x{} image with {} bytes, expected {width}x{height} and {expect}",
                out.image.width,
                out.image.height,
                out.image.rgba8.len()
            )));
        }
        Ok(Snapshot { width, height, pixels: out.image.rgba8, backend: self.name.clone() })
    }
}

#[cfg(feature = "wgpu")]
impl PhysicalityRenderer<igv_render_wgpu::WgpuRenderer> {
    /// Construct a renderer sharing an existing `wgpu::Device` and `wgpu::Queue` (for embedding directly inside
    /// `physicality-gui` without creating a second GPU context).
    pub fn from_wgpu_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_info: wgpu::AdapterInfo,
    ) -> Self {
        Self::new(igv_render_wgpu::WgpuRenderer::from_device(device, queue, adapter_info))
    }

    /// Render a Physicality scene (with optional [`Finding`] markers) directly into an existing `wgpu::TextureView`
    /// on the shared device, with zero CPU readback.
    pub fn render_to_wgpu_view(
        &mut self,
        scene: &physicality_viz_core::Scene,
        findings: &[Finding],
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<igv_scene::FrameMeta, RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::InvalidScene(format!("zero-sized viewport {width}x{height}")));
        }
        let (mut s, camera, mut options) = to_igv_scene(scene);
        add_findings_to_scene(&mut s, findings, None);
        s.touch();
        options.width = width;
        options.height = height;
        self.backend.render_to_view(&s, &camera, &options, view, format, width, height).map_err(map_err)
    }

    /// Render an already-converted [`igv_scene::Scene`] directly into a shared `wgpu::TextureView`, preserving
    /// GPU scene caches across interactive camera frames.
    #[allow(clippy::too_many_arguments)]
    pub fn render_igv_to_wgpu_view(
        &mut self,
        scene: &igv_scene::Scene,
        camera: &igv_scene::Camera,
        options: &igv_scene::RenderOptions,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<igv_scene::FrameMeta, RendererError> {
        self.backend.render_to_view(scene, camera, options, view, format, width, height).map_err(map_err)
    }
}

fn map_err(e: RenderError) -> RendererError {
    match e {
        RenderError::NoAdapter(_) => RendererError::NoAdapter,
        RenderError::Unavailable(m) => RendererError::Backend(format!("backend unavailable: {m}")),
        RenderError::Unsupported(m) => RendererError::InvalidScene(format!("unsupported: {m}")),
        RenderError::Gpu(m) => RendererError::Backend(format!("gpu error: {m}")),
    }
}

impl<B: RenderBackend> Renderer for PhysicalityRenderer<B> {
    fn snapshot(
        &mut self,
        scene: &physicality_viz_core::Scene,
        width: u32,
        height: u32,
    ) -> Result<Snapshot, RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::InvalidScene(format!("zero-sized snapshot {width}x{height}")));
        }
        let (mut s, camera, mut options) = to_igv_scene(scene);
        // Backends cache on `revision`; touch() draws a process-unique value so frames never collide.
        s.touch();
        options.width = width;
        options.height = height;
        let out = self.backend.render(&s, &camera, &options).map_err(map_err)?;
        let expect = width as usize * height as usize * 4;
        if out.image.width != width || out.image.height != height || out.image.rgba8.len() != expect {
            return Err(RendererError::Backend(format!(
                "backend returned {}x{} image with {} bytes, expected {width}x{height} and {expect}",
                out.image.width,
                out.image.height,
                out.image.rgba8.len()
            )));
        }
        Ok(Snapshot { width, height, pixels: out.image.rgba8, backend: self.name.clone() })
    }

    fn backend_name(&self) -> &str {
        &self.name
    }
}
