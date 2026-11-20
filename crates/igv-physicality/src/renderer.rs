use crate::convert::to_igv_scene;
use igv_scene::{RenderBackend, RenderError};
use physicality_viz_core::{Renderer, RendererError, Snapshot};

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
