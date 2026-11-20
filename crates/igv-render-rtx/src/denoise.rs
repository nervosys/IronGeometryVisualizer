//! Denoiser seam.
//!
//! The built-in denoiser is an edge-avoiding a-trous wavelet filter that runs on the GPU (see `denoise_pre.comp` and
//! `denoise_atrous.comp`). Heavier denoisers (Intel Open Image Denoise, NVIDIA OptiX) can be plugged in by
//! implementing [`ExternalDenoiser`] and registering it with `RtxRenderer::set_external_denoiser`; they then replace
//! the built-in filter whenever `RenderOptions::raytracing_denoise` is set. The renderer reads back the accumulated
//! colour and the first-hit albedo and normal guides, calls the plug-in, and tone maps the result.

/// A pluggable denoiser operating on linear HDR images in host memory.
pub trait ExternalDenoiser: Send {
    /// Short name recorded in `FrameMeta::approximations`, e.g. `"Intel OIDN 2.3 (RT, CPU)"`.
    fn name(&self) -> &str;

    /// Denoise `color` (linear RGB, `width * height * 3` floats, row-major, top row first). `albedo` is the
    /// average first-hit albedo (RGB, 0..1) and `normal` the average first-hit shading normal (RGB, camera-relative
    /// world space, unit length or zero for background). Returns the denoised colour in the same layout.
    fn denoise(
        &mut self,
        width: u32,
        height: u32,
        color: &[f32],
        albedo: &[f32],
        normal: &[f32],
    ) -> Result<Vec<f32>, String>;
}
