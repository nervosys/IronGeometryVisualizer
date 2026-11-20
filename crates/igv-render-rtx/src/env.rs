//! HDRI environment: equirectangular RGBA32F texture plus marginal/conditional CDFs for importance sampling.

use crate::vkctx::{Buffer, DevShared, Image, gpu_err, transition, upload_buffer};
use ash::vk;
use gpu_allocator::MemoryLocation;
use igv_scene::RenderError;
use std::sync::Arc;

pub struct EnvMap {
    pub tex: Image,
    /// `[marginal CDF (H)] [conditional CDFs (H*W)] [solid-angle pdf per pixel (H*W)]`.
    pub data: Buffer,
    pub width: u32,
    pub height: u32,
    /// False when the map is black (nothing to sample).
    pub sampleable: bool,
    pub key: Option<(String, u64, u64)>,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn file_key(path: &str) -> (String, u64, u64) {
    let md = std::fs::metadata(path).ok();
    let len = md.as_ref().map(|m| m.len()).unwrap_or(0);
    let mtime = md
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    (path.to_string(), len, mtime)
}

impl EnvMap {
    pub fn dummy(dev: &Arc<DevShared>) -> Result<EnvMap, RenderError> {
        let px = [0.0f32, 0.0, 0.0, 1.0];
        let tex = upload_rgba32f(dev, 1, 1, bytemuck::cast_slice(&px))?;
        let data = upload_buffer(dev, 16, vk::BufferUsageFlags::STORAGE_BUFFER, "env data (dummy)", 16, |m| m.fill(0))?;
        Ok(EnvMap { tex, data, width: 1, height: 1, sampleable: false, key: None })
    }

    pub fn load(dev: &Arc<DevShared>, path: &str) -> Result<EnvMap, RenderError> {
        let img = image::ImageReader::open(path)
            .map_err(|e| RenderError::Unsupported(format!("hdri_file '{path}' cannot be opened: {e}")))?
            .with_guessed_format()
            .map_err(|e| RenderError::Unsupported(format!("hdri_file '{path}': {e}")))?
            .decode()
            .map_err(|e| RenderError::Unsupported(format!("hdri_file '{path}' cannot be decoded: {e}")))?;
        let is_float = matches!(img, image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_));
        let rgb = img.into_rgb32f();
        let (w, h) = (rgb.width(), rgb.height());
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > (1 << 27) || w.max(h) > dev.info.max_image_dim {
            return Err(RenderError::Unsupported(format!("hdri_file '{path}' has unsupported size {w}x{h}")));
        }
        let src = rgb.as_raw();
        let n = (w as usize) * (h as usize);
        let mut rgba = vec![0.0f32; n * 4];
        for i in 0..n {
            for c in 0..3 {
                let v = src[i * 3 + c];
                let v = if v.is_finite() { v.max(0.0) } else { 0.0 };
                rgba[i * 4 + c] = if is_float { v } else { srgb_to_linear(v) };
            }
            rgba[i * 4 + 3] = 1.0;
        }

        // Importance sampling tables.
        let (wu, hu) = (w as usize, h as usize);
        let mut data = vec![0.0f32; hu + 2 * hu * wu];
        let mut row_sums = vec![0.0f64; hu];
        let mut total = 0.0f64;
        let lum =
            |i: usize| -> f64 { f64::from(0.2126 * rgba[i * 4] + 0.7152 * rgba[i * 4 + 1] + 0.0722 * rgba[i * 4 + 2]) };
        for (y, row_sum) in row_sums.iter_mut().enumerate() {
            let sin_t = (std::f64::consts::PI * (y as f64 + 0.5) / hu as f64).sin();
            let mut acc = 0.0f64;
            for x in 0..wu {
                acc += lum(y * wu + x) * sin_t;
            }
            *row_sum = acc;
            total += acc;
        }
        let sampleable = total > 0.0 && total.is_finite();
        if sampleable {
            let mut macc = 0.0f64;
            for y in 0..hu {
                let sin_t = (std::f64::consts::PI * (y as f64 + 0.5) / hu as f64).sin();
                macc += row_sums[y];
                data[y] = (macc / total) as f32;
                let off = hu + y * wu;
                let mut racc = 0.0f64;
                for x in 0..wu {
                    let wgt = lum(y * wu + x) * sin_t;
                    if row_sums[y] > 0.0 {
                        racc += wgt;
                        data[off + x] = (racc / row_sums[y]) as f32;
                    } else {
                        data[off + x] = (x + 1) as f32 / wu as f32;
                    }
                    // Solid-angle pdf of this pixel.
                    let p_pix = wgt / total;
                    let pdf = p_pix * (wu * hu) as f64
                        / (2.0 * std::f64::consts::PI * std::f64::consts::PI * sin_t.max(1e-12));
                    data[hu + hu * wu + y * wu + x] = pdf as f32;
                }
                data[off + wu - 1] = 1.0;
            }
            data[hu - 1] = 1.0;
        }
        let tex = upload_rgba32f(dev, w, h, bytemuck::cast_slice(&rgba))?;
        drop(rgba);
        let bytes: &[u8] = bytemuck::cast_slice(&data);
        let buf = upload_buffer(dev, bytes.len() as u64, vk::BufferUsageFlags::STORAGE_BUFFER, "env cdf", 16, |m| {
            m.copy_from_slice(bytes)
        })?;
        Ok(EnvMap { tex, data: buf, width: w, height: h, sampleable, key: Some(file_key(path)) })
    }

    pub fn is_current(&self, path: &str) -> bool {
        self.key.as_ref().map(|k| *k == file_key(path)).unwrap_or(false)
    }
}

/// Upload RGBA32F pixels into a sampled image (SHADER_READ_ONLY_OPTIMAL).
pub fn upload_rgba32f(dev: &Arc<DevShared>, w: u32, h: u32, bytes: &[u8]) -> Result<Image, RenderError> {
    let img = Image::new(
        dev,
        w,
        h,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        "env texture",
    )?;
    upload_to_image(dev, &img, bytes)?;
    Ok(img)
}

pub fn upload_to_image(dev: &Arc<DevShared>, img: &Image, bytes: &[u8]) -> Result<(), RenderError> {
    let mut staging = Buffer::new(
        dev,
        bytes.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::CpuToGpu,
        "image staging",
        16,
    )?;
    staging.write(0, bytes).map_err(|e| gpu_err("staging image data", e))?;
    dev.one_shot(|cb| {
        transition(dev, cb, img.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 });
        unsafe {
            dev.device.cmd_copy_buffer_to_image(
                cb,
                staging.buf,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            )
        };
        transition(
            dev,
            cb,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        Ok(())
    })
}
