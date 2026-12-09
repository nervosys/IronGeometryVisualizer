//! Pipelines, descriptor layouts, shader binding table and samplers.

use crate::vkctx::{Buffer, DevShared, align_up, vk_err};
use ash::vk;
use gpu_allocator::MemoryLocation;
use igv_scene::RenderError;
use std::io::Cursor;
use std::sync::Arc;

macro_rules! spv {
    ($n:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $n))
    };
}

/// Upper bound on the texture array in the ray tracing descriptor set.
pub const MAX_TEXTURES: u32 = 16384;

pub const RT_BINDING_LUT: u32 = 14;
pub const RT_BINDING_SPLATS: u32 = 15;
pub const RT_BINDING_TEXTURES: u32 = 16;

pub struct Pipelines {
    dev: Arc<DevShared>,
    pub rt_set_layout: vk::DescriptorSetLayout,
    pub rt_layout: vk::PipelineLayout,
    pub rt_pipeline: vk::Pipeline,
    pub rt_pool: vk::DescriptorPool,
    pub cs_set_layout: vk::DescriptorSetLayout,
    pub cs_layout: vk::PipelineLayout,
    pub cs_pool: vk::DescriptorPool,
    pub pre_pipe: vk::Pipeline,
    pub atrous_pipe: vk::Pipeline,
    pub tone_pipe: vk::Pipeline,
    pub sampler_tex: vk::Sampler,
    pub sampler_env: vk::Sampler,
    pub sampler_lut: vk::Sampler,
    sbt: Option<Buffer>,
    pub raygen: vk::StridedDeviceAddressRegionKHR,
    pub miss: vk::StridedDeviceAddressRegionKHR,
    pub hit: vk::StridedDeviceAddressRegionKHR,
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        let d = &self.dev.device;
        unsafe {
            d.destroy_pipeline(self.rt_pipeline, None);
            d.destroy_pipeline(self.pre_pipe, None);
            d.destroy_pipeline(self.atrous_pipe, None);
            d.destroy_pipeline(self.tone_pipe, None);
            d.destroy_pipeline_layout(self.rt_layout, None);
            d.destroy_pipeline_layout(self.cs_layout, None);
            d.destroy_descriptor_pool(self.rt_pool, None);
            d.destroy_descriptor_pool(self.cs_pool, None);
            d.destroy_descriptor_set_layout(self.rt_set_layout, None);
            d.destroy_descriptor_set_layout(self.cs_set_layout, None);
            d.destroy_sampler(self.sampler_tex, None);
            d.destroy_sampler(self.sampler_env, None);
            d.destroy_sampler(self.sampler_lut, None);
        }
    }
}

struct Module<'a> {
    dev: &'a DevShared,
    m: vk::ShaderModule,
}

impl<'a> Module<'a> {
    fn new(dev: &'a DevShared, bytes: &[u8], what: &str) -> Result<Self, RenderError> {
        let code = ash::util::read_spv(&mut Cursor::new(bytes))
            .map_err(|e| RenderError::Gpu(format!("invalid SPIR-V for {what}: {e}")))?;
        let m = unsafe { dev.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }
            .map_err(|e| vk_err(&format!("vkCreateShaderModule {what}"), e))?;
        Ok(Self { dev, m })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { self.dev.device.destroy_shader_module(self.m, None) };
    }
}

fn group(
    ty: vk::RayTracingShaderGroupTypeKHR,
    general: u32,
    chit: u32,
    ahit: u32,
    int: u32,
) -> vk::RayTracingShaderGroupCreateInfoKHR<'static> {
    vk::RayTracingShaderGroupCreateInfoKHR::default()
        .ty(ty)
        .general_shader(general)
        .closest_hit_shader(chit)
        .any_hit_shader(ahit)
        .intersection_shader(int)
}

impl Pipelines {
    pub fn new(dev: &Arc<DevShared>) -> Result<Pipelines, RenderError> {
        let mut p = Pipelines {
            dev: dev.clone(),
            rt_set_layout: vk::DescriptorSetLayout::null(),
            rt_layout: vk::PipelineLayout::null(),
            rt_pipeline: vk::Pipeline::null(),
            rt_pool: vk::DescriptorPool::null(),
            cs_set_layout: vk::DescriptorSetLayout::null(),
            cs_layout: vk::PipelineLayout::null(),
            cs_pool: vk::DescriptorPool::null(),
            pre_pipe: vk::Pipeline::null(),
            atrous_pipe: vk::Pipeline::null(),
            tone_pipe: vk::Pipeline::null(),
            sampler_tex: vk::Sampler::null(),
            sampler_env: vk::Sampler::null(),
            sampler_lut: vk::Sampler::null(),
            sbt: None,
            raygen: Default::default(),
            miss: Default::default(),
            hit: Default::default(),
        };
        let d = &dev.device;
        let max_tex = MAX_TEXTURES.min(dev.info.max_sampled_images.saturating_sub(8)).max(1);

        // Samplers.
        let sci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .max_lod(0.0)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK);
        p.sampler_tex = unsafe { d.create_sampler(&sci, None) }.map_err(|e| vk_err("vkCreateSampler", e))?;
        let sci_env = sci.address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        p.sampler_env = unsafe { d.create_sampler(&sci_env, None) }.map_err(|e| vk_err("vkCreateSampler", e))?;

        let sci_lut = sci
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        p.sampler_lut = unsafe { d.create_sampler(&sci_lut, None) }.map_err(|e| vk_err("vkCreateSampler", e))?;

        // Ray tracing descriptor set layout.
        let rt_stages = vk::ShaderStageFlags::RAYGEN_KHR
            | vk::ShaderStageFlags::ANY_HIT_KHR
            | vk::ShaderStageFlags::CLOSEST_HIT_KHR
            | vk::ShaderStageFlags::MISS_KHR
            | vk::ShaderStageFlags::INTERSECTION_KHR;
        let b = |binding: u32, ty: vk::DescriptorType, count: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(rt_stages)
        };
        use vk::DescriptorType as DT;
        let bindings = [
            b(0, DT::ACCELERATION_STRUCTURE_KHR, 1),
            b(1, DT::STORAGE_IMAGE, 1),
            b(2, DT::STORAGE_IMAGE, 1),
            b(3, DT::STORAGE_IMAGE, 1),
            b(4, DT::STORAGE_BUFFER, 1),
            b(5, DT::STORAGE_BUFFER, 1),
            b(6, DT::STORAGE_BUFFER, 1),
            b(7, DT::STORAGE_BUFFER, 1),
            b(8, DT::STORAGE_BUFFER, 1),
            b(9, DT::STORAGE_BUFFER, 1),
            b(10, DT::STORAGE_BUFFER, 1),
            b(11, DT::COMBINED_IMAGE_SAMPLER, 1),
            b(12, DT::STORAGE_BUFFER, 1),
            b(13, DT::UNIFORM_BUFFER, 1),
            b(RT_BINDING_LUT, DT::COMBINED_IMAGE_SAMPLER, 1),
            b(RT_BINDING_SPLATS, DT::STORAGE_BUFFER, 1),
            b(RT_BINDING_TEXTURES, DT::COMBINED_IMAGE_SAMPLER, max_tex),
        ];
        let mut flags = vec![vk::DescriptorBindingFlags::empty(); bindings.len()];
        *flags.last_mut().unwrap() =
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT;
        let mut flags_ci = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        p.rt_set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut flags_ci),
                None,
            )
        }
        .map_err(|e| vk_err("vkCreateDescriptorSetLayout (rt)", e))?;
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::RAYGEN_KHR).offset(0).size(16)];
        let sets = [p.rt_set_layout];
        p.rt_layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&pc),
                None,
            )
        }
        .map_err(|e| vk_err("vkCreatePipelineLayout (rt)", e))?;
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: DT::ACCELERATION_STRUCTURE_KHR, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: DT::STORAGE_IMAGE, descriptor_count: 3 },
            vk::DescriptorPoolSize { ty: DT::STORAGE_BUFFER, descriptor_count: 9 },
            vk::DescriptorPoolSize { ty: DT::UNIFORM_BUFFER, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: DT::COMBINED_IMAGE_SAMPLER, descriptor_count: max_tex + 2 },
        ];
        p.rt_pool = unsafe {
            d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes), None)
        }
        .map_err(|e| vk_err("vkCreateDescriptorPool (rt)", e))?;

        // Ray tracing pipeline.
        {
            let raygen = Module::new(dev, spv!("raygen.spv"), "raygen")?;
            let miss = Module::new(dev, spv!("miss.spv"), "miss")?;
            let smiss = Module::new(dev, spv!("shadow_miss.spv"), "shadow miss")?;
            let chit = Module::new(dev, spv!("closest.spv"), "closest hit")?;
            let ahit = Module::new(dev, spv!("any.spv"), "any hit")?;
            let sahit = Module::new(dev, spv!("shadow_any.spv"), "shadow any hit")?;
            let pint = Module::new(dev, spv!("points_int.spv"), "points intersection")?;
            let pchit = Module::new(dev, spv!("points_chit.spv"), "points closest hit")?;
            let sint = Module::new(dev, spv!("splats_int.spv"), "splats intersection")?;
            let sahit_s = Module::new(dev, spv!("splats_any.spv"), "splats any hit")?;
            let ssahit = Module::new(dev, spv!("splats_shadow.spv"), "splats shadow any hit")?;
            let schit = Module::new(dev, spv!("splats_chit.spv"), "splats closest hit")?;
            let stage = |s: vk::ShaderStageFlags, m: &Module<'_>| {
                vk::PipelineShaderStageCreateInfo::default().stage(s).module(m.m).name(c"main")
            };
            let stages = [
                stage(vk::ShaderStageFlags::RAYGEN_KHR, &raygen),     // 0
                stage(vk::ShaderStageFlags::MISS_KHR, &miss),         // 1
                stage(vk::ShaderStageFlags::MISS_KHR, &smiss),        // 2
                stage(vk::ShaderStageFlags::CLOSEST_HIT_KHR, &chit),  // 3
                stage(vk::ShaderStageFlags::ANY_HIT_KHR, &ahit),      // 4
                stage(vk::ShaderStageFlags::ANY_HIT_KHR, &sahit),     // 5
                stage(vk::ShaderStageFlags::INTERSECTION_KHR, &pint), // 6
                stage(vk::ShaderStageFlags::CLOSEST_HIT_KHR, &pchit), // 7
                stage(vk::ShaderStageFlags::INTERSECTION_KHR, &sint), // 8
                stage(vk::ShaderStageFlags::ANY_HIT_KHR, &sahit_s),   // 9
                stage(vk::ShaderStageFlags::ANY_HIT_KHR, &ssahit),    // 10
                stage(vk::ShaderStageFlags::CLOSEST_HIT_KHR, &schit), // 11
            ];
            let u = vk::SHADER_UNUSED_KHR;
            use vk::RayTracingShaderGroupTypeKHR as GT;
            let groups = [
                group(GT::GENERAL, 0, u, u, u),
                group(GT::GENERAL, 1, u, u, u),
                group(GT::GENERAL, 2, u, u, u),
                // Main ray hit groups (sbtRecordOffset = 0): 0 triangles, 1 points, 2 splats.
                group(GT::TRIANGLES_HIT_GROUP, u, 3, 4, u),
                group(GT::PROCEDURAL_HIT_GROUP, u, 7, u, 6),
                group(GT::PROCEDURAL_HIT_GROUP, u, 11, 9, 8),
                // Shadow ray hit groups (sbtRecordOffset = 3): 3 triangles, 4 points, 5 splats.
                group(GT::TRIANGLES_HIT_GROUP, u, u, 5, u),
                group(GT::PROCEDURAL_HIT_GROUP, u, u, u, 6),
                group(GT::PROCEDURAL_HIT_GROUP, u, u, 10, 8),
            ];
            let ci = [vk::RayTracingPipelineCreateInfoKHR::default()
                .stages(&stages)
                .groups(&groups)
                .max_pipeline_ray_recursion_depth(1)
                .layout(p.rt_layout)];
            let pipes = unsafe {
                dev.rt_fn.create_ray_tracing_pipelines(
                    vk::DeferredOperationKHR::null(),
                    vk::PipelineCache::null(),
                    &ci,
                    None,
                )
            }
            .map_err(|(_, e)| vk_err("vkCreateRayTracingPipelinesKHR", e))?;
            p.rt_pipeline = pipes[0];

            // Shader binding table: raygen | 2 miss | 6 hit.
            let hs = u64::from(dev.info.handle_size);
            let ha = u64::from(dev.info.handle_alignment);
            let ba = u64::from(dev.info.base_alignment);
            let stride = align_up(hs, ha);
            let rg_size = align_up(stride, ba);
            let miss_size = align_up(stride * 2, ba);
            let hit_size = align_up(stride * 6, ba);
            let handles = unsafe {
                dev.rt_fn.get_ray_tracing_shader_group_handles(
                    p.rt_pipeline,
                    0,
                    groups.len() as u32,
                    groups.len() * hs as usize,
                )
            }
            .map_err(|e| vk_err("vkGetRayTracingShaderGroupHandlesKHR", e))?;
            let mut sbt = Buffer::new(
                dev,
                rg_size + miss_size + hit_size,
                vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR,
                MemoryLocation::CpuToGpu,
                "sbt",
                ba.max(256),
            )?;
            {
                let m = sbt.mapped_mut()?;
                m.fill(0);
                let h = |g: usize| &handles[g * hs as usize..(g + 1) * hs as usize];
                m[..hs as usize].copy_from_slice(h(0));
                let mo = rg_size as usize;
                m[mo..mo + hs as usize].copy_from_slice(h(1));
                m[mo + stride as usize..mo + stride as usize + hs as usize].copy_from_slice(h(2));
                let ho = (rg_size + miss_size) as usize;
                for k in 0..6 {
                    let o = ho + k * stride as usize;
                    m[o..o + hs as usize].copy_from_slice(h(3 + k));
                }
            }
            p.raygen = vk::StridedDeviceAddressRegionKHR { device_address: sbt.addr, stride: rg_size, size: rg_size };
            p.miss = vk::StridedDeviceAddressRegionKHR { device_address: sbt.addr + rg_size, stride, size: miss_size };
            p.hit = vk::StridedDeviceAddressRegionKHR {
                device_address: sbt.addr + rg_size + miss_size,
                stride,
                size: hit_size,
            };
            p.sbt = Some(sbt);
        }

        // Compute (post-processing) pipelines.
        let cb = |binding: u32, ty: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let cs_bindings = [
            cb(0, DT::STORAGE_IMAGE),
            cb(1, DT::STORAGE_IMAGE),
            cb(2, DT::STORAGE_IMAGE),
            cb(3, DT::STORAGE_IMAGE),
            cb(4, DT::STORAGE_IMAGE),
            cb(5, DT::STORAGE_BUFFER),
        ];
        p.cs_set_layout = unsafe {
            d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&cs_bindings), None)
        }
        .map_err(|e| vk_err("vkCreateDescriptorSetLayout (cs)", e))?;
        let cs_sets = [p.cs_set_layout];
        let cpc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
        p.cs_layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&cs_sets).push_constant_ranges(&cpc),
                None,
            )
        }
        .map_err(|e| vk_err("vkCreatePipelineLayout (cs)", e))?;
        let cs_sizes = [
            vk::DescriptorPoolSize { ty: DT::STORAGE_IMAGE, descriptor_count: 10 },
            vk::DescriptorPoolSize { ty: DT::STORAGE_BUFFER, descriptor_count: 2 },
        ];
        p.cs_pool = unsafe {
            d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&cs_sizes), None)
        }
        .map_err(|e| vk_err("vkCreateDescriptorPool (cs)", e))?;
        let mk = |bytes: &[u8], what: &str, layout: vk::PipelineLayout| -> Result<vk::Pipeline, RenderError> {
            let m = Module::new(dev, bytes, what)?;
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(m.m)
                        .name(c"main"),
                )
                .layout(layout)];
            let r = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None) }
                .map_err(|(_, e)| vk_err(&format!("vkCreateComputePipelines {what}"), e))?;
            Ok(r[0])
        };
        p.pre_pipe = mk(spv!("denoise_pre.spv"), "denoise prefilter", p.cs_layout)?;
        p.atrous_pipe = mk(spv!("denoise_atrous.spv"), "denoise a-trous", p.cs_layout)?;
        p.tone_pipe = mk(spv!("tonemap.spv"), "tonemap", p.cs_layout)?;
        Ok(p)
    }

    pub fn max_textures(&self) -> u32 {
        MAX_TEXTURES.min(self.dev.info.max_sampled_images.saturating_sub(8)).max(1)
    }
}
