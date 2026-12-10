//! Vulkan instance / device creation, RAII wrappers for buffers and images, and small helpers.
//!
//! Every wrapper holds an `Arc<DevShared>`, so the device is destroyed only after everything created from it.

use ash::{ext, khr, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc};
use igv_scene::RenderError;
use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex};

pub fn vk_err(ctx: &str, e: vk::Result) -> RenderError {
    RenderError::Gpu(format!("{ctx}: {e:?}"))
}

pub fn gpu_err(ctx: &str, e: impl std::fmt::Display) -> RenderError {
    RenderError::Gpu(format!("{ctx}: {e}"))
}

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v.div_ceil(a) * a }
}

/// Validation-layer errors seen by any renderer in this process (leaks reported at destruction included).
static VALIDATION_ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn validation_errors() -> Vec<String> {
    VALIDATION_ERRORS.lock().map(|v| v.clone()).unwrap_or_default()
}

pub fn clear_validation_errors() {
    if let Ok(mut v) = VALIDATION_ERRORS.lock() {
        v.clear();
    }
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    let msg = if data.is_null() || unsafe { (*data).p_message.is_null() } {
        String::new()
    } else {
        unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy().into_owned()
    };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        eprintln!("[vulkan validation error] {msg}");
        if let Ok(mut v) = VALIDATION_ERRORS.lock() {
            v.push(msg);
        }
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        log::warn!("[vulkan validation] {msg}");
    }
    vk::FALSE
}

/// Properties of the selected device that other modules need.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    #[allow(dead_code)]
    pub api_version: u32,
    pub handle_size: u32,
    pub handle_alignment: u32,
    pub base_alignment: u32,
    pub scratch_alignment: u32,
    pub max_storage_range: u64,
    pub max_sampled_images: u32,
    pub max_image_dim: u32,
    pub validation: bool,
}

pub struct DevShared {
    pub instance: ash::Instance,
    #[allow(dead_code)]
    pub phys: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    #[allow(dead_code)]
    pub qfam: u32,
    pub allocator: Mutex<Option<Allocator>>,
    pub accel_fn: khr::acceleration_structure::Device,
    pub rt_fn: khr::ray_tracing_pipeline::Device,
    pub cmd_pool: vk::CommandPool,
    /// The device, queue and command pool are shared by every renderer in the process, and Vulkan requires external
    /// synchronisation for queue submission, command-pool use and `vkDeviceWaitIdle`. Renderers hold this for the
    /// whole of construction, each render and drop.
    pub exclusive: Mutex<()>,
    pub info: DeviceInfo,
    debug: Option<(ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    // Keep the loader alive for as long as the instance.
    _entry: ash::Entry,
}

impl Drop for DevShared {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.cmd_pool, None);
            if let Ok(mut a) = self.allocator.lock() {
                a.take();
            }
            self.device.destroy_device(None);
            if let Some((du, m)) = self.debug.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

const REQUIRED_DEVICE_EXTENSIONS: [&CStr; 3] =
    [khr::acceleration_structure::NAME, khr::ray_tracing_pipeline::NAME, khr::deferred_host_operations::NAME];

struct Candidate {
    phys: vk::PhysicalDevice,
    name: String,
    api: u32,
    qfam: u32,
}

fn version_str(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

static SHARED: Mutex<Option<Arc<DevShared>>> = Mutex::new(None);

impl DevShared {
    /// The process-wide instance and device, created on first use and then held for the life of the process.
    /// Creating and destroying Vulkan instances and devices repeatedly across threads crashed the NVIDIA driver.
    /// A failed creation is not cached, so a later call retries.
    pub fn shared() -> Result<Arc<DevShared>, RenderError> {
        let mut slot = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = slot.as_ref() {
            return Ok(d.clone());
        }
        let d = Self::create()?;
        *slot = Some(d.clone());
        Ok(d)
    }

    fn create() -> Result<Arc<DevShared>, RenderError> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| {
            RenderError::Unavailable(format!("Vulkan loader (vulkan-1.dll / libvulkan) could not be loaded: {e}"))
        })?;
        let inst_api = match unsafe { entry.try_enumerate_instance_version() } {
            Ok(Some(v)) => v,
            Ok(None) => vk::API_VERSION_1_0,
            Err(e) => return Err(RenderError::Unavailable(format!("vkEnumerateInstanceVersion failed: {e:?}"))),
        };
        if inst_api < vk::API_VERSION_1_2 {
            return Err(RenderError::Unavailable(format!(
                "Vulkan instance version {} is older than the required 1.2",
                version_str(inst_api)
            )));
        }
        let api = inst_api.min(vk::API_VERSION_1_3);

        let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let validation_name = c"VK_LAYER_KHRONOS_validation";
        let have_validation =
            layers.iter().any(|l| l.layer_name_as_c_str().map(|n| n == validation_name).unwrap_or(false));
        let want_validation = match std::env::var("IGV_RTX_VALIDATION").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => cfg!(debug_assertions),
        };
        let validation = want_validation && have_validation;
        let inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_inst_ext =
            |n: &CStr| inst_exts.iter().any(|e| e.extension_name_as_c_str().map(|x| x == n).unwrap_or(false));
        let use_debug_utils = validation && has_inst_ext(ext::debug_utils::NAME);

        let app_name = CString::new("igv-render-rtx").unwrap();
        let app = vk::ApplicationInfo::default().application_name(&app_name).api_version(api);
        let mut layer_ptrs: Vec<*const i8> = Vec::new();
        if validation {
            layer_ptrs.push(validation_name.as_ptr());
        }
        let mut ext_ptrs: Vec<*const i8> = Vec::new();
        if use_debug_utils {
            ext_ptrs.push(ext::debug_utils::NAME.as_ptr());
        }
        // Synchronization validation (opt in with IGV_RTX_SYNC_VALIDATION=1, or on by default in debug builds).
        let vf_name = c"VK_EXT_validation_features";
        let want_sync = match std::env::var("IGV_RTX_SYNC_VALIDATION").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => cfg!(debug_assertions),
        };
        let layer_has_vf = validation
            && unsafe { entry.enumerate_instance_extension_properties(Some(validation_name)) }
                .unwrap_or_default()
                .iter()
                .any(|e| e.extension_name_as_c_str().map(|x| x == vf_name).unwrap_or(false));
        let use_sync = want_sync && layer_has_vf;
        if use_sync {
            ext_ptrs.push(vf_name.as_ptr());
        }
        let enabled_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut vf = vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_features);
        let mut dbg_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_callback));
        let mut create = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&ext_ptrs);
        if use_debug_utils {
            create = create.push_next(&mut dbg_info);
        }
        if use_sync {
            create = create.push_next(&mut vf);
        }
        let instance = unsafe { entry.create_instance(&create, None) }
            .map_err(|e| RenderError::Unavailable(format!("vkCreateInstance failed: {e:?}")))?;

        // From here on, clean up on every error path.
        let result = Self::create_device(&entry, &instance, validation, use_debug_utils, api);
        match result {
            Ok(r) => Ok(r),
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }

    fn pick_device(instance: &ash::Instance) -> Result<Candidate, RenderError> {
        let pds = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| RenderError::Unavailable(format!("vkEnumeratePhysicalDevices failed: {e:?}")))?;
        if pds.is_empty() {
            return Err(RenderError::Unavailable(
                "Vulkan reports no physical devices (no GPU driver installed?)".into(),
            ));
        }
        let mut reasons: Vec<String> = Vec::new();
        for pd in pds {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            if props.api_version < vk::API_VERSION_1_2 {
                reasons.push(format!("{name}: Vulkan {} < 1.2", version_str(props.api_version)));
                continue;
            }
            let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let missing: Vec<String> = REQUIRED_DEVICE_EXTENSIONS
                .iter()
                .filter(|r| !exts.iter().any(|e| e.extension_name_as_c_str().map(|x| x == **r).unwrap_or(false)))
                .map(|r| r.to_string_lossy().into_owned())
                .collect();
            if !missing.is_empty() {
                reasons.push(format!("{name}: missing device extensions {}", missing.join(", ")));
                continue;
            }
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut rtp = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
            let mut f2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut accel).push_next(&mut rtp);
            unsafe { instance.get_physical_device_features2(pd, &mut f2) };
            let mut lacking = Vec::new();
            if accel.acceleration_structure == vk::FALSE {
                lacking.push("accelerationStructure");
            }
            if rtp.ray_tracing_pipeline == vk::FALSE {
                lacking.push("rayTracingPipeline");
            }
            if f12.buffer_device_address == vk::FALSE {
                lacking.push("bufferDeviceAddress");
            }
            if f12.runtime_descriptor_array == vk::FALSE {
                lacking.push("runtimeDescriptorArray");
            }
            if f12.descriptor_binding_partially_bound == vk::FALSE {
                lacking.push("descriptorBindingPartiallyBound");
            }
            if f12.descriptor_binding_variable_descriptor_count == vk::FALSE {
                lacking.push("descriptorBindingVariableDescriptorCount");
            }
            if f12.shader_sampled_image_array_non_uniform_indexing == vk::FALSE {
                lacking.push("shaderSampledImageArrayNonUniformIndexing");
            }
            if !lacking.is_empty() {
                reasons.push(format!("{name}: missing features {}", lacking.join(", ")));
                continue;
            }
            let fmt = |f: vk::Format| unsafe { instance.get_physical_device_format_properties(pd, f) }.optimal_tiling_features;
            let f32f = fmt(vk::Format::R32G32B32A32_SFLOAT);
            if !f32f.contains(
                vk::FormatFeatureFlags::STORAGE_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            ) {
                reasons.push(format!("{name}: RGBA32F lacks storage or linear-filtered sampling support"));
                continue;
            }
            let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(qfam) =
                qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0)
            else {
                reasons.push(format!("{name}: no compute queue family"));
                continue;
            };
            return Ok(Candidate { phys: pd, name, api: props.api_version, qfam: qfam as u32 });
        }
        Err(RenderError::Unavailable(format!(
            "no ray-tracing capable GPU found (need VK_KHR_acceleration_structure + VK_KHR_ray_tracing_pipeline): {}",
            reasons.join("; ")
        )))
    }

    fn create_device(
        entry: &ash::Entry,
        instance: &ash::Instance,
        validation: bool,
        use_debug_utils: bool,
        _api: u32,
    ) -> Result<Arc<DevShared>, RenderError> {
        let cand = Self::pick_device(instance)?;
        let ext_ptrs: Vec<*const i8> = REQUIRED_DEVICE_EXTENSIONS.iter().map(|e| e.as_ptr()).collect();
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(cand.qfam).queue_priorities(&prio)];
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_variable_descriptor_count(true)
            .shader_sampled_image_array_non_uniform_indexing(true);
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut rtp = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true);
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut f12)
            .push_next(&mut accel)
            .push_next(&mut rtp);
        let device = unsafe { instance.create_device(cand.phys, &dci, None) }
            .map_err(|e| RenderError::Unavailable(format!("vkCreateDevice failed on {}: {e:?}", cand.name)))?;
        let queue = unsafe { device.get_device_queue(cand.qfam, 0) };

        // Properties.
        let mut rt_props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut rt_props).push_next(&mut as_props);
        unsafe { instance.get_physical_device_properties2(cand.phys, &mut p2) };
        let lim = p2.properties.limits;
        let info = DeviceInfo {
            name: cand.name.clone(),
            vendor_id: p2.properties.vendor_id,
            device_id: p2.properties.device_id,
            api_version: cand.api,
            handle_size: rt_props.shader_group_handle_size,
            handle_alignment: rt_props.shader_group_handle_alignment,
            base_alignment: rt_props.shader_group_base_alignment,
            scratch_alignment: as_props.min_acceleration_structure_scratch_offset_alignment.max(1),
            max_storage_range: u64::from(lim.max_storage_buffer_range),
            max_sampled_images: lim.max_per_stage_descriptor_sampled_images,
            max_image_dim: lim.max_image_dimension2_d,
            validation,
        };

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: cand.phys,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        });
        let allocator = match allocator {
            Ok(a) => a,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(gpu_err("creating GPU memory allocator", e));
            }
        };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(cand.qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        };
        let pool = match pool {
            Ok(p) => p,
            Err(e) => {
                drop(allocator);
                unsafe { device.destroy_device(None) };
                return Err(vk_err("vkCreateCommandPool", e));
            }
        };
        let debug = if use_debug_utils {
            let du = ext::debug_utils::Instance::new(entry, instance);
            let ci = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            unsafe { du.create_debug_utils_messenger(&ci, None) }.ok().map(|m| (du, m))
        } else {
            None
        };
        Ok(Arc::new(DevShared {
            accel_fn: khr::acceleration_structure::Device::new(instance, &device),
            rt_fn: khr::ray_tracing_pipeline::Device::new(instance, &device),
            instance: instance.clone(),
            phys: cand.phys,
            device,
            queue,
            qfam: cand.qfam,
            allocator: Mutex::new(Some(allocator)),
            cmd_pool: pool,
            exclusive: Mutex::new(()),
            info,
            debug,
            _entry: entry.clone(),
        }))
    }

    /// Record and run a command buffer synchronously.
    pub fn one_shot<F: FnOnce(vk::CommandBuffer) -> Result<(), RenderError>>(&self, f: F) -> Result<(), RenderError> {
        let cb = self.begin_cb()?;
        let r = f(cb);
        match r {
            Ok(()) => self.end_submit_wait(cb),
            Err(e) => {
                unsafe { self.device.free_command_buffers(self.cmd_pool, &[cb]) };
                Err(e)
            }
        }
    }

    pub fn begin_cb(&self) -> Result<vk::CommandBuffer, RenderError> {
        let cb = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| vk_err("vkAllocateCommandBuffers", e))?[0];
        unsafe {
            self.device
                .begin_command_buffer(
                    cb,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;
        }
        Ok(cb)
    }

    /// End, submit, wait, and free `cb`.
    pub fn end_submit_wait(&self, cb: vk::CommandBuffer) -> Result<(), RenderError> {
        let r = (|| unsafe {
            self.device.end_command_buffer(cb).map_err(|e| vk_err("vkEndCommandBuffer", e))?;
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| vk_err("vkCreateFence", e))?;
            let cbs = [cb];
            let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
            let mut res = self.device.queue_submit(self.queue, &submit, fence).map_err(|e| vk_err("vkQueueSubmit", e));
            if res.is_ok() {
                res = self.device.wait_for_fences(&[fence], true, u64::MAX).map_err(|e| vk_err("vkWaitForFences", e));
            }
            self.device.destroy_fence(fence, None);
            res
        })();
        unsafe { self.device.free_command_buffers(self.cmd_pool, &[cb]) };
        r
    }

    pub fn alloc(&self, desc: &AllocationCreateDesc<'_>) -> Result<Allocation, RenderError> {
        let mut g = self.allocator.lock().map_err(|_| RenderError::Gpu("allocator mutex poisoned".into()))?;
        let a = g.as_mut().ok_or_else(|| RenderError::Gpu("allocator already destroyed".into()))?;
        a.allocate(desc).map_err(|e| gpu_err(&format!("allocating GPU memory for '{}'", desc.name), e))
    }

    pub fn free(&self, a: Allocation) {
        if let Ok(mut g) = self.allocator.lock() {
            if let Some(al) = g.as_mut() {
                let _ = al.free(a);
            }
        }
    }
}

/// A Vulkan buffer with its own memory. Always created with SHADER_DEVICE_ADDRESS.
pub struct Buffer {
    dev: Arc<DevShared>,
    pub buf: vk::Buffer,
    alloc: Option<Allocation>,
    pub size: u64,
    pub addr: u64,
}

impl Buffer {
    pub fn new(
        dev: &Arc<DevShared>,
        size: u64,
        usage: vk::BufferUsageFlags,
        loc: MemoryLocation,
        name: &str,
        min_align: u64,
    ) -> Result<Buffer, RenderError> {
        let size = size.max(16);
        let ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { dev.device.create_buffer(&ci, None) }
            .map_err(|e| vk_err(&format!("vkCreateBuffer '{name}' ({size} bytes)"), e))?;
        let mut reqs = unsafe { dev.device.get_buffer_memory_requirements(buf) };
        reqs.alignment = reqs.alignment.max(min_align);
        let scheme = if size > (128 << 20) {
            AllocationScheme::DedicatedBuffer(buf)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let alloc = match dev.alloc(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location: loc,
            linear: true,
            allocation_scheme: scheme,
        }) {
            Ok(a) => a,
            Err(e) => {
                unsafe { dev.device.destroy_buffer(buf, None) };
                return Err(e);
            }
        };
        if let Err(e) = unsafe { dev.device.bind_buffer_memory(buf, alloc.memory(), alloc.offset()) } {
            dev.free(alloc);
            unsafe { dev.device.destroy_buffer(buf, None) };
            return Err(vk_err("vkBindBufferMemory", e));
        }
        let addr = unsafe { dev.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok(Buffer { dev: dev.clone(), buf, alloc: Some(alloc), size, addr })
    }

    pub fn mapped_mut(&mut self) -> Result<&mut [u8], RenderError> {
        self.alloc
            .as_mut()
            .and_then(|a| a.mapped_slice_mut())
            .ok_or_else(|| RenderError::Gpu("buffer is not host visible".into()))
    }

    pub fn mapped(&self) -> Result<&[u8], RenderError> {
        self.alloc
            .as_ref()
            .and_then(|a| a.mapped_slice())
            .ok_or_else(|| RenderError::Gpu("buffer is not host visible".into()))
    }

    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), RenderError> {
        let m = self.mapped_mut()?;
        if offset + bytes.len() > m.len() {
            return Err(RenderError::Gpu(format!(
                "buffer write out of range ({} + {} > {})",
                offset,
                bytes.len(),
                m.len()
            )));
        }
        m[offset..offset + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    pub fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo { buffer: self.buf, offset: 0, range: vk::WHOLE_SIZE }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(a) = self.alloc.take() {
            self.dev.free(a);
        }
        unsafe { self.dev.device.destroy_buffer(self.buf, None) };
    }
}

/// A 2D image with a view.
pub struct Image {
    dev: Arc<DevShared>,
    pub image: vk::Image,
    pub view: vk::ImageView,
    alloc: Option<Allocation>,
    pub width: u32,
    pub height: u32,
    #[allow(dead_code)]
    pub format: vk::Format,
}

impl Image {
    pub fn new(
        dev: &Arc<DevShared>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        name: &str,
    ) -> Result<Image, RenderError> {
        let ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { dev.device.create_image(&ci, None) }
            .map_err(|e| vk_err(&format!("vkCreateImage '{name}' {width}x{height}"), e))?;
        let reqs = unsafe { dev.device.get_image_memory_requirements(image) };
        let size = reqs.size;
        let scheme = if size > (128 << 20) {
            AllocationScheme::DedicatedImage(image)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let alloc = match dev.alloc(&AllocationCreateDesc {
            name,
            requirements: reqs,
            location: MemoryLocation::GpuOnly,
            linear: false,
            allocation_scheme: scheme,
        }) {
            Ok(a) => a,
            Err(e) => {
                unsafe { dev.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        if let Err(e) = unsafe { dev.device.bind_image_memory(image, alloc.memory(), alloc.offset()) } {
            dev.free(alloc);
            unsafe { dev.device.destroy_image(image, None) };
            return Err(vk_err("vkBindImageMemory", e));
        }
        let vci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = match unsafe { dev.device.create_image_view(&vci, None) } {
            Ok(v) => v,
            Err(e) => {
                dev.free(alloc);
                unsafe { dev.device.destroy_image(image, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        Ok(Image { dev: dev.clone(), image, view, alloc: Some(alloc), width, height, format })
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        unsafe { self.dev.device.destroy_image_view(self.view, None) };
        if let Some(a) = self.alloc.take() {
            self.dev.free(a);
        }
        unsafe { self.dev.device.destroy_image(self.image, None) };
    }
}

pub fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Record a full image layout transition (conservative all-commands barrier; used outside the hot loop).
pub fn transition(
    dev: &DevShared,
    cb: vk::CommandBuffer,
    image: vk::Image,
    from: vk::ImageLayout,
    to: vk::ImageLayout,
) {
    let b = vk::ImageMemoryBarrier::default()
        .old_layout(from)
        .new_layout(to)
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(color_range());
    unsafe {
        dev.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[b],
        );
    }
}

/// Upload `data` to a new device-local buffer through a staging buffer. The closure fills the staging slice.
pub fn upload_buffer<F: FnOnce(&mut [u8])>(
    dev: &Arc<DevShared>,
    size: u64,
    usage: vk::BufferUsageFlags,
    name: &str,
    min_align: u64,
    fill: F,
) -> Result<Buffer, RenderError> {
    let mut staging =
        Buffer::new(dev, size, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "staging", 16)?;
    fill(&mut staging.mapped_mut()?[..size as usize]);
    let dst =
        Buffer::new(dev, size, usage | vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuOnly, name, min_align)?;
    dev.one_shot(|cb| {
        unsafe {
            dev.device.cmd_copy_buffer(
                cb,
                staging.buf,
                dst.buf,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: size.max(16) }],
            );
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(
                vk::AccessFlags::MEMORY_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR,
            );
            dev.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[b],
                &[],
                &[],
            );
        }
        Ok(())
    })?;
    Ok(dst)
}

/// Grow-on-demand host-visible buffer for data rewritten every frame.
pub struct DynBuffer {
    pub buf: Option<Buffer>,
    usage: vk::BufferUsageFlags,
    name: &'static str,
}

impl DynBuffer {
    pub fn new(usage: vk::BufferUsageFlags, name: &'static str) -> Self {
        Self { buf: None, usage, name }
    }

    /// Ensure capacity for `bytes` and copy them in. The old buffer is replaced when too small.
    pub fn set(&mut self, dev: &Arc<DevShared>, bytes: &[u8], min_align: u64) -> Result<&Buffer, RenderError> {
        let need = (bytes.len() as u64).max(16);
        if self.buf.as_ref().map(|b| b.size < need).unwrap_or(true) {
            self.buf = None;
            self.buf = Some(Buffer::new(
                dev,
                need.next_power_of_two().max(256),
                self.usage,
                MemoryLocation::CpuToGpu,
                self.name,
                min_align,
            )?);
        }
        let b = self.buf.as_mut().unwrap();
        if !bytes.is_empty() {
            b.write(0, bytes)?;
        }
        Ok(b)
    }
}
