//! Acceleration structures: compacted BLAS batches and a per-frame TLAS.

use crate::vkctx::{Buffer, DevShared, align_up, vk_err};
use ash::vk;
use gpu_allocator::MemoryLocation;
use igv_scene::RenderError;
use std::sync::Arc;

pub struct Accel {
    dev: Arc<DevShared>,
    pub handle: vk::AccelerationStructureKHR,
    #[allow(dead_code)]
    buf: Buffer,
    pub addr: u64,
}

impl Drop for Accel {
    fn drop(&mut self) {
        unsafe { self.dev.accel_fn.destroy_acceleration_structure(self.handle, None) };
    }
}

impl Accel {
    fn new(
        dev: &Arc<DevShared>,
        size: u64,
        ty: vk::AccelerationStructureTypeKHR,
        name: &str,
    ) -> Result<Accel, RenderError> {
        let buf = Buffer::new(
            dev,
            size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            MemoryLocation::GpuOnly,
            name,
            256,
        )?;
        let ci = vk::AccelerationStructureCreateInfoKHR::default().buffer(buf.buf).offset(0).size(size.max(16)).ty(ty);
        let handle = unsafe { dev.accel_fn.create_acceleration_structure(&ci, None) }
            .map_err(|e| vk_err("vkCreateAccelerationStructureKHR", e))?;
        let addr = unsafe {
            dev.accel_fn.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle),
            )
        };
        Ok(Accel { dev: dev.clone(), handle, buf, addr })
    }
}

/// Input geometry for one bottom-level structure.
#[derive(Clone, Copy)]
pub enum BlasGeom {
    Triangles { vertex_addr: u64, vertex_count: u32, vertex_stride: u64, index_addr: u64, tri_count: u32 },
    Aabbs { addr: u64, count: u32, opaque: bool },
}

impl BlasGeom {
    fn primitive_count(&self) -> u32 {
        match *self {
            BlasGeom::Triangles { tri_count, .. } => tri_count,
            BlasGeom::Aabbs { count, .. } => count,
        }
    }

    fn geometry(&self) -> vk::AccelerationStructureGeometryKHR<'static> {
        match *self {
            BlasGeom::Triangles { vertex_addr, vertex_count, vertex_stride, index_addr, .. } => {
                let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vertex_addr })
                    .vertex_stride(vertex_stride)
                    .max_vertex(vertex_count.saturating_sub(1))
                    .index_type(vk::IndexType::UINT32)
                    .index_data(vk::DeviceOrHostAddressConstKHR { device_address: index_addr });
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri })
            }
            BlasGeom::Aabbs { addr, opaque, .. } => {
                let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: addr })
                    .stride(24);
                let flags = if opaque {
                    vk::GeometryFlagsKHR::OPAQUE
                } else {
                    vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
                };
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })
                    .flags(flags)
            }
        }
    }
}

/// Build one BLAS per input. When `allow_update` is false (static scenes), structures are compacted; when true
/// (deforming/animated meshes), structures are built with `ALLOW_UPDATE` and a reusable update scratch buffer is
/// returned for fast in-place [`record_refit_blas_batch`] calls.
pub fn build_blas_batch_with_options(
    dev: &Arc<DevShared>,
    inputs: &[BlasGeom],
    allow_update: bool,
) -> Result<(Vec<Accel>, Option<Buffer>), RenderError> {
    if inputs.is_empty() {
        return Ok((Vec::new(), None));
    }
    let n = inputs.len();
    let geoms: Vec<[vk::AccelerationStructureGeometryKHR<'static>; 1]> =
        inputs.iter().map(|g| [g.geometry()]).collect();
    let flags = if allow_update {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
    } else {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
    };
    let mut accels: Vec<Accel> = Vec::with_capacity(n);
    let mut max_scratch = 0u64;
    let mut max_update_scratch = 0u64;
    for (i, g) in geoms.iter().enumerate() {
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(g);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            dev.accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &[inputs[i].primitive_count()],
                &mut sizes,
            );
        }
        max_scratch = max_scratch.max(sizes.build_scratch_size);
        max_update_scratch = max_update_scratch.max(sizes.update_scratch_size);
        accels.push(Accel::new(
            dev,
            sizes.acceleration_structure_size,
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            if allow_update { "blas (updatable)" } else { "blas" },
        )?);
    }
    let scratch_align = u64::from(dev.info.scratch_alignment);
    let scratch = Buffer::new(
        dev,
        max_scratch.max(16) + scratch_align,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        MemoryLocation::GpuOnly,
        "blas scratch",
        scratch_align.max(256),
    )?;
    let scratch_addr = align_up(scratch.addr, scratch_align);

    if allow_update {
        dev.one_shot(|cb| {
            unsafe {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_access_mask(
                        vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                    );
                for i in 0..n {
                    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .geometries(&geoms[i])
                        .dst_acceleration_structure(accels[i].handle)
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
                    let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
                        .primitive_count(inputs[i].primitive_count())];
                    dev.accel_fn.cmd_build_acceleration_structures(cb, &[info], &[&range]);
                    if i + 1 < n {
                        dev.device.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                    }
                }
            }
            Ok(())
        })?;
        let update_scratch = Buffer::new(
            dev,
            max_update_scratch.max(16) + scratch_align,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryLocation::GpuOnly,
            "blas update scratch",
            scratch_align.max(256),
        )?;
        return Ok((accels, Some(update_scratch)));
    }

    let pool_ci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
        .query_count(n as u32);
    let pool = unsafe { dev.device.create_query_pool(&pool_ci, None) }.map_err(|e| vk_err("vkCreateQueryPool", e))?;
    let result = (|| -> Result<Vec<Accel>, RenderError> {
        dev.one_shot(|cb| {
            unsafe {
                dev.device.cmd_reset_query_pool(cb, pool, 0, n as u32);
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                    .dst_access_mask(
                        vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
                    );
                for i in 0..n {
                    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .geometries(&geoms[i])
                        .dst_acceleration_structure(accels[i].handle)
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
                    let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
                        .primitive_count(inputs[i].primitive_count())];
                    dev.accel_fn.cmd_build_acceleration_structures(cb, &[info], &[&range]);
                    dev.device.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                        vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                let handles: Vec<vk::AccelerationStructureKHR> = accels.iter().map(|a| a.handle).collect();
                dev.accel_fn.cmd_write_acceleration_structures_properties(
                    cb,
                    &handles,
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    pool,
                    0,
                );
            }
            Ok(())
        })?;
        let mut sizes = vec![0u64; n];
        unsafe {
            dev.device
                .get_query_pool_results(pool, 0, &mut sizes, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                .map_err(|e| vk_err("vkGetQueryPoolResults", e))?;
        }
        // Compact.
        let mut compact: Vec<Option<Accel>> = Vec::with_capacity(n);
        for (i, a) in accels.iter().enumerate() {
            let want = sizes[i];
            if want > 0 && want < a.buf.size {
                compact.push(Some(Accel::new(
                    dev,
                    want,
                    vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
                    "blas (compacted)",
                )?));
            } else {
                compact.push(None);
            }
        }
        dev.one_shot(|cb| {
            for (i, c) in compact.iter().enumerate() {
                if let Some(c) = c {
                    let info = vk::CopyAccelerationStructureInfoKHR::default()
                        .src(accels[i].handle)
                        .dst(c.handle)
                        .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
                    unsafe { dev.accel_fn.cmd_copy_acceleration_structure(cb, &info) };
                }
            }
            Ok(())
        })?;
        Ok(accels.into_iter().zip(compact).map(|(orig, c)| c.unwrap_or(orig)).collect())
    })();
    unsafe { dev.device.destroy_query_pool(pool, None) };
    result.map(|a| (a, None))
}

/// Record in-place BLAS refits (`UPDATE` mode) into `cb` for structures built with `ALLOW_UPDATE`.
pub fn record_refit_blas_batch(
    dev: &Arc<DevShared>,
    cb: vk::CommandBuffer,
    items: &[(vk::AccelerationStructureKHR, BlasGeom)],
    scratch: &Buffer,
) {
    if items.is_empty() {
        return;
    }
    let flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    let scratch_align = u64::from(dev.info.scratch_alignment);
    let scratch_addr = align_up(scratch.addr, scratch_align);
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_access_mask(
            vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
        );
    unsafe {
        for (i, &(handle, geom_in)) in items.iter().enumerate() {
            let geoms = [geom_in.geometry()];
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(flags)
                .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
                .src_acceleration_structure(handle)
                .dst_acceleration_structure(handle)
                .geometries(&geoms)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
            let range =
                [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(geom_in.primitive_count())];
            dev.accel_fn.cmd_build_acceleration_structures(cb, &[info], &[&range]);
            if i + 1 < items.len() {
                dev.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }
    }
}

/// The top-level structure, rebuilt every frame because instance transforms are camera-relative.
pub struct Tlas {
    pub accel: Accel,
    inst_buf: Buffer,
    scratch: Buffer,
    capacity: u32,
}

impl Tlas {
    pub fn new(dev: &Arc<DevShared>, capacity: u32) -> Result<Tlas, RenderError> {
        let capacity = capacity.max(1).next_power_of_two();
        let geom = [Self::geometry(0)];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geom);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            dev.accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &[capacity],
                &mut sizes,
            );
        }
        let accel =
            Accel::new(dev, sizes.acceleration_structure_size, vk::AccelerationStructureTypeKHR::TOP_LEVEL, "tlas")?;
        let inst_buf = Buffer::new(
            dev,
            u64::from(capacity) * std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() as u64,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            MemoryLocation::CpuToGpu,
            "tlas instances",
            256,
        )?;
        let sa = u64::from(dev.info.scratch_alignment);
        let scratch = Buffer::new(
            dev,
            sizes.build_scratch_size + sa,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            MemoryLocation::GpuOnly,
            "tlas scratch",
            sa.max(256),
        )?;
        Ok(Tlas { accel, inst_buf, scratch, capacity })
    }

    fn geometry(addr: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
        let inst = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: addr });
        vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: inst })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Copy instances into the host-visible buffer and record the build into `cb`.
    pub fn record_build(
        &mut self,
        dev: &Arc<DevShared>,
        cb: vk::CommandBuffer,
        instances: &[vk::AccelerationStructureInstanceKHR],
    ) -> Result<(), RenderError> {
        debug_assert!(instances.len() as u32 <= self.capacity);
        if !instances.is_empty() {
            let bytes = unsafe {
                std::slice::from_raw_parts(instances.as_ptr() as *const u8, std::mem::size_of_val(instances))
            };
            self.inst_buf.write(0, bytes)?;
        }
        let geom = [Self::geometry(self.inst_buf.addr)];
        let sa = u64::from(dev.info.scratch_alignment);
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geom)
            .dst_acceleration_structure(self.accel.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: align_up(self.scratch.addr, sa) });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances.len() as u32)];
        unsafe {
            dev.accel_fn.cmd_build_acceleration_structures(cb, &[info], &[&range]);
            let b = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
            dev.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::RAY_TRACING_SHADER_KHR,
                vk::DependencyFlags::empty(),
                &[b],
                &[],
                &[],
            );
        }
        Ok(())
    }
}
