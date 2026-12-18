use ash::{khr, vk};
use std::ffi::{CStr, CString};
use std::fs;
use std::path::Path;
use std::time::Instant;

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    pub device_addr: vk::DeviceAddress,
    pub mapped: *mut u8,
}

pub struct AccelBundle {
    pub blas: vk::AccelerationStructureKHR,
    pub blas_buf: GpuBuffer,
    pub blas_bytes: u64,
    pub tlas: vk::AccelerationStructureKHR,
    pub tlas_buf: GpuBuffer,
    pub tlas_bytes: u64,
    pub vertex_buf: GpuBuffer,
    pub instance_buf: GpuBuffer,
    pub build_ms: f64,
}

pub struct ComputePipeline {
    pub layout: vk::PipelineLayout,
    pub ds_layout: vk::DescriptorSetLayout,
    pub pipeline: vk::Pipeline,
    pub shader_module: vk::ShaderModule,
}

#[derive(Debug, Clone)]
pub struct PipelineExecReport {
    pub name: String,
    pub subgroup_size: u32,
    pub stats: Vec<(String, String)>,
    pub ir_names: Vec<String>,
    pub ir_dump_paths: Vec<String>,
}

pub struct VkCtx {
    pub _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdevice: vk::PhysicalDevice,
    pub device_name: String,
    pub timestamp_period_ns: f64,
    pub scratch_align: u64,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub device: ash::Device,
    pub accel_fn: khr::acceleration_structure::Device,
    pub pep_fn: khr::pipeline_executable_properties::Device,

    pub main_qfi: u32,
    pub main_queue: vk::Queue,
    pub main_pool: vk::CommandPool,

    pub async_qfi: u32,
    pub async_queue: vk::Queue,
    pub async_pool: vk::CommandPool,
    pub has_distinct_async_queue: bool,

    pub desc_pool: vk::DescriptorPool,
    pub query_pool: vk::QueryPool,
}

impl VkCtx {
    pub fn new() -> Result<Self, String> {
        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("Failed to load vulkan-1.dll: {e}"))?;

            let app_name = CString::new("rt-polytope").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::API_VERSION_1_3);

            let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = entry
                .create_instance(&inst_ci, None)
                .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

            let pdevices = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate_physical_devices failed: {e}"))?;

            let req_exts: [&CStr; 4] = [
                khr::acceleration_structure::NAME,
                khr::ray_query::NAME,
                khr::deferred_host_operations::NAME,
                khr::pipeline_executable_properties::NAME,
            ];

            let mut chosen: Option<(vk::PhysicalDevice, String, vk::PhysicalDeviceProperties)> = None;
            for pd in pdevices {
                let props = instance.get_physical_device_properties(pd);
                let exts = instance
                    .enumerate_device_extension_properties(pd)
                    .unwrap_or_default();
                let has_all = req_exts.iter().all(|req| {
                    exts.iter()
                        .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == *req)
                });
                if !has_all {
                    continue;
                }
                let name = CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
                if is_discrete || chosen.is_none() {
                    chosen = Some((pd, name, props));
                    if is_discrete {
                        break;
                    }
                }
            }

            let (pdevice, device_name, props) =
                chosen.ok_or_else(|| "No Vulkan 1.3 GPU with VK_KHR_ray_query found".to_string())?;

            let timestamp_period_ns = props.limits.timestamp_period as f64;
            let mem_props = instance.get_physical_device_memory_properties(pdevice);

            // Query AS scratch alignment
            let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
            instance.get_physical_device_properties2(pdevice, &mut props2);
            let scratch_align = as_props.min_acceleration_structure_scratch_offset_alignment.max(256) as u64;

            // Find main compute queue & distinct async compute queue if present
            let qfams = instance.get_physical_device_queue_family_properties(pdevice);
            let mut main_qfi = None;
            let mut async_qfi = None;

            for (i, qf) in qfams.iter().enumerate() {
                if qf.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                    && main_qfi.is_none()
                {
                    main_qfi = Some(i as u32);
                }
            }
            if main_qfi.is_none() {
                for (i, qf) in qfams.iter().enumerate() {
                    if qf.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                        main_qfi = Some(i as u32);
                        break;
                    }
                }
            }
            let main_qfi = main_qfi.ok_or("No compute queue family found")?;

            // Look for dedicated async compute family (COMPUTE without GRAPHICS)
            for (i, qf) in qfams.iter().enumerate() {
                if (i as u32) != main_qfi
                    && qf.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    async_qfi = Some(i as u32);
                    break;
                }
            }

            let priorities = [1.0f32, 1.0f32];
            let mut queue_cis = Vec::new();
            let (async_qfi_final, async_q_idx, has_distinct_async) = if let Some(aq) = async_qfi {
                queue_cis.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(main_qfi)
                        .queue_priorities(&priorities[..1]),
                );
                queue_cis.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(aq)
                        .queue_priorities(&priorities[..1]),
                );
                (aq, 0u32, true)
            } else if qfams[main_qfi as usize].queue_count >= 2 {
                queue_cis.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(main_qfi)
                        .queue_priorities(&priorities[..2]),
                );
                (main_qfi, 1u32, true)
            } else {
                queue_cis.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(main_qfi)
                        .queue_priorities(&priorities[..1]),
                );
                (main_qfi, 0u32, false)
            };

            let ext_ptrs: Vec<*const i8> = req_exts.iter().map(|c| c.as_ptr()).collect();

            let mut feat_v12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true);
            let mut feat_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut feat_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default()
                .ray_query(true);
            let mut feat_pep = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);

            let dev_ci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_cis)
                .enabled_extension_names(&ext_ptrs)
                .push_next(&mut feat_v12)
                .push_next(&mut feat_as)
                .push_next(&mut feat_rq)
                .push_next(&mut feat_pep);

            let device = instance
                .create_device(pdevice, &dev_ci, None)
                .map_err(|e| format!("vkCreateDevice failed: {e}"))?;

            let accel_fn = khr::acceleration_structure::Device::new(&instance, &device);
            let pep_fn = khr::pipeline_executable_properties::Device::new(&instance, &device);

            let main_queue = device.get_device_queue(main_qfi, 0);
            let async_queue = device.get_device_queue(async_qfi_final, async_q_idx);

            let main_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(main_qfi)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("create main_pool failed: {e}"))?;

            let async_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(async_qfi_final)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("create async_pool failed: {e}"))?;

            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 128,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    descriptor_count: 16,
                },
            ];
            let desc_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(32)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("create desc_pool failed: {e}"))?;

            let query_pool = device
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(16),
                    None,
                )
                .map_err(|e| format!("create query_pool failed: {e}"))?;

            Ok(Self {
                _entry: entry,
                instance,
                pdevice,
                device_name,
                timestamp_period_ns,
                scratch_align,
                mem_props,
                device,
                accel_fn,
                pep_fn,
                main_qfi,
                main_queue,
                main_pool,
                async_qfi: async_qfi_final,
                async_queue,
                async_pool,
                has_distinct_async_queue: has_distinct_async,
                desc_pool,
                query_pool,
            })
        }
    }

    fn find_mem_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, String> {
        for i in 0..self.mem_props.memory_type_count {
            if (type_bits & (1 << i)) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(flags)
            {
                return Ok(i);
            }
        }
        Err(format!("No suitable Vulkan memory type for flags {flags:?}"))
    }

    pub fn create_buffer(
        &self,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        mem_flags: vk::MemoryPropertyFlags,
    ) -> Result<GpuBuffer, String> {
        unsafe {
            let alloc_size = size.max(16);
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(alloc_size)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(|e| format!("create_buffer failed: {e}"))?;

            let req = self.device.get_buffer_memory_requirements(buffer);
            let mem_type = self.find_mem_type(req.memory_type_bits, mem_flags)?;

            let needs_bda = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            if needs_bda {
                alloc_info = alloc_info.push_next(&mut flags_info);
            }

            let memory = self
                .device
                .allocate_memory(&alloc_info, None)
                .map_err(|e| format!("allocate_memory failed: {e}"))?;

            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("bind_buffer_memory failed: {e}"))?;

            let device_addr = if needs_bda {
                self.device
                    .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
            } else {
                0
            };

            let mapped = if mem_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                self.device
                    .map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("map_memory failed: {e}"))? as *mut u8
            } else {
                std::ptr::null_mut()
            };

            Ok(GpuBuffer {
                buffer,
                memory,
                size: alloc_size,
                device_addr,
                mapped,
            })
        }
    }

    pub fn destroy_buffer(&self, b: &GpuBuffer) {
        unsafe {
            if !b.mapped.is_null() {
                self.device.unmap_memory(b.memory);
            }
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    pub fn run_oneshot<F: FnOnce(vk::CommandBuffer)>(&self, f: F) -> Result<(), String> {
        unsafe {
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.main_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("alloc cmd failed: {e}"))?[0];

            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin cmd failed: {e}"))?;

            f(cmd);

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end cmd failed: {e}"))?;

            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.device
                .queue_submit(self.main_queue, &[submit], vk::Fence::null())
                .map_err(|e| format!("queue_submit failed: {e}"))?;
            self.device
                .queue_wait_idle(self.main_queue)
                .map_err(|e| format!("queue_wait_idle failed: {e}"))?;
            self.device.free_command_buffers(self.main_pool, &cmds);
            Ok(())
        }
    }

    pub fn upload_device_local<T: bytemuck::Pod>(
        &self,
        data: &[T],
        extra_usage: vk::BufferUsageFlags,
    ) -> Result<GpuBuffer, String> {
        let bytes = bytemuck::cast_slice(data);
        let size = (bytes.len() as u64).max(16);

        let staging = self.create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            if !bytes.is_empty() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, bytes.len());
            }
        }

        let dst = self.create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_DST | extra_usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        self.run_oneshot(|cmd| unsafe {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size,
            };
            self.device.cmd_copy_buffer(cmd, staging.buffer, dst.buffer, &[region]);
        })?;

        self.destroy_buffer(&staging);
        Ok(dst)
    }

    pub fn download_buffer<T: bytemuck::Pod>(&self, src: &GpuBuffer, count: usize) -> Result<Vec<T>, String> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.create_buffer(
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        self.run_oneshot(|cmd| unsafe {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: byte_len,
            };
            self.device.cmd_copy_buffer(cmd, src.buffer, staging.buffer, &[region]);
        })?;

        let mut out = vec![T::zeroed(); count];
        unsafe {
            std::ptr::copy_nonoverlapping(
                staging.mapped,
                bytemuck::cast_slice_mut(&mut out).as_mut_ptr(),
                byte_len as usize,
            );
        }
        self.destroy_buffer(&staging);
        Ok(out)
    }

    /// Build hardware pure-triangle BLAS + 1-instance TLAS in VRAM.
    pub fn build_tlas(&self, vertices: &[[f32; 3]], num_tris: u32) -> Result<AccelBundle, String> {
        unsafe {
            let t0 = Instant::now();
            let vertex_buf = self.upload_device_local(
                vertices,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            )?;

            // --- 1. Build pure-triangle BLAS ---
            let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: vertex_buf.device_addr,
                })
                .vertex_stride(12)
                .max_vertex(num_tris * 3 - 1)
                .index_type(vk::IndexType::NONE_KHR);

            let blas_geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .flags(vk::GeometryFlagsKHR::OPAQUE)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    triangles: tri_data,
                });

            let blas_geoms = [blas_geom];
            let blas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&blas_geoms);

            let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            self.accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &blas_build_info,
                &[num_tris],
                &mut blas_sizes,
            );

            let blas_buf = self.create_buffer(
                blas_sizes.acceleration_structure_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;

            let blas = self
                .accel_fn
                .create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(blas_buf.buffer)
                        .size(blas_sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                    None,
                )
                .map_err(|e| format!("create BLAS failed: {e}"))?;

            let blas_scratch = self.create_buffer(
                blas_sizes.build_scratch_size + self.scratch_align,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let aligned_blas_scratch =
                (blas_scratch.device_addr + self.scratch_align - 1) & !(self.scratch_align - 1);

            let blas_build_full = blas_build_info
                .dst_acceleration_structure(blas)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: aligned_blas_scratch,
                });

            let blas_range = vk::AccelerationStructureBuildRangeInfoKHR {
                primitive_count: num_tris,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            };

            self.run_oneshot(|cmd| {
                self.accel_fn.cmd_build_acceleration_structures(
                    cmd,
                    &[blas_build_full],
                    &[&[blas_range]],
                );
            })?;
            self.destroy_buffer(&blas_scratch);

            // --- 2. Build 1-instance TLAS ---
            let blas_addr = self.accel_fn.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(blas),
            );

            let identity = vk::TransformMatrixKHR {
                matrix: [
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                ],
            };
            let inst = vk::AccelerationStructureInstanceKHR {
                transform: identity,
                instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xFF),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: blas_addr,
                },
            };

            let inst_bytes = std::slice::from_raw_parts(
                (&inst as *const vk::AccelerationStructureInstanceKHR) as *const u8,
                std::mem::size_of::<vk::AccelerationStructureInstanceKHR>(),
            );
            let instance_buf = self.upload_device_local(
                inst_bytes,
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            )?;

            let tlas_inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: instance_buf.device_addr,
                });

            let tlas_geom = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .flags(vk::GeometryFlagsKHR::OPAQUE)
                .geometry(vk::AccelerationStructureGeometryDataKHR {
                    instances: tlas_inst_data,
                });

            let tlas_geoms = [tlas_geom];
            let tlas_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&tlas_geoms);

            let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            self.accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tlas_build_info,
                &[1],
                &mut tlas_sizes,
            );

            let tlas_buf = self.create_buffer(
                tlas_sizes.acceleration_structure_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;

            let tlas = self
                .accel_fn
                .create_acceleration_structure(
                    &vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(tlas_buf.buffer)
                        .size(tlas_sizes.acceleration_structure_size)
                        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                    None,
                )
                .map_err(|e| format!("create TLAS failed: {e}"))?;

            let tlas_scratch = self.create_buffer(
                tlas_sizes.build_scratch_size + self.scratch_align,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let aligned_tlas_scratch =
                (tlas_scratch.device_addr + self.scratch_align - 1) & !(self.scratch_align - 1);

            let tlas_build_full = tlas_build_info
                .dst_acceleration_structure(tlas)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: aligned_tlas_scratch,
                });

            let tlas_range = vk::AccelerationStructureBuildRangeInfoKHR {
                primitive_count: 1,
                primitive_offset: 0,
                first_vertex: 0,
                transform_offset: 0,
            };

            self.run_oneshot(|cmd| {
                self.accel_fn.cmd_build_acceleration_structures(
                    cmd,
                    &[tlas_build_full],
                    &[&[tlas_range]],
                );
            })?;
            self.destroy_buffer(&tlas_scratch);

            let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
            Ok(AccelBundle {
                blas,
                blas_buf,
                blas_bytes: blas_sizes.acceleration_structure_size,
                tlas,
                tlas_buf,
                tlas_bytes: tlas_sizes.acceleration_structure_size,
                vertex_buf,
                instance_buf,
                build_ms,
            })
        }
    }

    pub fn create_compute_pipeline(
        &self,
        spv_path: &Path,
        binding_types: &[vk::DescriptorType],
        push_bytes: u32,
        capture_exec_info: bool,
    ) -> Result<ComputePipeline, String> {
        unsafe {
            let raw = fs::read(spv_path)
                .map_err(|e| format!("Failed reading SPIR-V {}: {e}", spv_path.display()))?;
            let words: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            let shader_module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| format!("create_shader_module failed: {e}"))?;

            let bindings: Vec<vk::DescriptorSetLayoutBinding> = binding_types
                .iter()
                .enumerate()
                .map(|(i, &ty)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();

            let ds_layout = self
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("create_descriptor_set_layout failed: {e}"))?;

            let pc_range = vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: push_bytes,
            };
            let set_layouts = [ds_layout];
            let pc_ranges = [pc_range];
            let mut pl_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            if push_bytes > 0 {
                pl_ci = pl_ci.push_constant_ranges(&pc_ranges);
            }
            let layout = self
                .device
                .create_pipeline_layout(&pl_ci, None)
                .map_err(|e| format!("create_pipeline_layout failed: {e}"))?;

            let entry_name = CString::new("main").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader_module)
                .name(&entry_name);

            let mut flags = vk::PipelineCreateFlags::empty();
            if capture_exec_info {
                flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
                    | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
            }

            let cp_ci = vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(stage)
                .layout(layout);

            let pipeline = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[cp_ci], None)
                .map_err(|(_, e)| format!("create_compute_pipelines failed: {e}"))?[0];

            Ok(ComputePipeline {
                layout,
                ds_layout,
                pipeline,
                shader_module,
            })
        }
    }

    pub fn allocate_and_update_ds(
        &self,
        ds_layout: vk::DescriptorSetLayout,
        tlas: Option<(u32, vk::AccelerationStructureKHR)>,
        buffers: &[(u32, &GpuBuffer)],
    ) -> Result<vk::DescriptorSet, String> {
        unsafe {
            let layouts = [ds_layout];
            let ds = self
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.desc_pool)
                        .set_layouts(&layouts),
                )
                .map_err(|e| format!("allocate_descriptor_sets failed: {e}"))?[0];

            let buf_infos: Vec<vk::DescriptorBufferInfo> = buffers
                .iter()
                .map(|(_, b)| vk::DescriptorBufferInfo {
                    buffer: b.buffer,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                })
                .collect();

            let mut writes: Vec<vk::WriteDescriptorSet> = buffers
                .iter()
                .enumerate()
                .map(|(i, &(binding, _))| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&buf_infos[i..i + 1])
                })
                .collect();

            let tlas_arr;
            let mut tlas_write_ext;
            if let Some((binding, handle)) = tlas {
                tlas_arr = [handle];
                tlas_write_ext = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&tlas_arr);
                let w = vk::WriteDescriptorSet::default()
                    .dst_set(ds)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .push_next(&mut tlas_write_ext);
                writes.push(w);
                self.device.update_descriptor_sets(&writes, &[]);
            } else {
                self.device.update_descriptor_sets(&writes, &[]);
            }

            Ok(ds)
        }
    }

    /// Query NVIDIA Vulkan driver for real compiled executable statistics & internal IR/SASS!
    pub fn inspect_pipeline(
        &self,
        pipeline: vk::Pipeline,
        label: &str,
        out_dir: &Path,
    ) -> Result<Vec<PipelineExecReport>, String> {
        unsafe {
            let pinfo = vk::PipelineInfoKHR::default().pipeline(pipeline);
            let props = self
                .pep_fn
                .get_pipeline_executable_properties(&pinfo)
                .map_err(|e| format!("get_pipeline_executable_properties failed: {e}"))?;

            let mut reports = Vec::new();
            for (ei, prop) in props.iter().enumerate() {
                let name = CStr::from_ptr(prop.name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let einfo = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline)
                    .executable_index(ei as u32);

                let raw_stats = self
                    .pep_fn
                    .get_pipeline_executable_statistics(&einfo)
                    .unwrap_or_default();

                let mut stats = Vec::new();
                for s in &raw_stats {
                    let sname = CStr::from_ptr(s.name.as_ptr()).to_string_lossy().into_owned();
                    let val = match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                            format!("{}", s.value.b32 != 0)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                            format!("{}", s.value.i64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                            format!("{}", s.value.u64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                            format!("{:.4}", s.value.f64)
                        }
                        _ => "?".to_string(),
                    };
                    stats.push((sname, val));
                }

                // Fetch internal representations (on NVIDIA, may expose compiled IR/assembly)
                let mut ir_names = Vec::new();
                let mut ir_dump_paths = Vec::new();
                let mut ir_count = 0u32;
                let res1 = (self.pep_fn.fp().get_pipeline_executable_internal_representations_khr)(
                    self.device.handle(),
                    &einfo,
                    &mut ir_count,
                    std::ptr::null_mut(),
                );
                if res1 == vk::Result::SUCCESS && ir_count > 0 {
                    let mut ir_structs =
                        vec![vk::PipelineExecutableInternalRepresentationKHR::default(); ir_count as usize];
                    let _ = (self.pep_fn.fp().get_pipeline_executable_internal_representations_khr)(
                        self.device.handle(),
                        &einfo,
                        &mut ir_count,
                        ir_structs.as_mut_ptr(),
                    );
                    let mut bufs: Vec<Vec<u8>> = ir_structs
                        .iter()
                        .map(|ir| vec![0u8; ir.data_size])
                        .collect();
                    for (k, ir) in ir_structs.iter_mut().enumerate() {
                        ir.p_data = bufs[k].as_mut_ptr() as *mut std::ffi::c_void;
                    }
                    let _ = (self.pep_fn.fp().get_pipeline_executable_internal_representations_khr)(
                        self.device.handle(),
                        &einfo,
                        &mut ir_count,
                        ir_structs.as_mut_ptr(),
                    );
                    for (k, ir) in ir_structs.iter().enumerate() {
                        let ir_name = CStr::from_ptr(ir.name.as_ptr())
                            .to_string_lossy()
                            .into_owned();
                        ir_names.push(ir_name.clone());
                        let safe = ir_name
                            .chars()
                            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                            .collect::<String>();
                        let ext = if ir.is_text != 0 { "txt" } else { "bin" };
                        let dump_path = out_dir.join(format!("ir_{label}_{ei}_{safe}.{ext}"));
                        if ir.is_text != 0 {
                            let bytes = &bufs[k];
                            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
                            let _ = fs::write(&dump_path, &bytes[..end]);
                        } else {
                            let _ = fs::write(&dump_path, &bufs[k]);
                        }
                        ir_dump_paths.push(dump_path.to_string_lossy().into_owned());
                    }
                }

                reports.push(PipelineExecReport {
                    name,
                    subgroup_size: prop.subgroup_size,
                    stats,
                    ir_names,
                    ir_dump_paths,
                });
            }
            Ok(reports)
        }
    }

    /// Time a compute dispatch on hardware GPU timestamps (returns GPU ms).
    pub fn timed_dispatch(
        &self,
        pipeline: &ComputePipeline,
        ds: vk::DescriptorSet,
        push: &[u8],
        groups_x: u32,
        groups_y: u32,
        groups_z: u32,
    ) -> Result<f64, String> {
        unsafe {
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.main_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("alloc cmd failed: {e}"))?[0];

            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin failed: {e}"))?;

            self.device.cmd_reset_query_pool(cmd, self.query_pool, 0, 2);
            self.device
                .cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, self.query_pool, 0);

            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[ds],
                &[],
            );
            if !push.is_empty() {
                self.device.cmd_push_constants(
                    cmd,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            self.device.cmd_dispatch(cmd, groups_x, groups_y, groups_z);

            self.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query_pool,
                1,
            );

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end failed: {e}"))?;

            let cmds = [cmd];
            self.device
                .queue_submit(
                    self.main_queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    vk::Fence::null(),
                )
                .map_err(|e| format!("submit failed: {e}"))?;
            self.device
                .queue_wait_idle(self.main_queue)
                .map_err(|e| format!("wait_idle failed: {e}"))?;
            self.device.free_command_buffers(self.main_pool, &cmds);

            let mut ts = [0u64; 2];
            self.device
                .get_query_pool_results(
                    self.query_pool,
                    0,
                    &mut ts,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .map_err(|e| format!("get_query_pool_results failed: {e}"))?;

            let ns = (ts[1].saturating_sub(ts[0])) as f64 * self.timestamp_period_ns;
            Ok(ns / 1e6)
        }
    }

    /// Submit `repeats` dispatches of ONE workload in a single command buffer (apples-to-apples with concurrent_submit).
    pub fn single_batch_submit(
        &self,
        pipe: &ComputePipeline,
        ds: vk::DescriptorSet,
        push: &[u8],
        gx: u32,
        repeats: u32,
        use_async: bool,
    ) -> Result<f64, String> {
        unsafe {
            let (pool, queue) = if use_async {
                (self.async_pool, self.async_queue)
            } else {
                (self.main_pool, self.main_queue)
            };
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("alloc cmd: {e}"))?[0];

            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin: {e}"))?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[ds],
                &[],
            );
            if !push.is_empty() {
                self.device.cmd_push_constants(
                    cmd,
                    pipe.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            for _ in 0..repeats {
                self.device.cmd_dispatch(cmd, gx, 1, 1);
            }
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end: {e}"))?;

            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("fence: {e}"))?;
            let ca = [cmd];
            let t0 = Instant::now();
            self.device
                .queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&ca)], fence)
                .map_err(|e| format!("submit: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait: {e}"))?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(pool, &ca);
            Ok(ms)
        }
    }

    /// Submit two compute workloads concurrently on main_queue and async_queue, returning wall-clock ms.
    pub fn concurrent_submit(
        &self,
        pipe_a: &ComputePipeline,
        ds_a: vk::DescriptorSet,
        push_a: &[u8],
        gx_a: u32,
        repeats_a: u32,
        pipe_b: &ComputePipeline,
        ds_b: vk::DescriptorSet,
        push_b: &[u8],
        gx_b: u32,
        repeats_b: u32,
    ) -> Result<f64, String> {
        unsafe {
            let cmd_a = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.main_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("alloc cmd_a: {e}"))?[0];

            let cmd_b = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.async_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("alloc cmd_b: {e}"))?[0];

            let record = |cmd: vk::CommandBuffer, p: &ComputePipeline, ds: vk::DescriptorSet, push: &[u8], gx: u32, reps: u32| -> Result<(), String> {
                self.device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| format!("begin: {e}"))?;
                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                self.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[ds], &[]);
                if !push.is_empty() {
                    self.device.cmd_push_constants(cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                }
                for _ in 0..reps {
                    self.device.cmd_dispatch(cmd, gx, 1, 1);
                }
                self.device.end_command_buffer(cmd).map_err(|e| format!("end: {e}"))?;
                Ok(())
            };

            record(cmd_a, pipe_a, ds_a, push_a, gx_a, repeats_a)?;
            record(cmd_b, pipe_b, ds_b, push_b, gx_b, repeats_b)?;

            let fence_a = self.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;
            let fence_b = self.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("fence: {e}"))?;

            let ca = [cmd_a];
            let cb = [cmd_b];
            let t0 = Instant::now();
            self.device.queue_submit(self.main_queue, &[vk::SubmitInfo::default().command_buffers(&ca)], fence_a).map_err(|e| format!("sub a: {e}"))?;
            self.device.queue_submit(self.async_queue, &[vk::SubmitInfo::default().command_buffers(&cb)], fence_b).map_err(|e| format!("sub b: {e}"))?;
            self.device.wait_for_fences(&[fence_a, fence_b], true, u64::MAX).map_err(|e| format!("wait: {e}"))?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            self.device.destroy_fence(fence_a, None);
            self.device.destroy_fence(fence_b, None);
            self.device.free_command_buffers(self.main_pool, &ca);
            self.device.free_command_buffers(self.async_pool, &cb);
            Ok(ms)
        }
    }
}
