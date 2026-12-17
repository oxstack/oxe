//! Standalone qualification device following gpu/resident.rs. BDA needs
//! allocation flags and a push layout different from Resident's descriptors.
use super::Result;
use ash::{vk, Entry};
use std::time::Instant;
const STAGE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const CS: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
pub const WORDS: usize = 1 << 21;
const SIZE: u64 = WORDS as u64 * 4;
struct Context {
    loader: Entry,
    instance: ash::Instance,
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: Device::drop has retired the child device first.
        unsafe { self.instance.destroy_instance(None) }
    }
}
pub struct Device {
    _ctx: Context,
    d: ash::Device,
    q: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    layout: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    addr: u64,
}
impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: exclusive owner, null handles allowed on partial construction.
        unsafe {
            let d = &self.d;
            let _ = d.device_wait_idle();
            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            for p in self.pipes.drain(..) {
                d.destroy_pipeline(p, None)
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_buffer(self.buf, None);
            d.free_memory(self.mem, None);
            d.destroy_device(None);
        }
    }
}
impl Device {
    pub fn new() -> Result<Self> {
        let available = std::fs::read_to_string("/proc/meminfo")?;
        let kib = available
            .lines()
            .find(|s| s.starts_with("MemAvailable:"))
            .and_then(|s| s.split_whitespace().nth(1))
            .ok_or("missing MemAvailable")?
            .parse::<u64>()?;
        if kib < (1536 + 64) * 1024 {
            return Err("insufficient system headroom".into());
        }
        // SAFETY: loader, instance and device are owned in dependency order.
        // All feature chains and queue priorities live through their calls.
        unsafe {
            let loader = Entry::load()?;
            let api = vk::make_api_version(0, 1, 4, 0);
            let app = vk::ApplicationInfo::default().api_version(api);
            let instance = loader.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let ctx = Context { loader, instance };
            let i = &ctx.instance;
            for p in i.enumerate_physical_devices()? {
                let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
                i.get_physical_device_properties2(p, &mut props);
                let prop = props.properties;
                if prop.api_version < api
                    || prop.device_type == vk::PhysicalDeviceType::CPU
                    || !sub.supported_stages.contains(STAGE)
                    || !sub
                        .supported_operations
                        .contains(vk::SubgroupFeatureFlags::ARITHMETIC)
                {
                    continue;
                }
                let Some(f) = i
                    .get_physical_device_queue_family_properties(p)
                    .iter()
                    .position(|x| x.queue_flags.contains(vk::QueueFlags::COMPUTE))
                else {
                    continue;
                };
                let mut v = vk::PhysicalDeviceVulkan12Features::default();
                i.get_physical_device_features2(
                    p,
                    &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut v),
                );
                if v.buffer_device_address == 0 || v.shader_float16 == 0 || v.shader_int8 == 0 {
                    continue;
                }
                let types = i.get_physical_device_memory_properties(p);
                let mut exts = vec![];
                let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
                let coop = sub.subgroup_size == 32
                    && v.vulkan_memory_model != 0
                    && i.enumerate_device_extension_properties(p)?.iter().any(|x| {
                        x.extension_name_as_c_str().ok() == Some(ash::khr::cooperative_matrix::NAME)
                    })
                    && {
                        i.get_physical_device_features2(
                            p,
                            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut matrix),
                        );
                        let mut stages =
                            vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
                        i.get_physical_device_properties2(
                            p,
                            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut stages),
                        );
                        matrix.cooperative_matrix != 0
                            && stages.cooperative_matrix_supported_stages.contains(STAGE)
                            && ash::khr::cooperative_matrix::Instance::new(&ctx.loader, i)
                                .get_physical_device_cooperative_matrix_properties(p)?
                                .iter()
                                .any(|t| {
                                    t.scope == vk::ScopeKHR::SUBGROUP
                                        && [t.m_size, t.n_size, t.k_size] == [8; 3]
                                        && [t.a_type, t.b_type, t.c_type, t.result_type]
                                            == [vk::ComponentTypeKHR::FLOAT32; 4]
                                        && t.saturating_accumulation == 0
                                })
                    };
                let mut features = vk::PhysicalDeviceVulkan12Features::default()
                    .buffer_device_address(true)
                    .shader_float16(true)
                    .shader_int8(true)
                    .vulkan_memory_model(coop);
                let queues = [vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(f as u32)
                    .queue_priorities(&[1.])];
                let mut info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .push_next(&mut features);
                if coop {
                    exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
                    info = info.push_next(&mut matrix)
                }
                let d = i.create_device(p, &info.enabled_extension_names(&exts), None)?;
                let mut g = Self {
                    _ctx: ctx,
                    q: d.get_device_queue(f as u32, 0),
                    d,
                    pool: Default::default(),
                    cmd: Default::default(),
                    layout: Default::default(),
                    fence: Default::default(),
                    pipes: vec![],
                    buf: Default::default(),
                    mem: Default::default(),
                    addr: 0,
                };
                let d = &g.d;
                g.pool = d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(f as u32)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?;
                g.cmd = d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(g.pool)
                        .command_buffer_count(1),
                )?[0];
                g.fence = d.create_fence(&Default::default(), None)?;
                g.layout = d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&[
                        vk::PushConstantRange::default().stage_flags(STAGE).size(24),
                    ]),
                    None,
                )?;
                g.buf = d.create_buffer(
                    &vk::BufferCreateInfo::default().size(SIZE).usage(
                        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::STORAGE_BUFFER,
                    ),
                    None,
                )?;
                let req = d.get_buffer_memory_requirements(g.buf);
                let flags = vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::DEVICE_LOCAL;
                let ty = (0..types.memory_type_count)
                    .find(|&j| {
                        req.memory_type_bits & (1 << j) != 0
                            && types.memory_types[j as usize]
                                .property_flags
                                .contains(flags)
                    })
                    .ok_or("no coherent local heap")?;
                let heap =
                    types.memory_heaps[types.memory_types[ty as usize].heap_index as usize].size;
                if req.size > 16 << 20 || req.size > heap / 16 {
                    return Err("arena exceeds budget".into());
                }
                let mut flags = vk::MemoryAllocateFlagsInfo::default()
                    .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                g.mem = d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(ty)
                        .push_next(&mut flags),
                    None,
                )?;
                d.bind_buffer_memory(g.buf, g.mem, 0)?;
                g.addr = d.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(g.buf),
                );
                if g.addr == 0 {
                    return Err("null BDA".into());
                }
                eprintln!(
                    "heap={heap} allocation={} subgroup={} coop={coop}",
                    req.size, sub.subgroup_size
                );
                g.pipeline(include_bytes!(concat!(env!("OUT_DIR"), "/quant.spv")))?;
                g.pipeline(include_bytes!(concat!(env!("OUT_DIR"), "/step.spv")))?;
                if coop {
                    g.pipeline(include_bytes!(concat!(env!("OUT_DIR"), "/coop.spv")))?
                }
                return Ok(g);
            }
            Err("requires hardware Vulkan 1.4, subgroup arithmetic, BDA, FP16 and INT8".into())
        }
    }
    pub fn cooperative(&self) -> bool {
        self.pipes.len() == 3
    }
    fn pipeline(&mut self, bytes: &[u8]) -> Result<()> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
        // SAFETY: only build-time validated modules with the fixed push ABI.
        unsafe {
            let module = self
                .d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .module(module)
                        .stage(STAGE)
                        .name(c"main"),
                );
            let result = self
                .d
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            self.d.destroy_shader_module(module, None);
            self.pipes.push(result.map_err(|(_, e)| e)?[0]);
        }
        Ok(())
    }
    pub fn transfer(&mut self, host: &mut [f32], upload: bool) -> Result<()> {
        assert_eq!(host.len(), WORDS);
        // SAFETY: coherent dedicated allocation, distinct equal-length regions,
        // no in-flight work. Initialization covers the entire arena before use.
        unsafe {
            let p = self
                .d
                .map_memory(self.mem, 0, SIZE, vk::MemoryMapFlags::empty())?
                .cast::<f32>();
            if upload {
                std::ptr::copy_nonoverlapping(host.as_ptr(), p, WORDS)
            } else {
                std::ptr::copy_nonoverlapping(p, host.as_mut_ptr(), WORDS)
            }
            self.d.unmap_memory(self.mem);
        }
        Ok(())
    }
    // Each tuple selects a pipeline, operation and dispatch grid. Only the
    // trusted fixed-shape schedule constructs these, never GGUF dimensions.
    pub fn run(&mut self, passes: &[(usize, u32, u32, u32)]) -> Result<f64> {
        // SAFETY: fence serializes reuse. Each dispatch publishes its writes
        // before the next stage reads them or a coherent host mapping begins.
        unsafe {
            let d = &self.d;
            let c = self.cmd;
            for &(pipe, op, x, y) in passes {
                let valid = match pipe {
                    0 => op < 7 && x == 32,
                    1 => {
                        op <= 9
                            && x == match op {
                                0 => 4,
                                4 | 6 => 8,
                                _ => 1,
                            }
                    }
                    2 => self.cooperative() && x == 4 && y == 1,
                    _ => false,
                };
                if !valid || !(1..=8).contains(&y) {
                    return Err("invalid dispatch".into());
                }
            }
            d.reset_fences(&[self.fence])?;
            d.reset_command_buffer(c, Default::default())?;
            d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default())?;
            for &(pipe, op, x, y) in passes {
                d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, self.pipes[pipe]);
                let a = self.addr.to_ne_bytes();
                let mut pc = [0; 24];
                let weights = if pipe == 0 {
                    self.addr
                        .checked_add((super::WEIGHTS * 4) as u64)
                        .ok_or("weight address overflow")?
                } else {
                    self.addr
                };
                pc[..8].copy_from_slice(&weights.to_ne_bytes());
                pc[8..16].copy_from_slice(&a);
                pc[16..20].copy_from_slice(&op.to_ne_bytes());
                pc[20..].copy_from_slice(&y.to_ne_bytes());
                d.cmd_push_constants(c, self.layout, STAGE, 0, &pc);
                d.cmd_dispatch(c, x, y, 1);
                d.cmd_pipeline_barrier(
                    c,
                    CS,
                    CS | vk::PipelineStageFlags::HOST,
                    Default::default(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE
                                | vk::AccessFlags::HOST_READ,
                        )],
                    &[],
                    &[],
                );
            }
            d.end_command_buffer(c)?;
            let start = Instant::now();
            d.queue_submit(
                self.q,
                &[vk::SubmitInfo::default().command_buffers(&[c])],
                self.fence,
            )?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            Ok(start.elapsed().as_secs_f64() * 1e6)
        }
    }
}
