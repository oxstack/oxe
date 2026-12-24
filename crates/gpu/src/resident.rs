//! Experimental full-forward graph and coherent CPU prompt handoff. Only two fixed GGUF geometries are admitted.
//! MiniCPM5 stages selected experts for short prompts and whole layers across long prompts.
use crate::spirv_jit::*;
use ash::{vk, Device, Entry, Instance};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const CONTEXT_ROWS: u32 = CTX;
const COMPUTE: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
const STAGE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;

struct Context {
    _loader: Entry,
    instance: Instance,
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the GPU owner destroys its logical device before dropping this field.
        unsafe { self.instance.destroy_instance(None) }
    }
}
#[derive(Default, Clone)]
struct Buffer {
    // Exposed address of the coherent mapping, owned until device teardown.
    mapped: Option<usize>,
    handle: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
}
/// Per-device immutable shader choices. Pipelines never cross device instances.
#[derive(Default, Clone, Copy)]
pub struct PackedOptions {
    pub fp16_kv: bool,
    pub fp16_prompt: bool,
}
// Each packed projection fold belongs to one subgroup. Keep
// each row's serial dot order, sharing only the unpacked weights.
fn verification_rows(rows: u32, fused: bool, m2: bool) -> u32 {
    if (fused || m2) && rows <= 8 {
        rows
    } else {
        1 << rows.trailing_zeros().min(2)
    }
}

#[cfg(target_os = "linux")]
mod cache;
struct Gpu {
    #[cfg(target_os = "linux")]
    props: vk::PhysicalDeviceProperties,
    #[cfg(target_os = "linux")]
    disk: Option<cache::Store>,
    compile_time: Duration,
    options: PackedOptions,
    supports_half: bool,
    _ctx: Context,
    device: Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    // Two widths, each with a full-score and a compact winner recording.
    replay: [Option<vk::CommandBuffer>; 4],
    fence: vk::Fence,
    queries: vk::QueryPool,
    period: f64,
    timestamp_bits: u32,
    bindings: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    sets: vk::DescriptorPool,
    mem: vk::PhysicalDeviceMemoryProperties,
    limit: u64,
    budget: u64,
    width: u32,
    m2: bool,
    exportable: bool,
    cooperative: bool,
    buffers: Vec<Buffer>,
    pipelines: HashMap<(Op, u32, bool, bool), vk::Pipeline>,
    emit_time: Duration,
    descriptors: HashMap<(usize, usize), vk::DescriptorSet>,
}
impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: partial construction uses null handles. Wait even on a failed fence.
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            d.destroy_command_pool(self.pool, None);
            d.destroy_query_pool(self.queries, None);
            d.destroy_fence(self.fence, None);
            for p in self.pipelines.values() {
                d.destroy_pipeline(*p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.sets, None);
            d.destroy_descriptor_set_layout(self.bindings, None);
            for b in &self.buffers {
                if b.mapped.is_some() {
                    d.unmap_memory(b.mem);
                }
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.mem, None);
            }
            d.destroy_device(None);
        }
    }
}
/// Export an initialized 16 KiB storage allocation for an external-memory
/// capability check. No model state or outstanding GPU work is shared.
#[cfg(target_os = "linux")]
pub fn dma_buf_probe() -> Result<std::fs::File> {
    let mut gpu = Gpu::new(1 << 20)?;
    let slot = gpu.alloc_buffer(16384, Some(&[0; 16384]), true)?;
    gpu.export_buffer(slot)
}

impl Gpu {
    #[cfg(target_os = "linux")]
    fn export_buffer(&self, slot: usize) -> Result<std::fs::File> {
        use std::os::fd::FromRawFd;
        let ext = ash::khr::external_memory_fd::Device::new(&self._ctx.instance, &self.device);
        let info = vk::MemoryGetFdInfoKHR::default()
            .memory(self.buffers[slot].mem)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        // SAFETY: this dedicated allocation was created for DMA-BUF export.
        // There are no pending submissions and Vulkan transfers fd ownership.
        let fd = unsafe { std::fs::File::from_raw_fd(ext.get_memory_fd(&info)?) };
        Ok(fd)
    }

    fn new(budget: u64) -> Result<Self> {
        // SAFETY: loader outlives the instance, queue family and device come from it.
        // All temporary Vulkan create-info pointers remain valid through their calls.
        unsafe {
            let loader = Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = loader.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            let ctx = Context {
                _loader: loader,
                instance,
            };
            let i = &ctx.instance;
            let (p, family, width, limit) = i
                .enumerate_physical_devices()?
                .into_iter()
                .find_map(|p| {
                    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
                    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
                    i.get_physical_device_properties2(p, &mut props);
                    let prop = props.properties;
                    if prop.api_version < vk::API_VERSION_1_3
                        || prop.device_type == vk::PhysicalDeviceType::CPU
                        || !matches!(sub.subgroup_size, 32 | 64)
                        || !sub.supported_stages.contains(STAGE)
                        || !sub
                            .supported_operations
                            .contains(vk::SubgroupFeatureFlags::ARITHMETIC)
                        || prop.limits.max_memory_allocation_count < 512
                    {
                        return None;
                    }
                    let f = i
                        .get_physical_device_queue_family_properties(p)
                        .iter()
                        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
                    Some((
                        p,
                        f as u32,
                        sub.subgroup_size,
                        u64::from(prop.limits.max_storage_buffer_range),
                    ))
                })
                .ok_or("requires Vulkan 1.3 with 32/64-wide compute subgroup arithmetic")?;
            let mem = i.get_physical_device_memory_properties(p);
            let heap = mem.memory_types[..mem.memory_type_count as usize]
                .iter()
                .find(|t| {
                    t.property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT
                            | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    )
                })
                .ok_or("no coherent unified heap")?
                .heap_index as usize;
            let budget = budget.min(mem.memory_heaps[heap].size);
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family)
                .queue_priorities(&[1.])];
            let available = i.enumerate_device_extension_properties(p)?;
            let supports = |name| {
                available
                    .iter()
                    .any(|x| x.extension_name_as_c_str().ok() == Some(name))
            };
            let mut extensions = Vec::new();
            let dma = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
            let exportable = cfg!(target_os = "linux")
                && supports(ash::khr::external_memory_fd::NAME)
                && supports(ash::ext::external_memory_dma_buf::NAME)
                && {
                    let mut props = vk::ExternalBufferProperties::default();
                    i.get_physical_device_external_buffer_properties(
                        p,
                        &vk::PhysicalDeviceExternalBufferInfo::default()
                            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                            .handle_type(dma),
                        &mut props,
                    );
                    props
                        .external_memory_properties
                        .external_memory_features
                        .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                };
            if exportable {
                extensions.extend([
                    ash::khr::external_memory_fd::NAME.as_ptr(),
                    ash::ext::external_memory_dma_buf::NAME.as_ptr(),
                ]);
            }
            let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut memory = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
            let mut half = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut supports_half = false;
            let cooperative = width == 32 && supports(ash::khr::cooperative_matrix::NAME) && {
                i.get_physical_device_features2(
                    p,
                    &mut vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut matrix)
                        .push_next(&mut half)
                        .push_next(&mut memory),
                );
                let mut props = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
                i.get_physical_device_properties2(
                    p,
                    &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
                );
                let extension = ash::khr::cooperative_matrix::Instance::new(&ctx._loader, i);
                let tuples = extension.get_physical_device_cooperative_matrix_properties(p)?;
                let matches = |input| {
                    tuples.iter().any(|m| {
                        m.scope == vk::ScopeKHR::SUBGROUP
                            && [m.m_size, m.n_size, m.k_size] == [8; 3]
                            && [m.a_type, m.b_type, m.c_type, m.result_type]
                                == [
                                    input,
                                    input,
                                    vk::ComponentTypeKHR::FLOAT32,
                                    vk::ComponentTypeKHR::FLOAT32,
                                ]
                            && m.saturating_accumulation == 0
                    })
                };
                supports_half = half.shader_float16 != 0 && matches(vk::ComponentTypeKHR::FLOAT16);
                matrix.cooperative_matrix != 0
                    && memory.vulkan_memory_model != 0
                    && props.cooperative_matrix_supported_stages.contains(STAGE)
                    && matches(vk::ComponentTypeKHR::FLOAT32)
            };
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
            let mut matrix =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut memory =
                vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
            if cooperative {
                extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
                info = info.push_next(&mut matrix).push_next(&mut memory);
            }
            let mut fp16 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
            if cooperative && supports_half {
                info = info.push_next(&mut fp16);
            }
            let device = i.create_device(p, &info.enabled_extension_names(&extensions), None)?;
            let queue = device.get_device_queue(family, 0);
            let props = i.get_physical_device_properties(p);
            let mut g = Self {
                // Asahi Vulkan on the base Apple M2.
                m2: cfg!(target_os = "linux")
                    && width == 32
                    && props.vendor_id == 0x10005
                    && props.device_id == 0x8112
                    && props.api_version >= vk::make_api_version(0, 1, 4, 0),
                options: Default::default(),
                supports_half: cooperative && supports_half,
                queries: Default::default(),
                period: f64::from(props.limits.timestamp_period),
                timestamp_bits: i.get_physical_device_queue_family_properties(p)[family as usize]
                    .timestamp_valid_bits,
                _ctx: ctx,
                device,
                queue,
                mem,
                width,
                exportable,
                cooperative,
                limit,
                budget,
                pool: Default::default(),
                cmd: Default::default(),
                replay: [None; 4],
                fence: Default::default(),
                bindings: Default::default(),
                layout: Default::default(),
                sets: Default::default(),
                buffers: vec![],
                pipelines: HashMap::new(),
                descriptors: HashMap::new(),
                emit_time: Duration::ZERO,
                compile_time: Duration::ZERO,
                #[cfg(target_os = "linux")]
                props,
                #[cfg(target_os = "linux")]
                disk: None,
            };
            let d = &g.device;
            g.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            g.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(g.pool)
                    .command_buffer_count(1),
            )?[0];
            g.fence = d.create_fence(&Default::default(), None)?;
            let storage = vk::DescriptorType::STORAGE_BUFFER;
            let bindings = [0, 1, 2, 3].map(|j| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(j)
                    .descriptor_type(storage)
                    .descriptor_count(1)
                    .stage_flags(STAGE)
            });
            g.bindings = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            g.sets = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(512)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty: storage,
                        descriptor_count: 2048,
                    }]),
                None,
            )?;
            g.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[g.bindings])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .stage_flags(STAGE)
                        .size(12)]),
                None,
            )?;
            Ok(g)
        }
    }
    fn alloc(&mut self, size: u64, init: Option<&[u8]>) -> Result<usize> {
        self.alloc_buffer(size, init, false)
    }
    fn alloc_buffer(&mut self, size: u64, init: Option<&[u8]>, export: bool) -> Result<usize> {
        if export && !self.exportable {
            return Err("streamed handoff requires DMA-BUF export".into());
        }
        if size > self.limit || size == 0 || !size.is_multiple_of(4) || self.buffers.len() >= 512 {
            return Err(format!("unsupported storage size {size}, limit {}", self.limit).into());
        }
        let index = self.buffers.len();
        // SAFETY: buffer owns a dedicated compatible allocation. Initialization is
        // complete before any submission and the source slice has the exact size.
        unsafe {
            let d = &self.device;
            let b = self.buffers.push_mut(Buffer {
                size,
                ..Default::default()
            });
            let dma = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(dma);
            let mut info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
            if export {
                info = info.push_next(&mut external);
            }
            b.handle = d.create_buffer(&info, None)?;
            let req = d.get_buffer_memory_requirements(b.handle);
            self.budget = self
                .budget
                .checked_sub(req.size)
                .ok_or("insufficient unified memory budget")?;
            let flags = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let ty = (0..self.mem.memory_type_count)
                .find(|&j| {
                    req.memory_type_bits & (1 << j) != 0
                        && self.mem.memory_types[j as usize]
                            .property_flags
                            .contains(flags)
                })
                .ok_or("no coherent unified memory")?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(b.handle);
            let mut output = vk::ExportMemoryAllocateInfo::default().handle_types(dma);
            let mut alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            if export {
                alloc = alloc.push_next(&mut dedicated).push_next(&mut output);
            }
            b.mem = d.allocate_memory(&alloc, None)?;
            d.bind_buffer_memory(b.handle, b.mem, 0)?;
            if let Some(data) = init {
                assert_eq!(data.len() as u64, size);
                let ptr = d.map_memory(b.mem, 0, size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast(), data.len());
                d.unmap_memory(b.mem);
            }
        }
        Ok(index)
    }
    fn repack(
        &mut self,
        data: &[u8],
        src: usize,
        dst: usize,
        convert: fn(&[u8], &mut [u8]),
    ) -> Result<usize> {
        let size = (data.len() / src)
            .checked_mul(dst)
            .ok_or("repack size overflow")?;
        let index = self.alloc(size as u64, None)?;
        let b = &self.buffers[index];
        // SAFETY: dedicated coherent buffer, fully written before descriptor
        // use. No Rust reference survives the unmap.
        unsafe {
            let ptr = self
                .device
                .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?;
            let out = std::slice::from_raw_parts_mut(ptr.cast(), size);
            for (input, output) in data.chunks_exact(src).zip(out.chunks_exact_mut(dst)) {
                convert(input, output);
            }
            self.device.unmap_memory(b.mem);
        }
        Ok(index)
    }
    fn pipeline(&mut self, op: Op, rows: u32, narrow: bool, replay: bool) -> Result<vk::Pipeline> {
        // Specialize only passes that consume the absolute position.
        let replay = replay && op.replay_position();
        if let Some(&p) = self.pipelines.get(&(op, rows, narrow, replay)) {
            return Ok(p);
        }
        let start = Instant::now();
        let code = emit(
            op,
            self.width,
            self.options.fp16_kv,
            self.options.fp16_prompt,
            rows,
            narrow,
            replay,
        );
        self.emit_time += start.elapsed();
        // SAFETY: generated compute modules use this exact four-binding ABI.
        unsafe {
            let d = &self.device;
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .module(module)
                        .stage(STAGE)
                        .name(c"main"),
                );
            let start = Instant::now();
            let create = |cache| -> Result<_> {
                match d.create_compute_pipelines(cache, &[info], None) {
                    Ok(p) => Ok(p[0]),
                    Err((partial, e)) => {
                        for p in partial {
                            d.destroy_pipeline(p, None);
                        }
                        Err(e.into())
                    }
                }
            };
            #[cfg(target_os = "linux")]
            let result = match &mut self.disk {
                Some(store) => store.compile(d, &code, create),
                None => create(vk::PipelineCache::null()),
            };
            #[cfg(not(target_os = "linux"))]
            let result = create(vk::PipelineCache::null());
            self.compile_time += start.elapsed();
            d.destroy_shader_module(module, None);
            let p = result?;
            self.pipelines.insert((op, rows, narrow, replay), p);
            Ok(p)
        }
    }
    fn descriptor(&mut self, a: usize, b: usize) -> Result<vk::DescriptorSet> {
        if let Some(&set) = self.descriptors.get(&(a, b)) {
            return Ok(set);
        }
        // SAFETY: all buffers outlive the immutable descriptor set.
        unsafe {
            let set = self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.sets)
                    .set_layouts(&[self.bindings]),
            )?[0];
            for (binding, j) in [a, b, 0, 1].into_iter().enumerate() {
                let buf = &self.buffers[j];
                let info = [vk::DescriptorBufferInfo::default()
                    .buffer(buf.handle)
                    .range(buf.size)];
                self.device.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&info)],
                    &[],
                );
            }
            self.descriptors.insert((a, b), set);
            Ok(set)
        }
    }
}

#[derive(Clone, Copy)]
struct Pass {
    op: Op,
    set: vk::DescriptorSet,
    kv: u32,
}
/// Retain the original Q4_K scale/min header. Store the three most
/// significant bits in three 32-lane bit planes per group.
fn compact_block(src: &[u8], dst: &mut [u8]) {
    dst[..16].copy_from_slice(&src[..16]);
    for g in 0..8 {
        let mut planes = [0u32; 3];
        for lane in 0..32 {
            let q = src[16 + g / 2 * 32 + lane] >> (4 * (g % 2));
            for (bit, plane) in planes.iter_mut().enumerate() {
                *plane |= u32::from((q >> (bit + 1)) & 1) << lane;
            }
        }
        for (j, v) in planes.into_iter().enumerate() {
            let off = 16 + 12 * g + 4 * j;
            dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

// Eight Q8_0 blocks share an aligned 16-byte scale header.
fn vector_eight(src: &[u8], dst: &mut [u8]) {
    for (j, block) in src.as_chunks::<34>().0.iter().enumerate() {
        dst[2 * j..2 * j + 2].copy_from_slice(&block[..2]);
        dst[16 + 32 * j..48 + 32 * j].copy_from_slice(&block[2..]);
    }
}

/// Convert biased Q6_K codes to signed six-bit two’s complement. A lane reads one aligned uvec4 for 16
/// consecutive inputs. Three words contain five codes each, and the
/// final word holds d, signed group scale and the sixteenth code.
fn vector_block(src: &[u8], dst: &mut [u8]) {
    for (group, out) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let mut words = [0u32; 4];
        for j in 0..16 {
            let i = 16 * group + j;
            let g = i / 32 % 4;
            let lo = src[i / 128 * 64 + i % 64] >> (4 * (g / 2));
            let hi = src[128 + i / 128 * 32 + i % 32] >> (2 * g);
            let q = u32::from((lo & 15) | ((hi & 3) << 4)) ^ 32;
            if j == 15 {
                words[3] = q << 24;
            } else {
                words[j / 5] |= q << (6 * (j % 5));
            }
        }
        words[3] |= u32::from_le_bytes([src[208], src[209], src[192 + group], 0]);
        for (bytes, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            bytes.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Compress each signed strip into three words. Their spare high bits
/// carry code 15. Retain the original 18 scale bytes once per block.
fn triple_block(src: &[u8], dst: &mut [u8]) {
    // Form sixteen independent bytes in parallel. Mask after shifting to
    // discard the adjacent byte's bits. Pack directly without materializing
    // a second, 256-byte representation of the entire block.
    let low_mask = u128::from_ne_bytes([15; 16]);
    let high_mask = u128::from_ne_bytes([3; 16]);
    let bias = u128::from_ne_bytes([32; 16]);
    let load = |i: usize| u128::from_le_bytes(src[i..i + 16].try_into().unwrap());
    for (g, out) in dst[..192].as_chunks_mut::<12>().0.iter_mut().enumerate() {
        let lo = load(g / 8 * 64 + g % 4 * 16) >> (4 * (g / 4 % 2));
        let hi = load(128 + g / 8 * 32 + g % 2 * 16) >> (2 * (g / 2 % 4));
        let codes = (((lo & low_mask) | ((hi & high_mask) << 4)) ^ bias).to_le_bytes();
        for (j, bytes) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let mut word = (u32::from(codes[15]) >> (2 * j)) << 30;
            for k in 0..5 {
                word |= u32::from(codes[j * 5 + k]) << (6 * k);
            }
            *bytes = word.to_le_bytes();
        }
    }
    dst[192..210].copy_from_slice(&src[192..]);
    dst[210..].fill(0);
}

// MiniCPM5 starts with a dense layer. Routed layers 1 through 27 alternate banks.
// Preserve expert numbers so that the router and combine need no remapping.
fn bank_key(name: &str, key: &str) -> Result<(u32, String)> {
    Ok((
        name.split('.')
            .nth(1)
            .ok_or("missing layer")?
            .parse::<u32>()?
            % 2,
        key.to_owned(),
    ))
}
const STREAM_ROWS: u32 = 64;
fn streamed_projection(name: &str) -> Option<&str> {
    let (layer, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
    ((1..28).contains(&layer.parse::<u32>().ok()?)
        && matches!(
            suffix,
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
        ))
    .then_some(suffix)
}
#[derive(Default)]
struct Streaming {
    #[cfg(target_os = "linux")]
    direct: Option<std::fs::File>,
    slots: HashMap<(u32, String), usize>,
    layers: HashMap<u32, Vec<(usize, String)>>,
}
struct Chunk<'a> {
    start: u32,
    passes: &'a [Pass],
    upload: Option<u32>,
    restore: bool,
    save: bool,
}

// A prompt has at most five chunks per staged layer. At a cut
// immediately before router projection only X and Y are live. Every
// chunk finishes the same layer before the staging slot is overwritten.
// Preserve causal order within each stage, including ragged final rows.
fn schedule<'a>(
    passes: &'a [Pass],
    rows: u32,
    stream: Option<&Streaming>,
) -> Result<Vec<Chunk<'a>>> {
    let mut cuts = Vec::new();
    if let Some(stream) = stream.filter(|_| rows >= STREAM_ROWS) {
        for (i, pass) in passes.iter().enumerate() {
            if matches!(pass.op, Op::Mat { dst: SCORES, .. })
                && stream.layers.contains_key(&pass.kv)
            {
                // Fill the first slot before submitting the resident prefix.
                cuts.push((if cuts.is_empty() { 0 } else { i }, Some(pass.kv)));
            }
        }
        if cuts.len() != stream.layers.len() || cuts.is_empty() {
            return Err("missing streamed router".into());
        }
    } else {
        cuts.push((0, None));
    }
    let mut chunks = Vec::new();
    for (index, &(lo, layer)) in cuts.iter().enumerate() {
        let hi = cuts.get(index + 1).map_or(passes.len(), |cut| cut.0);
        for start in (0..rows).step_by(BATCH as usize) {
            chunks.push(Chunk {
                start,
                passes: &passes[lo..hi],
                upload: layer.filter(|_| start == 0),
                restore: rows > BATCH && lo != 0,
                save: rows > BATCH && hi != passes.len(),
            });
        }
    }
    Ok(chunks)
}

impl Streaming {
    fn stage(
        &self,
        d: &Device,
        buffers: &[Buffer],
        file: &gguf::Gguf,
        kv: u32,
        count: u32,
    ) -> Result<()> {
        let mut used = [count >= STREAM_ROWS; 160];
        let scratch = &buffers[0];
        if count < STREAM_ROWS {
            // SAFETY: the preceding router submission has completed with a host
            // read barrier. PICKS has 32 floats per row for at most BATCH rows.
            unsafe {
                let ptr =
                    d.map_memory(scratch.mem, 0, scratch.size, vk::MemoryMapFlags::empty())?;
                let picks = std::slice::from_raw_parts(
                    ptr.cast::<f32>().add(PICKS as usize),
                    count as usize * 32,
                );
                for row in picks.as_chunks::<32>().0 {
                    for &id in &row[..16] {
                        if !(0.0..160.0).contains(&id) || id.fract() != 0. {
                            d.unmap_memory(scratch.mem);
                            return Err("invalid expert index".into());
                        }
                        used[id as usize] = true;
                    }
                }
                d.unmap_memory(scratch.mem);
            }
        }
        for (slot, name) in &self.layers[&kv] {
            let t = file.header.tensor(name).ok_or("missing expert")?;
            let data = file.tensor_data(t);
            let b = &buffers[*slot];
            let stride = data.len() / 160;
            // SAFETY: tensor() validates the 160-expert geometry and byte
            // length against the slot. The fence also retires prior readers.
            unsafe {
                let ptr = d.map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?;
                let dst = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), data.len());
                #[cfg(target_os = "linux")]
                if let Some(direct) = self.direct.as_ref().filter(|_| count >= STREAM_ROWS) {
                    use std::os::unix::fs::FileExt;
                    // GGUF validation bounds the entire tensor. Unmap even
                    // on a failed or short read before propagating errors.
                    let read = file
                        .header
                        .data_offset
                        .checked_add(t.offset)
                        .ok_or_else(|| std::io::Error::other("tensor offset overflow"))
                        .and_then(|off| {
                            oxe_core::layer_stream::read_exact_at(dst, off, |first, part, pos| {
                                let src = if first { direct } else { file.file() };
                                src.read_at(part, pos)
                            })
                        });
                    d.unmap_memory(b.mem);
                    read?;
                    continue;
                }
                for ((from, to), selected) in data
                    .chunks_exact(stride)
                    .zip(dst.chunks_exact_mut(stride))
                    .zip(used)
                {
                    if selected {
                        to.copy_from_slice(from);
                    }
                }
                d.unmap_memory(b.mem);
            }
            file.release_range(t, 0, data.len());
        }
        Ok(())
    }
}
struct Builder<'a> {
    g: &'a mut Gpu,
    stream: Option<&'a mut Streaming>,
    triples: bool,
    file: &'a gguf::Gguf,
    compact: bool,
    weights: HashMap<String, (usize, u32)>,
    passes: Vec<Pass>,
    kv: u32,
}
impl Builder<'_> {
    fn tensor(&mut self, name: &str, dims: &[u32]) -> Result<(usize, u32)> {
        let t = self
            .file
            .header
            .tensor(name)
            .ok_or_else(|| format!("missing {name}"))?;
        if !t
            .shape
            .iter()
            .copied()
            .eq(dims.iter().copied().map(u64::from))
        {
            return Err(format!("unexpected shape for {name}").into());
        }
        if let Some(&w) = self.weights.get(name) {
            return Ok(w);
        }
        let format = t.ty.0;
        let (elements, bytes) = match format {
            0 => (1, 4),
            8 => (32, 34),
            12 => (256, 144),
            14 => (256, 210),
            _ => return Err(format!("unsupported format for {name}").into()),
        };
        // All dimensions come from fixed profiles. Bound both element and byte
        // offsets before using the shader's 32-bit address arithmetic.
        let count = dims
            .iter()
            .try_fold(1u32, |a, &b| a.checked_mul(b))
            .ok_or("element overflow")?;
        let length = (count / elements)
            .checked_mul(bytes)
            .ok_or("size overflow")?;
        let data = self.file.tensor_data(t);
        if !dims[0].is_multiple_of(elements) || data.len() != length as usize {
            return Err("invalid packed size".into());
        }
        let w = if let (Some(stream), Some(key)) = (self.stream.as_mut(), streamed_projection(name))
        {
            if dims.last() != Some(&160) || dims.len() != 3 || !matches!(format, 12 | 14) {
                return Err("invalid streamed tensor".into());
            }
            let slot = *stream
                .slots
                .get(&bank_key(name, key)?)
                .ok_or("missing expert slot")?;
            if self.g.buffers[slot].size < u64::from(length) {
                return Err("short expert slot".into());
            }
            stream
                .layers
                .entry(self.kv)
                .or_default()
                .push((slot, name.to_owned()));
            (slot, format)
        } else if self.compact && format == 12 && dims.len() == 3 {
            (self.g.repack(data, 144, 112, compact_block)?, COMPACT)
        } else if format == 8
            && name != "token_embd.weight"
            && dims[0].is_multiple_of(self.g.width * 16)
        {
            (self.g.repack(data, 272, 272, vector_eight)?, EIGHT)
        } else if format == 14
            && self.file.header.architecture() == Some("nanbeige")
            && name != "token_embd.weight"
            && dims[0].is_multiple_of(self.g.width * 16)
        {
            if self.triples {
                (self.g.repack(data, 210, 212, triple_block)?, TRIPLES)
            } else {
                (self.g.repack(data, 210, 256, vector_block)?, VECTOR)
            }
        } else {
            (self.g.alloc(length.into(), Some(data))?, format)
        };
        self.file.release_range(t, 0, data.len());
        self.weights.insert(name.to_owned(), w);
        Ok(w)
    }
    fn pass(&mut self, op: Op, a: usize, b: usize) -> Result<()> {
        let set = self.g.descriptor(a, b)?;
        self.passes.push(Pass {
            op,
            set,
            kv: self.kv,
        });
        Ok(())
    }
    fn mat(&mut self, name: &str, k: u32, n: u32, src: u32, dst: u32) -> Result<()> {
        let mut dims = vec![k, n];
        if matches!(dst, PANEL | MIX) {
            dims.push(160)
        }
        let (a, fmt) = self.tensor(name, &dims)?;
        let pair = matches!(dst, H | PANEL);
        let b = if pair {
            let (up, f) = self.tensor(&name.replace("ffn_gate", "ffn_up"), &dims)?;
            if f != fmt {
                return Err("gate/up mismatch".into());
            }
            up
        } else {
            a
        };
        self.pass(
            Op::Mat {
                fmt,
                k,
                n,
                src,
                dst,
                pair,
                tile: 1,
                cooperative: false,
            },
            a,
            b,
        )
    }
    fn norm(&mut self, name: &str, d: u32, add: bool, dst: u32, moe: bool) -> Result<()> {
        let (a, fmt) = self.tensor(name, &[d])?;
        if fmt != 0 {
            return Err("expected float norm".into());
        }
        self.pass(
            Op::Norm {
                d,
                eps: if d == 3072 { 1e-5f32 } else { 1e-6f32 }.to_bits(),
                add,
                dst,
                moe,
                grouped: false,
                tap: None,
            },
            a,
            a,
        )
    }
    fn build(mut self, mini: bool) -> Result<Vec<Pass>> {
        let (d, heads, kv, layers, vocab) = profile(mini);
        let (emb, fmt) = self.tensor("token_embd.weight", &[d, vocab])?;
        self.pass(Op::Embed(d, fmt), emb, emb)?;
        for l in 0..layers {
            self.kv = l * CTX * kv * 256;
            let block = if mini { l } else { l % 22 };
            let name = |suffix: &str| format!("blk.{block}.{suffix}.weight");
            self.norm(
                &name("attn_norm"),
                d,
                l != 0 && (mini || l != 22),
                Y,
                mini && l >= 2,
            )?;
            self.mat(&name("attn_q"), d, heads * 128, Y, Q)?;
            self.mat(&name("attn_k"), d, kv * 128, Y, K)?;
            self.mat(&name("attn_v"), d, kv * 128, Y, V)?;
            if mini {
                self.mat(&name("attn_gate"), d, heads * 128, Y, G)?;
            }
            self.pass(
                Op::Rope {
                    heads,
                    kv,
                    base: if mini { 5e6f32 } else { 120e6f32 }.to_bits(),
                    neox: mini,
                },
                emb,
                emb,
            )?;
            self.pass(
                Op::Attend {
                    heads,
                    kv,
                    gated: mini,
                },
                emb,
                emb,
            )?;
            self.mat(&name("attn_output"), heads * 128, d, A, R)?;
            self.norm(&name("ffn_norm"), d, true, Y, false)?;
            if mini && l > 0 {
                self.mat(&name("ffn_gate_inp"), d, 160, Y, SCORES)?;
                let (bias, fmt) = self.tensor(&format!("blk.{l}.exp_probs_b.bias"), &[160])?;
                if fmt != 0 {
                    return Err("expected float bias".into());
                }
                if self.g.width == 32 {
                    self.pass(Op::Clear, bias, bias)?;
                }
                self.pass(Op::Route(3.66f32.to_bits(), false), bias, bias)?;
                if self.g.cooperative && !self.compact {
                    self.pass(Op::Bucket(8), bias, bias)?;
                    self.pass(Op::Gather, bias, bias)?;
                }
                self.mat(&name("ffn_gate_exps"), d, 512, Y, PANEL)?;
                self.mat(&name("ffn_down_exps"), 512, d, PANEL, MIX)?;
                self.mat(&name("ffn_gate_shexp"), d, 512, Y, H)?;
                self.mat(&name("ffn_down_shexp"), 512, d, H, R)?;
            } else {
                let ff = if mini { 8192 } else { 10752 };
                self.mat(&name("ffn_gate"), d, ff, Y, H)?;
                self.mat(&name("ffn_down"), ff, d, H, R)?;
            }
            if !mini && l == 21 {
                self.norm("output_norm.weight", d, true, X, false)?;
            }
        }
        self.norm("output_norm.weight", d, true, Y, mini)?;
        self.mat("output.weight", d, vocab, Y, LOGITS)?;
        Ok(self.passes)
    }
}

fn profile(mini: bool) -> (u32, u32, u32, u32, u32) {
    if mini {
        (2048, 32, 2, 28, 130560)
    } else {
        (3072, 48, 8, 44, 166144)
    }
}

/// Isolated approximate context. A failed recording or submission poisons it.
pub struct Resident {
    gpu: Gpu,
    stream_ledger: oxe_core::receipt::CriticalPathLedger,
    stream: Option<(gguf::Gguf, Streaming)>,
    passes: Vec<Pass>,
    vocab: u32,
    len: u32,
    failed: bool,
    submits: usize,
    profile: bool,
    fused: bool,
    tap_stride: usize,
    taps: Vec<f32>,
}
impl Resident {
    /// Opt into driver cache persistence in a private directory under a trusted parent.
    #[cfg(target_os = "linux")]
    pub fn pipeline_cache(&mut self, dir: &std::path::Path) -> Result<()> {
        self.gpu.disk = Some(cache::Store::new(dir, &self.gpu.props)?);
        Ok(())
    }
    /// Pipeline creation wall time, pipeline count and validated cache inputs.
    pub fn pipeline_stats(&self) -> (Duration, usize, usize) {
        #[cfg(target_os = "linux")]
        let hits = self.gpu.disk.as_ref().map_or(0, |s| s.hits);
        #[cfg(not(target_os = "linux"))]
        let hits = 0;
        (self.gpu.compile_time, self.gpu.pipelines.len(), hits)
    }

    /// With compact enabled, routed MiniCPM5 Q4_K codes are rounded to
    /// three-bit midpoints. This changes weights and is only for diagnostics.
    pub fn open(file: &gguf::Gguf, budget: u64, compact: bool) -> Result<Self> {
        Self::build(file, budget, compact, false, None, Default::default())
    }
    /// Lossless, word-aligned 212-byte Q6_K blocks for Nanbeige.
    pub fn packed(file: &gguf::Gguf, budget: u64) -> Result<Self> {
        Self::packed_with(file, budget, Default::default())
    }
    pub fn packed_with(file: &gguf::Gguf, budget: u64, options: PackedOptions) -> Result<Self> {
        if file.header.architecture() != Some("nanbeige") {
            return Err("packed requires Nanbeige".into());
        }
        Self::build(file, budget, false, true, None, options)
    }
    pub fn streamed(file: gguf::Gguf, budget: u64) -> Result<Self> {
        if file.header.architecture() != Some("minicpm5_moe") {
            return Err("streaming requires MiniCPM5".into());
        }
        let mut stream = Streaming::default();
        let mut target = Self::build(
            &file,
            budget,
            false,
            false,
            Some(&mut stream),
            Default::default(),
        )?;
        #[cfg(target_os = "linux")]
        {
            stream.direct = oxe_core::layer_stream::direct_reader(file.file()).ok();
        }
        target.stream = Some((file, stream));
        Ok(target)
    }
    fn build(
        file: &gguf::Gguf,
        budget: u64,
        compact: bool,
        triples: bool,
        mut stream: Option<&mut Streaming>,
        options: PackedOptions,
    ) -> Result<Self> {
        let mini = match file.header.architecture() {
            Some("minicpm5_moe") => true,
            Some("nanbeige") => false,
            _ => return Err("unsupported model".into()),
        };
        let (d, heads, kv, layers, vocab) = profile(mini);
        let arch = file.header.architecture().unwrap();
        let numeric = |key: &str| {
            file.header
                .get(&format!("{arch}.{key}"))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };
        for (key, want) in [
            ("block_count", if mini { 28. } else { 22. }),
            ("embedding_length", d as f32),
            ("attention.head_count", heads as f32),
            ("attention.head_count_kv", kv as f32),
            ("attention.key_length", 128.),
            ("attention.value_length", 128.),
            ("rope.dimension_count", 128.),
            ("rope.freq_base", if mini { 5e6 } else { 120e6 }),
            (
                "attention.layer_norm_rms_epsilon",
                if mini { 1e-6 } else { 1e-5 },
            ),
            ("feed_forward_length", if mini { 8192. } else { 10752. }),
        ] {
            if numeric(key) != Some(want) {
                return Err(format!("unsupported {key}").into());
            }
        }
        if mini {
            for (key, want) in [
                ("expert_count", 160.),
                ("expert_used_count", 16.),
                ("expert_shared_count", 1.),
                ("leading_dense_block_count", 1.),
                ("expert_feed_forward_length", 512.),
                ("expert_weights_scale", 3.66),
                ("expert_gating_func", 2.),
            ] {
                if numeric(key) != Some(want) {
                    return Err(format!("unsupported {key}").into());
                }
            }
            if file
                .header
                .get("minicpm5_moe.expert_weights_norm")
                .and_then(|v| v.as_bool())
                != Some(true)
            {
                return Err("expected normalized router".into());
            }
        } else if compact
            || numeric("num_loops") != Some(2.)
            || file
                .header
                .get("nanbeige.skip_loop_final_norm")
                .and_then(|v| v.as_bool())
                != Some(false)
        {
            return Err("unsupported loop profile".into());
        }

        let mut gpu = Gpu::new(budget)?;
        if options.fp16_prompt && !gpu.supports_half {
            return Err("missing subgroup FP16 x FP16 -> FP32 8x8x8".into());
        }
        gpu.options = options;
        // Preflight before touching gigabytes of mapped pages. Actual Vulkan
        // allocation requirements (including alignment) are charged again
        // against the original budget as each buffer is created.
        let tail = if stream.is_some() {
            (vocab * VERIFY).max(2 * CTX * 2048)
        } else {
            vocab * VERIFY
        };
        let scratch = u64::from(LOGITS + tail) * 4;
        let cache = u64::from(layers * kv * 256 * CTX) * if options.fp16_kv { 2 } else { 4 };
        let mut staged = HashMap::new();
        let needed = file
            .header
            .tensors
            .iter()
            .try_fold(scratch + cache, |sum, t| {
                if let Some(key) = streamed_projection(&t.name).filter(|_| stream.is_some()) {
                    let size = staged.entry(bank_key(&t.name, key).ok()?).or_insert(0u64);
                    let extra = t.bytes().saturating_sub(*size);
                    *size = (*size).max(t.bytes());
                    return sum.checked_add(extra);
                }
                let bytes = match t.ty.0 {
                    12 if compact && t.name.ends_with("_exps.weight") => {
                        (t.bytes() / 144).checked_mul(112)?
                    }
                    14 if !mini && t.name != "token_embd.weight" => {
                        (t.bytes() / 210).checked_mul(if triples { 212 } else { 256 })?
                    }
                    _ => t.bytes(),
                };
                sum.checked_add(bytes)
            })
            .ok_or("budget overflow")?;
        if needed > gpu.budget {
            return Err(format!(
                "need {needed} bytes before alignment, available {}",
                gpu.budget
            )
            .into());
        }
        gpu.alloc(scratch, None)?;
        // Streaming stages map scratch independently between submissions.
        if stream.is_none() {
            let b = &mut gpu.buffers[0];
            // SAFETY: dedicated host-visible allocation, not previously mapped.
            let ptr = unsafe {
                gpu.device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
            };
            b.mapped = Some(ptr.expose_provenance());
        }
        gpu.alloc(cache, None)?;
        if let Some(stream) = stream.as_deref_mut() {
            // Down projections mix Q4_K and Q6_K across layers. Allocate
            // the maximum size charged by the preflight for each projection.
            for (key, size) in staged {
                stream.slots.insert(key, gpu.alloc(size, None)?);
            }
        }
        let passes = Builder {
            g: &mut gpu,
            stream,
            triples,
            file,
            compact,
            weights: HashMap::new(),
            passes: vec![],
            kv: 0,
        }
        .build(mini)?;
        Ok(Self {
            gpu,
            stream: None,
            passes,
            vocab,
            len: 0,
            failed: false,
            submits: 0,
            stream_ledger: Default::default(),
            profile: false,
            fused: false,
            tap_stride: 0,
            taps: vec![],
        })
    }
    /// Subgroup width, successful submissions, pipelines, total emission
    /// time (excludes driver compilation), and logical buffer bytes.
    pub fn stats(&self) -> (u32, usize, usize, Duration, u64) {
        (
            self.gpu.width,
            self.submits,
            self.gpu.pipelines.len(),
            self.gpu.emit_time,
            self.gpu.buffers.iter().map(|b| b.size).sum(),
        )
    }
    /// Staging and overlap for the most recent streamed prefill.
    pub fn stream_ledger(&self) -> oxe_core::receipt::CriticalPathLedger {
        self.stream_ledger
    }
    pub fn submissions_for(&self, rows: usize) -> usize {
        self.stream.as_ref().map_or(1, |(_, stream)| {
            stream.layers.len() + usize::from(rows < STREAM_ROWS as usize)
        })
    }
    pub fn truncate(&mut self, len: u32) {
        self.len = self.len.min(len);
    }
    /// Capture post-FFN residuals in the unused dense-model MoE arena.
    pub fn tap_layers(&mut self, layers: &[usize]) -> Result<()> {
        if self.vocab != 166144
            || self.submits != 0
            || self.profile
            || self.tap_stride != 0
            || layers.is_empty()
            || layers.len() > ((PANEL - MIX) / BATCH / 3072) as usize
            || layers.iter().any(|&l| l >= 44)
        {
            return Err("invalid Nanbeige taps or context".into());
        }
        self.tap_stride = layers.len() * 3072;
        let mut layer = 0;
        for pass in std::mem::take(&mut self.passes) {
            let Pass { op, set, kv } = pass;
            self.passes.push(pass);
            if matches!(op, Op::Mat { src: H, dst: R, .. }) {
                for (slot, &l) in layers.iter().enumerate() {
                    if l == layer {
                        self.passes.push(Pass {
                            op: Op::Tap(slot as u32, self.tap_stride as u32),
                            set,
                            kv,
                        });
                    }
                }
                layer += 1;
            }
        }
        Ok(())
    }
    /// Opt in after tap_layers, before recording. Merge each tap with its
    /// consumer and share packed strips across the entire verification block.
    pub fn fuse_verification(&mut self) -> Result<()> {
        if self.submits != 0 || self.tap_stride == 0 || self.profile || self.fused {
            return Err("expected fresh tapped target".into());
        }
        let mut passes = Vec::with_capacity(self.passes.len());
        let mut pending = None;
        for mut pass in self.passes.iter().copied() {
            if let Some(t) = pending.take() {
                let Op::Norm {
                    d: 3072,
                    add: true,
                    moe: false,
                    ref mut tap,
                    ..
                } = pass.op
                else {
                    return Err("expected one tap before residual norm".into());
                };
                *tap = Some(t);
            }
            if let Op::Tap(slot, stride) = pass.op {
                pending = Some((slot, stride));
            } else {
                passes.push(pass);
            }
        }
        if pending.is_some() {
            return Err("unconsumed tap".into());
        }
        self.passes = passes;
        self.fused = true;
        Ok(())
    }
    /// Token-major features of the last successful batch.
    pub fn taps(&self) -> &[f32] {
        &self.taps
    }
    /// Optional numerical ablation on the empty Nanbeige target. Round
    /// activations and/or attention operands before the FP32 GPU dots.
    pub fn round_inputs(&mut self, activations: bool, attention: bool) -> Result<()> {
        if self.gpu.options.fp16_kv
            || self.vocab != 166144
            || self.gpu.width != 32
            || self.submits != 0
            || self.profile
            || self.passes.iter().any(|p| matches!(p.op, Op::Quant { .. }))
        {
            return Err("requires a fresh 32-lane Nanbeige context".into());
        }
        for pass in std::mem::take(&mut self.passes) {
            let Pass { op, set, kv } = pass;
            let mut insert = |src, d, block| {
                self.passes.push(Pass {
                    op: Op::Quant { src, d, block },
                    set,
                    kv,
                })
            };
            match op {
                Op::Mat {
                    src, k, dst, fmt, ..
                } if activations && matches!(dst, Q | H | R | LOGITS) => {
                    insert(src, k, if fmt == EIGHT { 32 } else { 256 });
                }
                Op::Attend { heads, kv, .. } if attention => {
                    insert(Q, heads * 128, 32);
                    insert(K, kv * 128, 32);
                    insert(V, kv * 128, 32);
                }
                _ => {}
            }
            self.passes.push(pass);
        }
        Ok(())
    }
    /// Instrument only the next batch, outside throughput measurements.
    pub fn profile_next(&mut self) -> Result<()> {
        let g = &mut self.gpu;
        if self.stream.is_some() {
            return Err("profile requires resident weights".into());
        }
        if g.timestamp_bits == 0 {
            return Err("queue does not support timestamps".into());
        }
        if g.queries == vk::QueryPool::null() {
            // SAFETY: query count covers every dispatch for one scratch batch.
            g.queries = unsafe {
                g.device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(self.passes.len() as u32 + 1),
                    None,
                )?
            };
        }
        self.profile = true;
        Ok(())
    }
    /// Append one causal batch. Score every row for verification, only the
    /// final row for prefill. Call truncate to discard a provisional suffix.
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<Vec<f32>> {
        self.run(tokens, all, false, false)
    }
    /// Greedy step and verify use the very same row kernels, including the head.
    /// Weights can be shared across independent folds. Prompt-only tiles can reassociate FP32 sums.
    pub fn greedy(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if self.vocab != 166144 {
            return Err("expected Nanbeige".into());
        }
        self.run(tokens, true, true, false)
    }
    /// Hash initialized FP32 K and V rows across all 44 Nanbeige layers
    /// in plane order. Used only by the width parity diagnostic.
    pub fn kv_digest(&mut self, start: usize, count: usize) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        if self.failed
            || self.vocab != 166144
            || self.gpu.options.fp16_kv
            || count == 0
            || start
                .checked_add(count)
                .is_none_or(|end| end > self.len as usize)
        {
            return Err("invalid FP32 KV range".into());
        }
        let d = &self.gpu.device;
        let b = &self.gpu.buffers[1];
        let stride = 1024 * 4;
        let plane = CTX as usize * stride;
        if b.size != (88 * plane) as u64 {
            return Err("unexpected KV layout".into());
        }
        let mut hash = Sha256::new();
        // SAFETY: run completed the host barrier and fence. Exclusive access
        // and the checks above restrict each slice to initialized rows.
        unsafe {
            let p = d
                .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                .cast::<u8>();
            for i in 0..88 {
                hash.update(std::slice::from_raw_parts(
                    p.add(i * plane + start * stride),
                    count * stride,
                ));
            }
            d.unmap_memory(b.mem);
        }
        Ok(hash.finalize().into())
    }

    /// Greedy-only readback. The last pass reduces each 256 logits to
    /// (score, id, nonzero count) in dead activation space. Sampling and
    /// relaxed acceptance must use full scores.
    pub fn greedy_ids(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        if self.vocab != 166144 || self.gpu.width != 32 || self.profile || tokens.len() > 8 {
            return Err("unsupported winner reduction".into());
        }
        let tiles = self.run(tokens, true, true, true)?;
        let mut ids = Vec::with_capacity(tokens.len());
        for row in tiles.as_chunks::<{ 649 * 3 }>().0 {
            let mut best = (f32::NEG_INFINITY, 0);
            for &[score, id, _] in row.as_chunks::<3>().0 {
                if score.total_cmp(&best.0).is_gt() {
                    best = (score, id as u32);
                }
            }
            if !best.0.is_finite()
                || best.1 >= 166144
                || row.as_chunks::<3>().0.iter().all(|tile| tile[2] == 0.)
            {
                self.failed = true;
                return Err("invalid winner".into());
            }
            ids.push(best.1);
        }
        Ok(ids)
    }
    fn run(&mut self, tokens: &[u32], all: bool, greedy: bool, winners: bool) -> Result<Vec<f32>> {
        if self.failed
            || tokens.is_empty()
            || tokens.len() > (CTX - self.len) as usize
            || all && tokens.len() > VERIFY as usize
            || (self.profile || self.tap_stride != 0) && tokens.len() > BATCH as usize
            || tokens.iter().any(|&t| t >= self.vocab)
        {
            return Err("invalid batch or poisoned GPU context".into());
        }
        self.failed = true;
        let g = &mut self.gpu;
        let rows = tokens.len() as u32;
        let (offset, size) = if winners {
            (X, 649 * 3 * rows)
        } else {
            (LOGITS, self.vocab * if all { rows } else { 1 })
        };

        // SAFETY: sole mutable owner. The previous fence completed before writing
        // IDs, and coherent logits are read only after the host barrier and fence.
        // The validated context and batch bounds cover all dispatch dimensions.
        unsafe {
            let d = g.device.clone();
            let scratch = &g.buffers[0];
            let ptr = match scratch.mapped {
                Some(addr) => std::ptr::with_exposed_provenance_mut(addr),
                None => d.map_memory(scratch.mem, 0, scratch.size, vk::MemoryMapFlags::empty())?,
            };
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                ptr.cast::<u32>().add(self.len as usize),
                tokens.len(),
            );
            // Tap configuration is immutable after the first submission.
            // Streamed, chunked and timestamped graphs always re-record.
            let slot = (g.m2
                && self.vocab == 166144
                && greedy
                && all
                && !self.profile
                && self.stream.is_none()
                && matches!(rows, 1 | 8))
            .then_some(2 * usize::from(rows == 8) + usize::from(winners));
            if slot.is_some() {
                // Dense only. All context positions fit exactly in f32.
                ptr.cast::<f32>()
                    .add(REPLAY_POSITION as usize)
                    .write(self.len as f32);
            }
            if scratch.mapped.is_none() {
                d.unmap_memory(scratch.mem);
            }
            let cached = slot.and_then(|i| g.replay[i]);
            let cmd = match (slot, cached) {
                (_, Some(cmd)) => cmd,
                (Some(i), None) => {
                    let cmd = d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(g.pool)
                            .command_buffer_count(1),
                    )?[0];
                    g.replay[i] = Some(cmd);
                    cmd
                }
                _ => g.cmd,
            };
            let begin = || -> Result<()> {
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(if slot.is_some() {
                        vk::CommandBufferUsageFlags::empty()
                    } else {
                        vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                    }),
                )?;
                Ok(())
            };
            let profiling = self.profile;
            let host_start = profiling.then(Instant::now);
            let (queue, fence) = (g.queue, g.fence);
            let submit = |submits: &mut usize| -> Result<()> {
                if cached.is_none() {
                    d.cmd_pipeline_barrier(
                        cmd,
                        COMPUTE,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::HOST_READ)],
                        &[],
                        &[],
                    );
                    d.end_command_buffer(cmd)?;
                }
                d.reset_fences(&[fence])?;
                let recorded = host_start.map(|t| t.elapsed());
                d.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    fence,
                )?;
                let submitted = host_start.map(|t| t.elapsed());
                *submits += 1;
                if let Err(e) = d.wait_for_fences(&[fence], true, u64::MAX) {
                    // No CPU access to shared KV until submitted work retires.
                    let _ = d.device_wait_idle();
                    return Err(e.into());
                }
                if let (Some(start), Some(record), Some(submit)) = (host_start, recorded, submitted)
                {
                    eprintln!(
                        "host record={record:?} submit={:?} wait={:?}",
                        submit - record,
                        start.elapsed() - submit
                    );
                }
                Ok(())
            };
            if cached.is_some() {
                submit(&mut self.submits)?;
                return self.readback(rows, offset, size);
            }
            begin()?;
            let can_group = g.cooperative
                && self.passes.iter().any(|p| matches!(p.op, Op::Bucket(_)))
                && !self
                    .passes
                    .iter()
                    .any(|p| matches!(p.op, Op::Mat { dst: PANEL | MIX, fmt, .. } if !matches!(fmt, 12 | 14)));
            let mut stages = Vec::new();
            let mut formats = Vec::new();
            if self.profile {
                d.cmd_reset_query_pool(cmd, g.queries, 0, self.passes.len() as u32 + 1);
                d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, g.queries, 0);
            }
            let stream = self.stream.as_ref().map(|(_, stream)| stream);
            let chunks = schedule(&self.passes, rows, stream)?;
            let per_layer = rows.div_ceil(BATCH) as usize;
            let groups = chunks.len() / per_layer;
            // Only copy handles. Pipeline construction may mutate the cache
            // while the uploader maps the other bank's coherent allocations.
            let buffers = if stream.is_some() {
                g.buffers.clone()
            } else {
                Vec::new()
            };
            let mut streamer = oxe_core::layer_stream::LayerStreamer::from_banks([1u32, 0]);
            let mut ledger = Default::default();
            streamer.run(
                groups,
                &Default::default(),
                &mut ledger,
                |i, bank| {
                    if let (Some(kv), Some((file, stream))) =
                        (chunks[i * per_layer].upload, &self.stream)
                    {
                        for (_, name) in &stream.layers[&kv] {
                            if bank_key(name, "")
                                .map_err(|e| std::io::Error::other(e.to_string()))?
                                .0
                                != *bank
                            {
                                return Err(std::io::Error::other("out of order router"));
                            }
                        }
                        stream
                            .stage(&d, &buffers, file, kv, rows)
                            .map_err(|e| std::io::Error::other(e.to_string()))?;
                    }
                    Ok(())
                },
                |i, _| -> Result<()> {
                    if i > 0 {
                        begin()?;
                    }
                    for chunk in &chunks[i * per_layer..][..per_layer] {
                        let start = chunk.start;
                        let checkpoint = |restore| Pass {
                            op: Op::Checkpoint { restore },
                            ..chunk.passes[0]
                        };
                        let restore = chunk.restore.then(|| checkpoint(true));
                        let save = chunk.save.then(|| checkpoint(false));
                        let count = (rows - start).min(BATCH);
                        let grouped = can_group && count >= 16;
                        let height = match count {
                            0..=127 => 8,
                            128..=255 => 16,
                            _ => 32,
                        };
                        let reduction = winners.then(|| Pass {
                            op: Op::Winners,
                            ..chunk.passes[0]
                        });
                        for pass in restore
                            .iter()
                            .chain(chunk.passes)
                            .chain(save.iter())
                            .chain(reduction.iter())
                        {
                            if let Some((file, stream)) =
                                self.stream.as_ref().filter(|(_, stream)| {
                                    rows < STREAM_ROWS
                                        && matches!(pass.op, Op::Mat { dst: PANEL, .. })
                                        && stream.layers.contains_key(&pass.kv)
                                })
                            {
                                submit(&mut self.submits)?;
                                stream.stage(&d, &buffers, file, pass.kv, count)?;
                                begin()?;
                            }
                            let mut op = pass.op;
                            let m2 = g.m2
                                && !g.options.fp16_kv
                                && !g.options.fp16_prompt
                                && matches!(
                                    op,
                                    Op::Mat {
                                        fmt: VECTOR | TRIPLES | EIGHT,
                                        ..
                                    }
                                );
                            let mut narrow = false;
                            let mut skip = 0;
                            let (nx, ny, nz) = match &mut op {
                                Op::Checkpoint { .. } => (2048 / g.width, count, 1),
                                Op::Pack8(_) => (16, count, 1),
                                Op::Pack16(..) => {
                                    skip = count;
                                    (4, count.div_ceil(2), 1)
                                }
                                Op::Capture(d, ..) => (*d / 32, count, 1),
                                Op::Winners => (649, count, 1),
                                Op::Clear if grouped => (5, 1, 1),
                                Op::Bucket(tile) if grouped => {
                                    *tile = height;
                                    (1, 1, 1)
                                }
                                Op::Gather if grouped => (64, count, 16),
                                Op::Clear | Op::Gather | Op::Bucket(_) => continue,
                                Op::Mat {
                                    n,
                                    src,
                                    dst,
                                    tile,
                                    cooperative,
                                    ..
                                } if grouped && matches!(*dst, PANEL | MIX) => {
                                    *cooperative = true;
                                    *tile = height;
                                    if *dst == PANEL {
                                        *src = GATHER;
                                    }
                                    (*n / 16, (count * 16).div_ceil(height) + 160, 1)
                                }
                                Op::Quant { d, block, .. } => (*d / *block, count, 1),
                                Op::Tap(..) => (3072 / g.width, count, 1),
                                Op::Embed(d, _) => (*d / g.width, count, 1),
                                Op::Mat {
                                    n,
                                    dst,
                                    pair,
                                    tile,
                                    fmt,
                                    cooperative,
                                    ..
                                } => {
                                    let routed = matches!(*dst, MIX | PANEL);
                                    let head = *dst == LOGITS;
                                    if head && start + count < rows {
                                        continue;
                                    }
                                    if head && !all {
                                        skip = count - 1;
                                    }
                                    let batch = count - skip;
                                    let packed = matches!(*fmt, VECTOR | TRIPLES | EIGHT);
                                    *cooperative = !greedy
                                        && g.cooperative
                                        && !routed
                                        && batch.is_multiple_of(8)
                                        && (packed || matches!(*fmt, 12 | 14));
                                    // Paired gate/up has twice the live accumulators. A 64-row
                                    // pair spills on G14G and exceeds the shared epilogue.
                                    *tile = if greedy {
                                        1
                                    } else if *cooperative && batch.is_multiple_of(64) && !*pair {
                                        64
                                    } else if *cooperative && batch.is_multiple_of(32) {
                                        32
                                    } else if !routed
                                        && (packed || *cooperative)
                                        && batch.is_multiple_of(16)
                                    {
                                        16
                                    } else if !routed && batch.is_multiple_of(8) {
                                        8
                                    } else {
                                        1
                                    };
                                    let split = if *n > 65535 { 4 } else { 1 };
                                    let columns = if *cooperative {
                                        16
                                    } else if !packed || routed {
                                        1
                                    } else if *tile > 1 {
                                        g.width
                                    } else {
                                        // M=1 needs fewer live weight vectors. The
                                        // multi-row path amortizes four strips.
                                        narrow = m2
                                            && batch == 1
                                            && (*n / split).is_multiple_of(
                                                DECODE_SUBGROUPS * if *pair { 1 } else { 2 },
                                            );
                                        let strips = if narrow { 2 } else { 4 };
                                        strips / if *pair { 2 } else { 1 }
                                    };
                                    (
                                        *n / split
                                            / columns
                                            / if narrow { DECODE_SUBGROUPS } else { 1 },
                                        batch / *tile,
                                        if routed { 16 } else { split },
                                    )
                                }
                                Op::Norm { grouped: g, .. } => {
                                    *g = grouped;
                                    (1, count, 1)
                                }
                                Op::Route(_, bucket) => {
                                    *bucket = grouped;
                                    (1, count, 1)
                                }
                                Op::Rope { heads, .. } => (*heads * 64 / g.width, count, 1),
                                Op::Attend { heads, kv, gated }
                                    if !greedy && g.width == 32 && count.is_multiple_of(4) =>
                                {
                                    let grid = (*heads, count / 4, 1);
                                    op = Op::Flash {
                                        heads: *heads,
                                        kv: *kv,
                                        gated: *gated,
                                    };
                                    grid
                                }
                                Op::Flash { .. } => unreachable!(),
                                Op::Attend { heads, .. } => (*heads, count, 1),
                            };
                            // Only the packed decode shader consumes a row group.
                            // Forward may also use it on untiled dense tails.
                            let group = if (greedy
                                || (m2
                                    && ny <= 8
                                    && matches!(
                                        op,
                                        Op::Mat {
                                            tile: 1,
                                            cooperative: false,
                                            dst: Q | K | V | G | R | H | LOGITS,
                                            ..
                                        }
                                    )))
                                && matches!(
                                    op,
                                    Op::Mat {
                                        fmt: VECTOR | TRIPLES | EIGHT,
                                        ..
                                    }
                                ) {
                                verification_rows(ny, self.fused, m2)
                            } else {
                                1
                            };
                            let ny = ny / group;
                            let pipe = g.pipeline(op, group, narrow, slot.is_some())?;
                            let args = [
                                if slot.is_some() { 0 } else { self.len + start },
                                skip,
                                pass.kv,
                            ];
                            let bytes = std::slice::from_raw_parts(args.as_ptr().cast(), 12);
                            // Q, K, V and the optional attention gate consume the
                            // same norm and write disjoint regions. The barrier at
                            // Q covers their inputs, and RoPE waits for all four.
                            if !matches!(op, Op::Mat { dst: K | V | G, .. }) {
                                d.cmd_pipeline_barrier(
                                    cmd,
                                    COMPUTE,
                                    COMPUTE,
                                    vk::DependencyFlags::empty(),
                                    &[vk::MemoryBarrier::default()
                                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                                        .dst_access_mask(
                                            vk::AccessFlags::SHADER_READ
                                                | vk::AccessFlags::SHADER_WRITE,
                                        )],
                                    &[],
                                    &[],
                                );
                            }
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                            d.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                g.layout,
                                0,
                                &[pass.set],
                                &[],
                            );
                            d.cmd_push_constants(cmd, g.layout, STAGE, 0, bytes);
                            d.cmd_dispatch(cmd, nx, ny, nz);
                            if self.profile {
                                formats.push(match op {
                                    Op::Mat {
                                        fmt: VECTOR | TRIPLES,
                                        ..
                                    } => "q6",
                                    Op::Mat { fmt: EIGHT, .. } => "q8",
                                    _ => "other",
                                });
                                stages.push(match op {
                                    Op::Mat { dst, src, .. } => match dst {
                                        Q | K | V | G => "qkv",
                                        H => "gate_up",
                                        R if src == H => "down",
                                        R => "attention_output",
                                        LOGITS => "head",
                                        _ => "experts",
                                    },
                                    Op::Pack8(_) | Op::Pack16(..) => "kv",
                                    Op::Checkpoint { .. } | Op::Tap(..) | Op::Capture(..) => "tap",
                                    Op::Quant { .. } => "quant",
                                    Op::Norm { .. } => "norm",
                                    Op::Rope { .. } => "rope",
                                    Op::Flash { .. } | Op::Attend { .. } => "attention",
                                    Op::Embed(..) => "embed",
                                    Op::Winners => "winners",
                                    Op::Clear | Op::Gather | Op::Bucket(_) | Op::Route(..) => {
                                        "router"
                                    }
                                });
                                d.cmd_write_timestamp(
                                    cmd,
                                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                    g.queries,
                                    stages.len() as u32,
                                );
                            }
                        }
                    }
                    submit(&mut self.submits)
                },
            )?;
            if stream.is_some() && rows >= STREAM_ROWS {
                self.stream_ledger = ledger;
            }
            if self.profile {
                let mut times = vec![0u64; stages.len() + 1];
                d.get_query_pool_results(
                    g.queries,
                    0,
                    &mut times,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                let mask = u64::MAX >> (64 - g.timestamp_bits);
                let mut totals = std::collections::BTreeMap::new();
                let mut layers = Vec::new();
                let mut layer_us = 0.;
                let mut quant = std::collections::BTreeMap::new();
                for ((stage, fmt), t) in stages.iter().zip(formats).zip(times.windows(2)) {
                    let us = (t[1].wrapping_sub(t[0]) & mask) as f64 * g.period / 1000.;
                    *totals.entry(stage).or_insert(0.) += us;
                    *quant.entry(fmt).or_insert(0.) += us;
                    // Boundaries at down include the preceding residual norm
                    // and any standalone tap from the previous block.
                    if *stage != "embed" {
                        layer_us += us;
                    }
                    if *stage == "down" {
                        layers.push(layer_us);
                        layer_us = 0.;
                    }
                }
                eprintln!(
                    "GPU rows={rows} dispatches={} format_us={quant:?} stage_us={totals:?} layer_us={layers:?}",
                    stages.len()
                );
                self.profile = false;
            }
        }
        self.readback(rows, offset, size)
    }

    // The caller has waited for the submission fence. Only publish the
    // new context length after checking the coherent output.
    fn readback(&mut self, rows: u32, offset: u32, size: u32) -> Result<Vec<f32>> {
        let mut out = vec![0f32; size as usize];
        let d = &self.gpu.device;
        let scratch = &self.gpu.buffers[0];
        // SAFETY: run bounds the rows and selects one of the allocated
        // logit or winner ranges. No submission overlaps these copies.
        unsafe {
            let ptr = match scratch.mapped {
                Some(addr) => std::ptr::with_exposed_provenance_mut(addr),
                None => d.map_memory(scratch.mem, 0, scratch.size, vk::MemoryMapFlags::empty())?,
            };
            std::ptr::copy_nonoverlapping(
                ptr.cast::<f32>().add(offset as usize),
                out.as_mut_ptr(),
                out.len(),
            );
            if self.tap_stride != 0 {
                self.taps.resize(rows as usize * self.tap_stride, 0.);
                // tap_layers and the one-batch limit bound this range to MIX..PANEL.
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<f32>().add(MIX as usize),
                    self.taps.as_mut_ptr(),
                    self.taps.len(),
                );
            }
            if scratch.mapped.is_none() {
                d.unmap_memory(scratch.mem);
            }
        }
        if !out.iter().all(|v| v.is_finite()) || out.iter().all(|v| *v == 0.) {
            return Err("invalid logits".into());
        }
        self.failed = false;
        self.len += rows;
        Ok(out)
    }
}

/// Owns a persistently mapped coherent KV arena. The mapping stays valid
/// until drop. Only synchronous, fresh-context prompt runs may write it.
pub struct Prompt {
    target: Resident,
    arena: usize,
    mapped: bool,
    capture: Option<usize>,
    stride: usize,
    ctx: usize,
}
impl Prompt {
    pub fn new(
        file: gguf::Gguf,
        budget: u64,
        ctx: usize,
        v_stride: usize,
        layers: &[usize],
    ) -> Result<Self> {
        let mini = file.header.architecture() == Some("minicpm5_moe");
        let (d, _, _, depth, _) = profile(mini);
        if !(128..=8192).contains(&ctx)
            || !ctx.is_multiple_of(64)
            || mini && (!(ctx..=16384).contains(&v_stride) || !v_stride.is_multiple_of(2))
            || layers.len() > 5
            || layers.iter().any(|&l| l >= depth as usize)
        {
            return Err("unsupported prompt layout".into());
        }
        let bytes = if mini {
            28 * 256 * (ctx + v_stride) * 2
        } else {
            44 * 8 * 136 * ctx * 2
        };
        let mut target = if mini {
            Resident::streamed(file, budget)?
        } else {
            Resident::open(&file, budget, false)?
        };
        if target.gpu.width != 32 {
            return Err("requires SIMT32".into());
        }
        let g = &mut target.gpu;
        let arena = g.alloc_buffer(bytes as u64, None, mini)?;
        let set = g.descriptor(arena, arena)?;
        let stride = layers.len() * d as usize;
        let capture = if stride != 0 {
            Some(g.alloc(ctx.min(CTX as usize) as u64 * stride as u64 * 4, None)?)
        } else {
            None
        };
        let mut layer = usize::from(mini);
        for pass in std::mem::take(&mut target.passes) {
            let Pass { op, kv, .. } = pass;
            target.passes.push(pass);
            if matches!(op, Op::Rope { .. }) {
                let pack = if mini {
                    Op::Pack16(ctx as u32, v_stride as u32)
                } else {
                    Op::Pack8(ctx as u32)
                };
                target.passes.push(Pass { op: pack, set, kv });
            }
            // Mini folds the weighted expert mix into X at the *next*
            // norm. Nanbeige exposes X + R before the inter-loop norm.
            let capture_point = if mini {
                matches!(
                    op,
                    Op::Norm {
                        add: true,
                        moe: true,
                        ..
                    }
                )
            } else {
                matches!(op, Op::Mat { src: H, dst: R, .. })
            };
            if capture_point {
                for (slot, &l) in layers.iter().enumerate() {
                    if l == layer {
                        let buf = capture.unwrap();
                        target.passes.push(Pass {
                            op: Op::Capture(d, slot as u32, stride as u32),
                            set: g.descriptor(buf, buf)?,
                            kv,
                        });
                    }
                }
                layer += 1;
            }
        }
        if mini && layers.contains(&0) {
            return Err("unsupported first-layer tap".into());
        }
        Ok(Self {
            target,
            arena,
            mapped: false,
            capture,
            stride,
            ctx,
        })
    }
    /// Map once before exposing the arena to CPU decode.
    pub fn map(&mut self) -> Result<(*mut u8, usize)> {
        let g = &self.target.gpu;
        if self.mapped {
            return Err("already mapped".into());
        }
        let b = &g.buffers[self.arena];
        // SAFETY: dedicated, host-visible, coherent allocation, owned by g.
        // The first mapping precedes any submissions or external references.
        unsafe {
            let p = g
                .device
                .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                .cast::<u8>();
            self.mapped = true;
            p.write_bytes(0, b.size as usize);
            Ok((p, b.size as usize))
        }
    }
    /// Transfer a reference to the completed MiniCPM5 arena to the
    /// CPU before retiring the entire Vulkan device and its BO cache.
    #[cfg(target_os = "linux")]
    pub fn export_kv(&mut self) -> Result<Option<(std::fs::File, std::path::PathBuf)>> {
        let Some((file, _)) = &self.target.stream else {
            return Ok(None);
        };
        if self.target.failed || self.target.len == 0 {
            return Err("no completed prompt".into());
        }
        let g = &self.target.gpu;
        let fd = g.export_buffer(self.arena)?;
        self.target.failed = true;
        Ok(Some((fd, file.path.clone())))
    }
    pub fn forward(&mut self, tokens: &[u32], taps: &mut [f32]) -> Result<Vec<f32>> {
        if !self.mapped
            || tokens.len() > self.ctx.min(CTX as usize)
            || taps.len() != tokens.len() * self.stride
        {
            return Err("unsupported prompt size".into());
        }
        self.target.truncate(0);
        let logits = self.target.forward(tokens, false)?;
        if let Some(slot) = self.capture {
            let g = &self.target.gpu;
            let b = &g.buffers[slot];
            // SAFETY: forward waited for the host barrier and fence. The
            // checked row count fits the dedicated min(ctx, CTX) * stride allocation.
            unsafe {
                let ptr = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?;
                std::ptr::copy_nonoverlapping(ptr.cast::<f32>(), taps.as_mut_ptr(), taps.len());
                g.device.unmap_memory(b.mem);
            }
            if !taps.iter().all(|x| x.is_finite()) {
                return Err("invalid hidden taps".into());
            }
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BATCH: u32 = VERIFY;

    #[test]
    fn packed_row_groups_cover_every_verification_width() {
        for rows in 1..=VERIFY {
            let base = 1 << rows.trailing_zeros().min(2);
            assert_eq!(verification_rows(rows, false, false), base);
            for (fused, m2) in [(true, false), (false, true), (true, true)] {
                let group = verification_rows(rows, fused, m2);
                assert_eq!(group, if rows <= 8 { rows } else { base });
                assert_eq!(rows % group, 0);
            }
        }
    }

    #[test]
    #[ignore = "requires SIMT32 Vulkan"]
    fn half_cooperative() -> Result<()> {
        check_one_hot(true)
    }
    #[test]
    #[ignore = "requires SIMT32 Vulkan"]
    fn half_kv_rewind_and_last_pair() -> Result<()> {
        // One layer plus guard words. Adjacent channels have opposite signs
        // so swapped halves and a missing upper half both fail.
        const D: usize = 8 * 128;
        let mut gpu = Gpu::new(256 << 20)?;
        gpu.options.fp16_kv = true;
        gpu.alloc(u64::from(LOGITS + 1) * 4, None)?;
        let plane = CTX as usize * D;
        let mut cache = vec![0u8; 4 * plane + 8];
        cache[4 * plane..].fill(0xa5);
        gpu.alloc(cache.len() as u64, Some(&cache))?;
        let dummy = gpu.alloc(4, None)?;
        let mut model = projection(gpu, dummy, dummy, 0, 32, 1)?;
        let set = model.gpu.descriptor(dummy, dummy)?;
        model.passes = vec![
            Pass {
                op: Op::Rope {
                    heads: 8,
                    kv: 8,
                    base: 120e6f32.to_bits(),
                    neox: false,
                },
                set,
                kv: 0,
            },
            Pass {
                op: Op::Attend {
                    heads: 8,
                    kv: 8,
                    gated: false,
                },
                set,
                kv: 0,
            },
        ];
        // Four prompt rows use Flash. Overwrite the last two via Attend,
        // then exercise the end of the physical cache with a zero prefix.
        for (start, count, greedy) in [(0, 4, false), (2, 2, true), (CTX - 4, 4, false)] {
            model.len = start;
            // SAFETY: the dedicated coherent scratch is idle. Q/K/V each
            // hold at least four rows of D floats. LOGITS has one sentinel.
            unsafe {
                let g = &model.gpu;
                let b = &g.buffers[0];
                let p = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                    .cast::<f32>();
                p.add(Q as usize).write_bytes(0, 4 * D);
                p.add(K as usize).write_bytes(0, 4 * D);
                p.add(K as usize).write(1.);
                for i in 0..4 * D {
                    let v = (1 + i / D) as f32;
                    p.add(V as usize + i).write(if i % 2 == 0 { v } else { -v });
                }
                p.add(LOGITS as usize).write(1.);
                g.device.unmap_memory(b.mem);
            }
            model.run(&[0; 4][..count], false, greedy, false)?;
            // SAFETY: the host barrier and fence completed. Read only the
            // active A rows and the exact allocated KV arena including guards.
            unsafe {
                let g = &model.gpu;
                let b = &g.buffers[0];
                let p = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                    .cast::<f32>();
                let last = p.add(A as usize + count * D - 1).read();
                g.device.unmap_memory(b.mem);
                // Zero queries yield the uniform causal mean. Rewind replaces
                // 3,4 by 1,2. The final four rows add 10 to that retained 6.
                let expected = match start {
                    0 => -2.5,
                    2 => -1.5,
                    _ => -16. / CTX as f32,
                };
                assert!((last - expected).abs() < 1e-6);
                let b = &g.buffers[1];
                let p = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                    .cast::<u8>();
                std::ptr::copy_nonoverlapping(p, cache.as_mut_ptr(), cache.len());
                g.device.unmap_memory(b.mem);
            }
            assert_eq!(&cache[..4], &[0, 0x3c, 0, 0]);
            assert_eq!(&cache[4 * plane..], &[0xa5; 8]);
        }
        assert_eq!(&cache[4 * plane - 4..4 * plane], &[0, 0x44, 0, 0xc4]);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan"]
    fn packed_kv_and_causal_tiles() -> Result<()> {
        // Two heads with opposite signs catch head/plane swaps. Zero
        // queries give a uniform causal distribution over the V ramp.
        for mini in [false, true] {
            let mut g = Gpu::new(512 << 20)?;
            assert_eq!(g.width, 32);
            let kv = if mini { 2 } else { 8 };
            let ctx = 128;
            let stride = 160;
            g.alloc(u64::from(LOGITS + 1) * 4, None)?;
            let mut data = vec![0f32; (2 * CTX * kv * 128) as usize];
            for t in 0..4 {
                for h in 0..kv {
                    let i = ((t * kv + h) * 128) as usize;
                    let sign = if h % 2 == 0 { 1. } else { -1. };
                    data[i..i + 128].fill(sign * 127.);
                    let v = i + (CTX * kv * 128) as usize;
                    data[v..v + 128].fill(sign * (t + 1) as f32);
                }
            }
            let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
            g.alloc(bytes.len() as u64, Some(&bytes))?;
            let packed = g.alloc(16 << 20, None)?;
            let mut model = projection(g, packed, packed, 0, 32, 1)?;
            let set = model.gpu.descriptor(packed, packed)?;
            model.passes = vec![
                Pass {
                    op: if mini {
                        Op::Pack16(ctx, stride)
                    } else {
                        Op::Pack8(ctx)
                    },
                    set,
                    kv: 0,
                },
                Pass {
                    op: Op::Attend {
                        heads: kv,
                        kv,
                        gated: false,
                    },
                    set,
                    kv: 0,
                },
            ];
            // SAFETY: these dedicated coherent mappings live only between
            // submissions. Q, A and the sentinel fit the scratch allocation.
            unsafe {
                let g = &model.gpu;
                let b = &g.buffers[0];
                let p = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                    .cast::<f32>();
                p.add(Q as usize).write_bytes(0, (4 * kv * 128) as usize);
                p.add(LOGITS as usize).write(1.);
                g.device.unmap_memory(b.mem);
            }
            model.forward(&[0; 4], false)?;
            // SAFETY: forward completed its host fence. All tested indices
            // fit the 16 MiB output and scratch sizes allocated above.
            unsafe {
                let g = &model.gpu;
                let b = &g.buffers[0];
                let p = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                    .cast::<f32>();
                for t in 0..4 {
                    for h in 0..kv {
                        let sign = if h % 2 == 0 { 1. } else { -1. };
                        let v = *p.add((A + (t * kv + h) * 128 + 127) as usize);
                        assert!((v - sign * (t + 2) as f32 * 0.5).abs() < 1e-5);
                    }
                }
                g.device.unmap_memory(b.mem);
                let b = &g.buffers[packed];
                let p = g
                    .device
                    .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                    .cast::<u8>();
                if mini {
                    let v = p.cast::<u16>().add((28 * 256 * ctx) as usize);
                    assert_eq!(*p.cast::<u16>(), 0x57f0);
                    assert_eq!(*v.add((255 * stride + 3) as usize), 0xc400);
                } else {
                    for h in 0..kv {
                        for j in 0..4 {
                            let k = p.add(((h * ctx + 3) * 136 + j * 34) as usize);
                            assert_eq!(*k.cast::<u16>(), 0x3c00);
                            let v = k.add((44 * 8 * ctx * 136) as usize);
                            for c in 2..34 {
                                let expected = if h % 2 == 0 { 127 } else { 129 };
                                assert_eq!(*k.add(c), expected);
                                assert_eq!(*v.add(c), expected);
                            }
                        }
                    }
                }
                g.device.unmap_memory(b.mem);
            }
            if mini {
                model.truncate(0);
                model.forward(&[0; 3], false)?;
                let g = &model.gpu;
                let b = &g.buffers[packed];
                // SAFETY: same fenced output as above. Reusing an odd
                // prefix must clear the old fourth V in its final word.
                unsafe {
                    let p = g
                        .device
                        .map_memory(b.mem, 0, b.size, vk::MemoryMapFlags::empty())?
                        .cast::<u16>();
                    let v = p.add((28 * 256 * ctx + 255 * stride) as usize);
                    assert_eq!(*v.add(2), 0xc200);
                    assert_eq!(*v.add(3), 0);
                    g.device.unmap_memory(b.mem);
                }
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "hyperdrive", target_arch = "aarch64", target_os = "linux"))]
    #[test]
    #[ignore = "live Vulkan and ARM64 SDOT projection comparison, run in release"]
    fn fitq_projection_abba() -> Result<()> {
        fitq_check(2048, 16384, true)
    }

    #[cfg(all(feature = "hyperdrive", target_arch = "aarch64", target_os = "linux"))]
    #[test]
    #[ignore = "live Fq3p5 Vulkan vs ARM64 SDOT, including multi-panel heads"]
    fn fitq_model_shapes() -> Result<()> {
        // Deduplicated K,N pairs. Small scalar gates are not FITQ tiles.
        for (k, n) in [
            (2048, 160),
            (2048, 256),
            (2048, 4096),
            (4096, 2048),
            (8192, 2048),
            (2048, 8192),
            (2048, 512),
            (512, 2048),
            (2048, 130560),
            (8192, 256),
            (256, 8192),
            (2048, 32),
            (2048, 2048),
            (2048, 248320),
            (3072, 1024),
            (6144, 3072),
            (3072, 6144),
            (10752, 3072),
            (3072, 10752),
            (3072, 166144),
        ] {
            fitq_check(k, n, false)?;
        }
        Ok(())
    }

    #[cfg(all(feature = "hyperdrive", target_arch = "aarch64", target_os = "linux"))]
    fn fitq_check(k: usize, n: usize, timed: bool) -> Result<()> {
        use crate::fitq2::{CodeId, Mode, Output, OwnedResidentPlan, Plan, Shape};
        use fitq::{
            activation::Activation128,
            code::CodeId as CpuCode,
            cpu::{Backend, Projection},
            descriptor::{MatrixPlan, TileOrder},
        };

        let code = CpuCode::Fq3p5;
        let plan = MatrixPlan {
            code,
            k,
            n,
            unit: code.spec().unit,
            order: TileOrder::InputMajor,
        };
        let words: Vec<_> = (0..plan.bytes().unwrap() / 4)
            .map(|i| {
                (i as u32)
                    .wrapping_mul(0x9e3779b9)
                    .rotate_left((i % 31) as u32)
            })
            .collect();
        let weights: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let scales: Vec<_> = (0..n).map(|i| (1 + i % 13) as f32 / 1024.).collect();
        let cpu = Projection {
            plan,
            weights: &weights,
            scales: &scales,
            out_signs: None,
        };
        let widths: &[usize] = if timed {
            &[1, 4, 8, 16]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        };
        let shape = Shape {
            code: CodeId::Fq3p5,
            m: 16,
            k,
            n,
        };
        let mut fq = OwnedResidentPlan::new(
            Plan::upload(shape, Mode::Scaled, &words)?.for_qualification(),
            &scales,
        )?;
        for &m in widths {
            let input: Vec<_> = (0..m * k)
                .map(|i| ((i * 71 + i / 97) as i8) as f32 / 128.)
                .collect();
            let signs: Vec<_> = (0..k / 8).map(|i| (i * 17) as u8).collect();
            let mut act = vec![Activation128::prepare(&[0.; 128], None).unwrap(); m * k / 128];
            Activation128::prepare_rows(&input, k, Some(&signs), &mut act).unwrap();
            assert!(fq.submit_activations(m, plan.unit, &act[1..]).is_err());
            act[0].sum += 1;
            assert!(fq.submit_activations(m, plan.unit, &act).is_err());
            act[0].sum -= 1;
            let mut gold = vec![0.; m * n];
            cpu.project(&act, &mut gold, Backend::Sdot).unwrap();
            let mut out = vec![0.; m * n];
            let mut run = |out: &mut [f32]| {
                fq.submit_activations(m, plan.unit, &act)
                    .unwrap()
                    .finish(Output::Scaled(out))
                    .unwrap();
            };
            run(&mut out);
            let err = gold
                .iter()
                .zip(&out)
                .map(|(a, b)| {
                    assert!(b.is_finite() && a.is_finite());
                    (a - b).abs()
                })
                .fold(0f32, f32::max);
            eprintln!(
                "K={k} N={n} M={m} max_abs={err} exact={}/{}",
                gold.iter()
                    .zip(&out)
                    .filter(|(a, b)| a.to_bits() == b.to_bits())
                    .count(),
                out.len()
            );
            assert!(gold
                .iter()
                .zip(&out)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            if !timed {
                continue;
            }
            for (fmt, bytes) in [(TRIPLES, 210), (14, 210)] {
                let mut gpu = Gpu::new(512 << 20)?;
                gpu.alloc(4 * (u64::from(LOGITS) + n as u64 * u64::from(BATCH)), None)?;
                gpu.alloc(4, None)?;
                let x: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
                let emb = gpu.alloc(x.len() as u64, Some(&x))?;
                let mut data = vec![0u8; k * n / 256 * bytes];
                for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
                    for (j, v) in b.iter_mut().enumerate() {
                        *v = (i * 31 + j * 73) as u8;
                    }
                    let off = if fmt == 12 { 0 } else { 208 };
                    b[off..off + 2].copy_from_slice(&[0, 24]);
                    if fmt == 12 {
                        b[2..4].copy_from_slice(&[0, 24]);
                    }
                }
                let w = if fmt == TRIPLES {
                    gpu.repack(&data, 210, 212, triple_block)?
                } else {
                    gpu.alloc(data.len() as u64, Some(&data))?
                };
                let mut model = projection(gpu, emb, w, fmt, k as u32, n as u32)?;
                let ids: Vec<_> = (0..m as u32).collect();
                for fit in [false, true, true, false] {
                    let mut call = || -> Result<()> {
                        if fit {
                            run(&mut out)
                        } else {
                            model.truncate(0);
                            std::hint::black_box(model.forward(&ids, true)?);
                        }
                        Ok(())
                    };
                    call()?;
                    let start = Instant::now();
                    for _ in 0..32 {
                        call()?;
                    }
                    eprintln!(
                        "M={m} fmt={fmt} fit={fit} us={:.2}",
                        start.elapsed().as_secs_f64() * 1e6 / 32.
                    );
                }
            }
        }
        Ok(())
    }
    #[cfg(all(feature = "hyperdrive", target_arch = "aarch64", target_os = "linux"))]
    mod fitq_stack {
        use super::*;
        use crate::fitq2::{CodeId, Output, OwnedResidentPlan, Shape};
        use fitq::activation::Activation128;

        // Q6_K superblocks in row-major order. Normalize one row at a time
        // before encoding the input-major FITQ tile. Identity input rotation.
        fn encode(k: usize, n: usize, data: &[u8]) -> (Vec<u32>, Vec<f32>) {
            let mut words = vec![0; k * n / 256 * 28];
            let mut scales = Vec::with_capacity(n);
            let mut tmp = vec![0.; 16 * k];
            for (panel, src) in data.chunks_exact(16 * k / 256 * 210).enumerate() {
                for (row, blocks) in tmp.chunks_exact_mut(k).zip(src.chunks_exact(k / 256 * 210)) {
                    for (dst, b) in row
                        .as_chunks_mut::<256>()
                        .0
                        .iter_mut()
                        .zip(blocks.as_chunks::<210>().0)
                    {
                        let d = half::f16::from_le_bytes([b[208], b[209]]).to_f32();
                        for (i, x) in dst.iter_mut().enumerate() {
                            let h = i / 128;
                            let j = i / 32 % 4;
                            let lo = b[h * 64 + i % 64] >> (4 * (j / 2)) & 15;
                            let hi = b[128 + h * 32 + i % 32] >> (2 * j) & 3;
                            *x = d * (b[192 + i / 16] as i8 as f32) * ((lo | hi << 4) as f32 - 32.);
                        }
                    }
                    let scale = (row.iter().map(|x| x * x).sum::<f32>() / k as f32)
                        .sqrt()
                        .max(1e-12)
                        / 5.;
                    assert!(scale.is_finite());
                    scales.push(scale);
                    for x in row {
                        *x /= scale;
                    }
                }
                for j in 0..k / 16 {
                    let tile =
                        std::array::from_fn(|i| tmp[i * k + j * 16..][..16].try_into().unwrap());
                    let offset = (j * (n / 16) + panel) * 28;
                    words[offset..offset + 28]
                        .copy_from_slice(&fitq::reference::fq3p5_fixture_tile(&tile));
                }
            }
            (words, scales)
        }

        #[test]
        #[ignore = "live Vulkan, requires the fixed MiniCPM5 Q6_K projection bundle"]
        fn mini_projection_stack() -> Result<()> {
            use std::io::Read;
            let mut file = std::fs::File::open("../../target/mini-down.q6")?;
            let mut gpu = Gpu::new(3 << 30)?;
            gpu.alloc(4 * (u64::from(LOGITS) + 34816 * 8), None)?;
            gpu.alloc(4, None)?;
            let input: Vec<_> = (0..8192 * 8)
                .map(|i| ((i * 71 + i / 97) as i8) as f32 / 128.)
                .collect();
            let bytes: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
            let emb = gpu.alloc(bytes.len() as u64, Some(&bytes))?;
            let mut stack: Vec<(_, _, _, OwnedResidentPlan)> = Vec::with_capacity(112);
            let mut totals = [0usize; 2];
            for layer in 0..28 {
                // Q,K,V,gate; attention output; FFN gate+up; down.
                // Expert rows 0..15 followed by the shared expert.
                let ff = if layer == 0 { 8192 } else { 17 * 512 };
                let down = if layer == 0 {
                    (8192, 2048)
                } else {
                    (512, 17 * 2048)
                };
                for (k, n) in [(2048, 8704), (4096, 2048), (2048, 2 * ff), down] {
                    let mut data = vec![0; k * n / 256 * 210];
                    file.read_exact(&mut data)?;
                    let w = gpu.repack(&data, 210, 212, triple_block)?;
                    let set = gpu.descriptor(w, w)?;
                    let (words, scales) = encode(k, n, &data);
                    let shape = Shape {
                        m: 8,
                        k,
                        n,
                        code: CodeId::Fq3p5,
                    };
                    let plan = OwnedResidentPlan::stack_projection(
                        stack.first().map(|entry| &entry.3),
                        shape,
                        &words,
                        &scales,
                    )?;
                    totals[0] += k * n / 256 * 212;
                    totals[1] += words.len() * 4 + 4 * n;
                    stack.push((k, n, set, plan));
                }
                eprintln!("uploaded layer {}", layer + 1);
            }
            assert_eq!(file.read(&mut [0])?, 0);
            let mut q6 = projection(gpu, emb, emb, TRIPLES, 2048, 8704)?;
            let mut act = vec![Activation128::prepare(&[0.; 128], None)?; 8192 * 8 / 128];
            let mut out = vec![0.; 34816 * 8];
            for m in [1, 8] {
                let ids: Vec<_> = (0..m as u32).collect();
                for fit in [false, true, true, false] {
                    let mut run = || -> Result<()> {
                        for (k, n, set, fq) in &mut stack {
                            let (k, n) = (*k, *n);
                            if fit {
                                let a = &mut act[..m * k / 128];
                                Activation128::prepare_rows(&input[..m * k], k, None, a)?;
                                fq.submit_activations(m, 1., a)?
                                    .finish(Output::Scaled(&mut out[..m * n]))?;
                                assert!(out[..m * n].iter().all(|v| v.is_finite()));
                            } else {
                                q6.truncate(0);
                                q6.vocab = n as u32;
                                q6.passes[0].op = Op::Embed(k as u32, 0);
                                q6.passes[1].set = *set;
                                q6.passes[1].op = Op::Mat {
                                    fmt: TRIPLES,
                                    k: k as u32,
                                    n: n as u32,
                                    src: X,
                                    dst: LOGITS,
                                    pair: false,
                                    tile: 1,
                                    cooperative: false,
                                };
                                assert!(q6.forward(&ids, true)?.iter().all(|v| v.is_finite()));
                            }
                        }
                        Ok(())
                    };
                    run()?;
                    let start = Instant::now();
                    for _ in 0..4 {
                        run()?;
                    }
                    let seconds = start.elapsed().as_secs_f64() / 4.;
                    let payload = totals[usize::from(fit)];
                    eprintln!(
                        "stack M={m} fit={fit} bytes={payload} ms={:.3} GB/s={:.3} rows/s={:.3}",
                        seconds * 1e3,
                        payload as f64 / seconds / 1e9,
                        m as f64 / seconds
                    );
                }
            }
            Ok(())
        }
    }

    fn projection(
        mut gpu: Gpu,
        emb: usize,
        w: usize,
        fmt: u32,
        k: u32,
        n: u32,
    ) -> Result<Resident> {
        // These fixtures use only the embedding and logits regions. For
        // Klein W2, X extends through unused intermediate scratch.
        assert!(X + k * BATCH <= LOGITS);
        let passes = vec![
            Pass {
                op: Op::Embed(k, 0),
                set: gpu.descriptor(emb, emb)?,
                kv: 0,
            },
            Pass {
                op: Op::Mat {
                    fmt,
                    k,
                    n,
                    src: X,
                    dst: LOGITS,
                    pair: false,
                    tile: 1,
                    cooperative: false,
                },
                set: gpu.descriptor(w, w)?,
                kv: 0,
            },
        ];
        Ok(Resident {
            gpu,
            stream: None,
            passes,
            vocab: n,
            len: 0,
            failed: false,
            submits: 0,
            stream_ledger: Default::default(),
            profile: false,
            fused: false,
            tap_stride: 0,
            taps: vec![],
        })
    }

    #[test]
    #[ignore = "requires a Vulkan device with 32-lane subgroups"]
    fn winner_ties_and_invalid_rows() -> Result<()> {
        let mut gpu = Gpu::new(512 << 20)?;
        let mut data = vec![0; LOGITS as usize * 4];
        // Equal winners in different tiles, a lower ID in a higher lane
        // of the same tile, signed zeros, then an invalid losing tile.
        for row in 0..4 {
            for id in 0..166144 {
                let value = match (row, id) {
                    (0, 255 | 256) | (1, 31 | 32) => 2.0f32,
                    (2, 0) => -0.0,
                    (2, 166143) => 0.0,
                    (3, 166143) => f32::NAN,
                    _ => -1.0,
                };
                data.extend(value.to_le_bytes());
            }
        }
        gpu.alloc(data.len() as u64, Some(&data))?;
        drop(data);
        gpu.alloc(4, None)?;
        let emb = gpu.alloc(128, Some(&[0; 128]))?;
        let mut model = projection(gpu, emb, emb, EIGHT, 32, 166144)?;
        // Retain the embedding dispatch and leave the preset logits intact.
        model.passes.truncate(1);
        assert_eq!(model.greedy_ids(&[0; 3])?, [255, 31, 166143]);
        model.truncate(0);
        assert!(model.greedy_ids(&[0; 4]).is_err());
        assert!(model.greedy_ids(&[0]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan subgroup FP32 8x8x8 cooperative matrices"]
    fn klein_q8_projections() -> Result<()> {
        // FLUX.2 Klein 4B single-stream W1 and W2. Exercise real strides
        // and output sizes with exactly representable synthetic products.
        for (k, n) in [(3072, 27648), (12288, 3072)] {
            let mut gpu = Gpu::new(512 << 20)?;
            assert!(gpu.cooperative);
            gpu.alloc(u64::from(LOGITS + n * BATCH) * 4, None)?;
            gpu.alloc(4, None)?;
            let input: Vec<_> = (0..k * BATCH)
                .flat_map(|i| ((i / k + 1) as f32).to_le_bytes())
                .collect();
            let emb = gpu.alloc(input.len() as u64, Some(&input))?;
            let mut data = Vec::with_capacity((k * n / 32 * 34) as usize);
            for col in 0..n {
                for _ in 0..k / 32 {
                    data.extend([0, 56]);
                    data.extend([if col % 2 == 0 { 1 } else { 255 }; 32]);
                }
            }
            let w = gpu.repack(&data, 272, 272, vector_eight)?;
            let mut model = projection(gpu, emb, w, EIGHT, k, n)?;
            let ids: Vec<_> = (0..BATCH).collect();
            model.forward(&ids, true)?;
            let start = Instant::now();
            for _ in 0..1536 / BATCH {
                model.truncate(0);
                let output = model.forward(&ids, true)?;
                for (row, values) in output.chunks_exact(n as usize).enumerate() {
                    let v = (row + 1) as f32 * k as f32 * 0.5;
                    assert!(values
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|&pair| pair == [v, -v]));
                }
            }
            eprintln!(
                "Klein K={k} N={n} 24 batches including readback and validation {:?}",
                start.elapsed()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan subgroup FP32 8x8x8 cooperative matrices"]
    fn native_strips_match_one_hot_products() -> Result<()> {
        check_one_hot(false)
    }
    fn check_one_hot(half: bool) -> Result<()> {
        // Two consecutive blocks exercise both alignments of 210-byte Q6_K.
        // Every output column carries a different code pattern.
        const D: usize = 512;
        for fmt in [12, 14] {
            let mut gpu = Gpu::new(512 << 20)?;
            assert!(gpu.cooperative);
            if half {
                assert!(gpu.supports_half);
                gpu.options.fp16_prompt = true;
            }
            gpu.alloc(4 * (LOGITS as u64 + D as u64 * BATCH as u64), None)?;
            gpu.alloc(4, None)?;
            let identity: Vec<_> = (0..D * D)
                .flat_map(|i| (if i / D == i % D { 1f32 } else { 0. }).to_le_bytes())
                .collect();
            let emb = gpu.alloc(identity.len() as u64, Some(&identity))?;
            let mut data = vec![];
            let mut expected = vec![0.; D * D];
            for col in 0..D {
                for block in 0..2 {
                    let byte = |i: usize| (i * 73 + col * 7 + block * 17) as u8;
                    if fmt == 12 {
                        data.extend([
                            0, 60, 0, 56, 65, 130, 195, 4, 69, 134, 199, 8, 0x95, 0xa6, 0xb7, 0xc8,
                        ]);
                        data.extend((0..128).map(byte));
                    } else {
                        data.extend((0..208).map(byte));
                        data.extend([0, 60]);
                    }
                    for i in 0..256 {
                        let g = i / 32;
                        expected[(block * 256 + i) * D + col] = if fmt == 12 {
                            let q = (byte(g / 2 * 32 + i % 32) >> (4 * (g % 2))) & 15;
                            f32::from(q) * [1., 2., 3., 4., 21., 38., 55., 8.][g]
                                - 0.5 * [5., 6., 7., 8., 25., 42., 59., 12.][g]
                        } else {
                            let lo = byte(i / 128 * 64 + i % 64) >> (4 * (g / 2 % 2));
                            let hi = byte(128 + i / 128 * 32 + i % 32) >> (2 * (g % 4));
                            (f32::from((lo & 15) | ((hi & 3) << 4)) - 32.)
                                * f32::from(byte(192 + i / 16) as i8)
                        };
                    }
                }
            }
            let w = gpu.alloc(data.len() as u64, Some(&data))?;
            let mut model = projection(gpu, emb, w, fmt, D as u32, D as u32)?;
            let ids: Vec<_> = (0..D as u32).collect();
            for rows in [1, 8, 32, 64] {
                model.truncate(0);
                for (tokens, want) in ids.chunks(rows).zip(expected.chunks(rows * D)) {
                    let got = model.forward(tokens, true)?;
                    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
                        // Half operands round larger Q6_K integers at the fragment boundary.
                        let expected = if half && rows > 1 && b.abs() > 2048. {
                            (b / 2.).round_ties_even() * 2.
                        } else {
                            b
                        };
                        assert_eq!(
                            a, expected,
                            "fmt={fmt} rows={rows} start={} index={i}",
                            tokens[0]
                        );
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn streamed_schedule_keeps_causal_order() {
        let mut stream = Streaming::default();
        let prefix = Pass {
            op: Op::Embed(2048, 12),
            set: vk::DescriptorSet::null(),
            kv: 0,
        };
        let mut passes = vec![prefix];
        for kv in 1..28 {
            stream.layers.insert(kv, vec![]);
            passes.push(Pass {
                op: Op::Mat {
                    fmt: 0,
                    k: 2048,
                    n: 160,
                    src: Y,
                    dst: SCORES,
                    pair: false,
                    tile: 1,
                    cooperative: false,
                },
                kv,
                ..prefix
            });
        }
        for rows in [1, 63, 64, 512, 513, 2048, CTX - 1, CTX] {
            let chunks = schedule(&passes, rows, Some(&stream)).unwrap();
            let uploads: Vec<_> = chunks.iter().filter_map(|c| c.upload).collect();
            if rows < STREAM_ROWS {
                assert!(uploads.is_empty());
            } else {
                assert_eq!(uploads, (1..28).collect::<Vec<_>>());
            }
            for start in (0..rows).step_by(super::BATCH as usize) {
                let mut cursor = 0;
                for chunk in chunks.iter().filter(|c| c.start == start) {
                    assert_eq!(chunk.restore, rows > super::BATCH && cursor != 0);
                    assert!(std::ptr::eq(&chunk.passes[0], &passes[cursor]));
                    cursor += chunk.passes.len();
                    assert_eq!(chunk.save, rows > super::BATCH && cursor != passes.len());
                }
                assert_eq!(cursor, passes.len());
            }
        }
        assert_eq!(
            schedule(&passes, CTX, None).unwrap().len(),
            CTX.div_ceil(super::BATCH) as usize
        );
    }
    #[test]
    fn all_experts_reuse_alternating_banks() {
        for layer in 1..28 {
            for key in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                assert_eq!(
                    streamed_projection(&format!("blk.{layer}.{key}")),
                    Some(key)
                );
            }
            assert_eq!(
                streamed_projection(&format!("blk.{layer}.ffn_down_shexp.weight")),
                None
            );
        }
    }
    #[test]
    fn q6_repack_preserves_codes_and_scales() {
        let src: [u8; 210] = std::array::from_fn(|j| (j as u8).wrapping_mul(73).wrapping_add(17));
        let mut dst = [0; 256];
        vector_block(&src, &mut dst);
        let mut packed = [0u8; 212];
        triple_block(&src, &mut packed);
        assert_eq!(&packed[192..210], &src[192..]);
        for i in 0..256 {
            let base = i / 16 * 16;
            let j = i % 16;
            let low = src[(i / 128) * 64 + (i / 32 % 2) * 32 + i % 32];
            let high = src[128 + (i / 128) * 32 + i % 32];
            let expected =
                ((low >> (i / 64 % 2 * 4)) & 15) | (((high >> (i / 32 % 4 * 2)) & 3) << 4);
            let p = base + 4 * (j / 5);
            let word = u32::from_le_bytes(dst[p..p + 4].try_into().unwrap());
            let shift = if j == 15 { 24 } else { 6 * (j % 5) };
            assert_eq!(((word >> shift) & 63) ^ 32, u32::from(expected));
            assert_eq!(&dst[base + 12..base + 14], &src[208..]);
            assert_eq!(dst[base + 14], src[192 + i / 16]);
            let group = i / 16 * 12;
            let words = |j: usize| {
                u32::from_le_bytes(packed[group + 4 * j..group + 4 * j + 4].try_into().unwrap())
            };
            let q = if j == 15 {
                (words(0) >> 30) | ((words(1) >> 30) << 2) | ((words(2) >> 30) << 4)
            } else {
                (words(j / 5) >> shift) & 63
            };
            assert_eq!(q ^ 32, u32::from(expected));
        }
    }
    #[test]
    fn q8_strips_and_compact_midpoints() {
        let src: [u8; 272] = std::array::from_fn(|j| j as u8);
        let mut dst = [0; 272];
        vector_eight(&src, &mut dst);
        for j in 0..8 {
            assert_eq!(&dst[j * 2..j * 2 + 2], &src[j * 34..j * 34 + 2]);
            assert_eq!(
                &dst[16 + j * 32..48 + j * 32],
                &src[2 + j * 34..34 + j * 34]
            );
        }
        let mut compact = [0; 112];
        compact_block(&src[..144], &mut compact);
        assert_eq!(&compact[..16], &src[..16]);
        for g in 0..8 {
            for lane in 0..32 {
                let mut code = 0;
                for b in 0..3 {
                    let p = 16 + g * 12 + b * 4 + lane / 8;
                    code |= ((compact[p] >> (lane % 8)) & 1) << b;
                }
                let original = (src[16 + g / 2 * 32 + lane] >> (g % 2 * 4)) & 15;
                assert_eq!(code, original / 2);
            }
        }
    }
}
