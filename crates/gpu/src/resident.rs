//! Private full-forward experiment. Only two fixed GGUF geometries are admitted.
//! The only CPU-visible data during a run are token IDs and complete output logits.
use crate::spirv_jit::*;
use ash::{vk, Device, Entry, Instance};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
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
#[derive(Default)]
struct Buffer {
    handle: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
}
struct Gpu {
    _ctx: Context,
    device: Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    bindings: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    sets: vk::DescriptorPool,
    mem: vk::PhysicalDeviceMemoryProperties,
    limit: u64,
    budget: u64,
    width: u32,
    buffers: Vec<Buffer>,
    pipelines: HashMap<Op, vk::Pipeline>,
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
            d.destroy_fence(self.fence, None);
            for p in self.pipelines.values() {
                d.destroy_pipeline(*p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.sets, None);
            d.destroy_descriptor_set_layout(self.bindings, None);
            for b in &self.buffers {
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.mem, None);
            }
            d.destroy_device(None);
        }
    }
}
impl Gpu {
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
            let device = i.create_device(
                p,
                &vk::DeviceCreateInfo::default().queue_create_infos(&queues),
                None,
            )?;
            let queue = device.get_device_queue(family, 0);
            let mut g = Self {
                _ctx: ctx,
                device,
                queue,
                mem,
                width,
                limit,
                budget,
                pool: Default::default(),
                cmd: Default::default(),
                fence: Default::default(),
                bindings: Default::default(),
                layout: Default::default(),
                sets: Default::default(),
                buffers: vec![],
                pipelines: HashMap::new(),
                descriptors: HashMap::new(),
                emit_time: Duration::ZERO,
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
            b.handle = d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )?;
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
            b.mem = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty),
                None,
            )?;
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
    fn pipeline(&mut self, op: Op) -> Result<vk::Pipeline> {
        if let Some(&p) = self.pipelines.get(&op) {
            return Ok(p);
        }
        let start = Instant::now();
        let code = emit(op, self.width);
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
            let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            d.destroy_shader_module(module, None);
            let p = result.map_err(|(_, e)| e)?[0];
            self.pipelines.insert(op, p);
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

/// Preserve all Q6_K codes. A lane reads one aligned uvec4 for 16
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
            let q = u32::from((lo & 15) | ((hi & 3) << 4));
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

struct Builder<'a> {
    g: &'a mut Gpu,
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
        let w = if self.compact && format == 12 && dims.len() == 3 {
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
            (self.g.repack(data, 210, 256, vector_block)?, VECTOR)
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
                self.pass(Op::Route(3.66f32.to_bits()), bias, bias)?;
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
    passes: Vec<Pass>,
    vocab: u32,
    len: u32,
    failed: bool,
    submits: usize,
}
impl Resident {
    /// With compact enabled, routed MiniCPM5 Q4_K codes are rounded to
    /// three-bit midpoints. This changes weights and is only for diagnostics.
    pub fn open(file: &gguf::Gguf, budget: u64, compact: bool) -> Result<Self> {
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
        // Preflight before touching gigabytes of mapped pages. Actual Vulkan
        // allocation requirements (including alignment) are charged again
        // against the original budget as each buffer is created.
        let scratch = u64::from(LOGITS + vocab * BATCH) * 4;
        let cache = u64::from(layers * kv * 256 * CTX) * 4;
        let needed = file
            .header
            .tensors
            .iter()
            .try_fold(scratch + cache, |sum, t| {
                let bytes = match t.ty.0 {
                    12 if compact && t.name.ends_with("_exps.weight") => {
                        (t.bytes() / 144).checked_mul(112)?
                    }
                    14 if !mini && t.name != "token_embd.weight" => {
                        (t.bytes() / 210).checked_mul(256)?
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
        gpu.alloc(cache, None)?;
        let passes = Builder {
            g: &mut gpu,
            file,
            compact,
            weights: HashMap::new(),
            passes: vec![],
            kv: 0,
        }
        .build(mini)?;
        Ok(Self {
            gpu,
            passes,
            vocab,
            len: 0,
            failed: false,
            submits: 0,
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
    pub fn truncate(&mut self, len: u32) {
        self.len = self.len.min(len);
    }
    /// Append one causal batch. Score every row for verification, only the
    /// final row for prefill. Call truncate to discard a provisional suffix.
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<Vec<f32>> {
        if self.failed
            || tokens.is_empty()
            || tokens.len() > (CTX - self.len) as usize
            || all && tokens.len() > BATCH as usize
            || tokens.iter().any(|&t| t >= self.vocab)
        {
            return Err("invalid batch or poisoned GPU context".into());
        }
        self.failed = true;
        let g = &mut self.gpu;
        let rows = tokens.len() as u32;
        let mut out = vec![0f32; (self.vocab * if all { rows } else { 1 }) as usize];
        // SAFETY: sole mutable owner. The previous fence completed before mapping
        // IDs, and coherent logits are read only after the host barrier and fence.
        // The validated context and batch bounds cover all dispatch dimensions.
        unsafe {
            let d = g.device.clone();
            let scratch = &g.buffers[0];
            let ptr = d.map_memory(scratch.mem, 0, scratch.size, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                ptr.cast::<u32>().add(self.len as usize),
                tokens.len(),
            );
            d.unmap_memory(scratch.mem);
            let cmd = g.cmd;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for start in (0..rows).step_by(BATCH as usize) {
                let count = (rows - start).min(BATCH);
                for pass in &self.passes {
                    let mut op = pass.op;
                    let mut skip = 0;
                    let (nx, ny, nz) = match &mut op {
                        Op::Embed(d, _) => (*d / g.width, count, 1),
                        Op::Mat {
                            n, dst, tile, fmt, ..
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
                            if !routed && batch.is_multiple_of(8) {
                                *tile =
                                    if matches!(*fmt, VECTOR | EIGHT) && batch.is_multiple_of(16) {
                                        16
                                    } else {
                                        8
                                    };
                            }
                            let split = if *n > 65535 { 4 } else { 1 };
                            (
                                *n / split
                                    / if *tile > 1 && matches!(*fmt, VECTOR | EIGHT) {
                                        g.width
                                    } else {
                                        1
                                    },
                                batch / *tile,
                                if routed { 16 } else { split },
                            )
                        }
                        Op::Norm { .. } | Op::Route(_) => (1, count, 1),
                        Op::Rope { heads, .. } => (*heads * 64 / g.width, count, 1),
                        Op::Attend { heads, .. } => (*heads, count, 1),
                    };
                    let pipe = g.pipeline(op)?;
                    let args = [self.len + start, skip, pass.kv];
                    let bytes = std::slice::from_raw_parts(args.as_ptr().cast(), 12);
                    d.cmd_pipeline_barrier(
                        cmd,
                        COMPUTE,
                        COMPUTE,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )],
                        &[],
                        &[],
                    );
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
                }
            }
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
            d.reset_fences(&[g.fence])?;
            d.queue_submit(
                g.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                g.fence,
            )?;
            self.submits += 1;
            d.wait_for_fences(&[g.fence], true, u64::MAX)?;
            let scratch = &g.buffers[0];
            let ptr = d.map_memory(scratch.mem, 0, scratch.size, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(
                ptr.cast::<f32>().add(LOGITS as usize),
                out.as_mut_ptr(),
                out.len(),
            );
            d.unmap_memory(scratch.mem);
        }
        if !out.iter().all(|v| v.is_finite()) || out.iter().all(|v| *v == 0.) {
            return Err("invalid logits".into());
        }
        self.failed = false;
        self.len += rows;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q6_repack_preserves_codes_and_scales() {
        let src: [u8; 210] = std::array::from_fn(|j| (j as u8).wrapping_mul(73).wrapping_add(17));
        let mut dst = [0; 256];
        vector_block(&src, &mut dst);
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
            assert_eq!((word >> shift) & 63, u32::from(expected));
            assert_eq!(&dst[base + 12..base + 14], &src[208..]);
            assert_eq!(dst[base + 14], src[192 + i / 16]);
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
