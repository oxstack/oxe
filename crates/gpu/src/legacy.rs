//! Exclusive, fence-serialized Vulkan queues for the suffix and target kernels.
#[cfg(feature = "image")]
#[path = "image.rs"]
pub mod image;
#[cfg(feature = "image")]
#[path = "llm.rs"]
pub mod llm;
#[cfg(all(feature = "image", target_os = "linux", target_arch = "aarch64"))]
#[path = "te.rs"]
pub mod te;
type R<T> = Result<T, String>;
#[cfg(feature = "hyperdrive")]
use oxn::shared_memory::MutableMemory;

#[cfg(any(feature = "suffix", feature = "hyperdrive"))]
use ash::ext;
use ash::{khr, vk, Device, Entry, Instance};
#[cfg(feature = "suffix")]
use oxn::shared_memory::SharedMemory;
#[cfg(any(feature = "suffix", feature = "hyperdrive"))]
use std::os::fd::AsFd;
use std::os::fd::{AsRawFd, IntoRawFd};

const DMA: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
const STORAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::STORAGE_BUFFER;
const COMPUTE: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
#[cfg(feature = "suffix")]
const CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/suffix.spv"));
#[cfg(feature = "suffix")]
pub const ROWS: usize = 256;
#[cfg(feature = "suffix")]
pub const HEADS: usize = 8;
#[cfg(feature = "suffix")]
pub const INDEX_BYTES: usize = 67 * 4096;
#[cfg(feature = "suffix")]
#[repr(C)]
pub struct Output {
    pub votes: [[f32; 64]; HEADS],
    pub scores: [[i32; ROWS]; HEADS],
}

#[derive(Default)]
struct Buffer {
    len: usize,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: Option<std::ptr::NonNull<u8>>,
}

struct Context {
    _entry: Entry,
    instance: Instance,
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the logical device, if created, has already been destroyed.
        unsafe { self.instance.destroy_instance(None) }
    }
}

#[cfg(feature = "suffix")]
pub enum Upload<'a> {
    Imported(SharedMemory),
    Staged(&'a [u8]),
}

#[cfg(feature = "hyperdrive")]
#[path = "fitq2.rs"]
pub mod fitq2;

const HOST: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
enum External {
    #[cfg(feature = "hyperdrive")]
    Fitq(Option<Box<[u32]>>),
    #[cfg(feature = "hyperdrive")]
    PackedFitq { request_coop: bool },
    #[cfg(feature = "suffix")]
    Index(SharedMemory),
    #[cfg(feature = "hyperdrive")]
    Activations(MutableMemory),
}
impl External {
    fn dma_fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
        match *self {
            #[cfg(feature = "suffix")]
            Self::Index(ref m) => Some(m.as_fd()),
            #[cfg(feature = "hyperdrive")]
            Self::Activations(ref m) => Some(m.as_fd()),
            #[cfg(feature = "hyperdrive")]
            Self::Fitq(_) | Self::PackedFitq { .. } => None,
        }
    }
}

struct Kernel {
    lengths: [usize; 3],
    code: &'static [u8],
    // None reads a validated VkDispatchIndirectCommand at offset zero
    // of binding 0, allowing one recorded command for all dense shapes.
    groups: Option<[u32; 2]>,
    cache_readback: bool,
    ffn: bool,
}

// A FITQ plan's panels share one logical device and one Vulkan queue.
// Plan serializes all submissions and waits before writing the shared input.
struct LogicalDevice {
    // All sibling plans obtain queue zero from this device.
    queue_lock: std::sync::Mutex<()>,
    #[cfg(feature = "hyperdrive")]
    m2_fitq: bool,
    #[cfg(feature = "hyperdrive")]
    coop_fitq: bool,
    context: Context,
    device: Device,
    pd: vk::PhysicalDevice,
    family: u32,
}
impl Drop for LogicalDevice {
    fn drop(&mut self) {
        // SAFETY: each queue waited idle and released its resources before the last owner.
        unsafe { self.device.destroy_device(None) }
    }
}
struct Queue {
    failed: bool,
    owner: std::sync::Arc<LogicalDevice>,
    variants: Vec<(vk::Pipeline, vk::CommandBuffer)>,
    set: vk::DescriptorSet,
    panel_start: u32,
    device: Device,
    queue: vk::Queue,
    buffers: [Buffer; 3],
    shared: Option<External>,
    sets: vk::DescriptorPool,
    bindings: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    #[cfg(all(test, feature = "image"))]
    stamps: vk::QueryPool,
    done: vk::Fence,
}
// SAFETY: all mapped addresses belong to this device. One worker owns
// each command buffer and fence. The owner serializes shared queue access.
unsafe impl Send for Queue {}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: handles start null and are registered immediately, so
        // partial construction and failed submissions use the same teardown.
        unsafe {
            let d = &self.device;
            {
                let _lock = self
                    .owner
                    .queue_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let _ = d.device_wait_idle();
            }
            #[cfg(all(test, feature = "image"))]
            d.destroy_query_pool(self.stamps, None);
            d.destroy_fence(self.done, None);
            d.destroy_command_pool(self.pool, None);
            d.destroy_pipeline(self.pipeline, None);
            for &(pipeline, _) in &self.variants {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.sets, None);
            d.destroy_descriptor_set_layout(self.bindings, None);
            for b in &self.buffers {
                if b.mapped.is_some() {
                    d.unmap_memory(b.memory);
                }
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.memory, None);
            }
        }
    }
}

#[cfg(any(test, feature = "suffix", feature = "hyperdrive"))]
fn mixed_only(feature: bool, mixed: bool, signed: bool) -> bool {
    feature && mixed && !signed
}

#[cfg(feature = "suffix")]
pub struct Suffix(Queue);
#[cfg(feature = "suffix")]
impl Suffix {
    pub fn open(upload: Upload<'_>) -> R<Self> {
        let (shared, packed) = match upload {
            Upload::Imported(m) if m.len() == INDEX_BYTES => (Some(External::Index(m)), None),
            Upload::Staged(p) if p.len() == INDEX_BYTES => (None, Some(p)),
            _ => return Err("suffix index size".into()),
        };
        // SAFETY: Vulkan 1.3 feature/extension checks precede use, all
        // pNext chains and borrowed slices outlive the corresponding call.
        let kernel = Kernel {
            lengths: [INDEX_BYTES, 128, size_of::<Output>()],
            code: CODE,
            groups: Some([HEADS as u32, 1]),
            cache_readback: false,
            ffn: false,
        };
        let mut q =
            unsafe { Queue::init(shared, kernel) }.map_err(|e| format!("Vulkan suffix: {e:?}"))?;
        if let Some(bytes) = packed {
            q.write(0, bytes);
        }
        Ok(Self(q))
    }
    pub fn run(&mut self, query: &[i8; 128]) -> R<&Output> {
        if self.0.failed {
            return Err("queue failed".into());
        }
        self.0.write(1, &query.map(|v| v as u8));
        self.0.dispatch()?;
        // SAFETY: fence completed, binding 2 holds exactly one aligned Output.
        Ok(unsafe { &*self.0.buffers[2].mapped.unwrap().as_ptr().cast::<Output>() })
    }
}

impl Queue {
    #[cfg(any(feature = "suffix", feature = "hyperdrive"))]
    unsafe fn init(shared: Option<External>, kernel: Kernel) -> Result<Self, vk::Result> {
        let fitq = shared.as_ref().is_some_and(|s| s.dma_fd().is_none());
        #[cfg(feature = "hyperdrive")]
        let packed = matches!(shared, Some(External::PackedFitq { .. }));
        #[cfg(not(feature = "hyperdrive"))]
        let packed = false;
        let entry = Entry::load().map_err(|_| vk::Result::ERROR_INCOMPATIBLE_DRIVER)?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let context = Context {
            _entry: entry,
            instance,
        };
        let i = &context.instance;
        let (pd, family) = i
            .enumerate_physical_devices()?
            .into_iter()
            .find_map(|p| {
                if i.get_physical_device_properties(p).api_version < vk::API_VERSION_1_3 {
                    return None;
                }
                let mut idp = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
                i.get_physical_device_properties2(
                    p,
                    &mut vk::PhysicalDeviceProperties2::default().push_next(&mut idp),
                );
                let mut feat = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
                i.get_physical_device_features2(
                    p,
                    &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut feat),
                );
                // Unit-test builds can exercise the identical shader on
                // other Vulkan 1.3 drivers with integer dot support.
                let portable_test = cfg!(test) && feat.shader_integer_dot_product != 0;
                if fitq {
                    let props = i.get_physical_device_properties(p);
                    // Imported weights and Adreno retain their original contract.
                    // Copied FITQ panels can use emulated integer dot for fallback.
                    let portable = packed
                        && props.vendor_id != 0x5143
                        && props.device_type != vk::PhysicalDeviceType::CPU;
                    let adreno = props.vendor_id == 0x5143
                        && idp.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated != 0;
                    if !(portable || adreno)
                        || feat.shader_integer_dot_product == 0
                        || kernel
                            .lengths
                            .iter()
                            .any(|&len| len > props.limits.max_storage_buffer_range as usize)
                    {
                        return None;
                    }
                } else if !portable_test
                    && !mixed_only(
                        feat.shader_integer_dot_product != 0,
                        idp.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated != 0,
                        idp.integer_dot_product4x8_bit_packed_signed_accelerated != 0,
                    )
                {
                    return None;
                }
                i.get_physical_device_queue_family_properties(p)
                    .iter()
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|q| (p, q as u32))
            })
            .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let extensions = [
            khr::external_memory_fd::NAME.as_ptr(),
            ext::external_memory_dma_buf::NAME.as_ptr(),
            ext::queue_family_foreign::NAME.as_ptr(),
        ];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.])];
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        let mut info = vk::DeviceCreateInfo::default()
            .push_next(&mut dot)
            .queue_create_infos(&queues);
        if shared.is_some() && !fitq {
            let mut props = vk::ExternalBufferProperties::default();
            i.get_physical_device_external_buffer_properties(
                pd,
                &vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(STORAGE)
                    .handle_type(DMA),
                &mut props,
            );
            if !props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
            {
                return Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
            }
            // vkCreateDevice rejects missing extensions. The caller can
            // retry with ordinary coherent buffers and no extensions.
            info = info.enabled_extension_names(&extensions);
        }
        #[cfg(feature = "hyperdrive")]
        let host_ext = [ext::external_memory_host::NAME.as_ptr()];
        #[cfg(feature = "hyperdrive")]
        if let Some(External::Fitq(Some(words))) = &shared {
            if !i
                .enumerate_device_extension_properties(pd)?
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ext::external_memory_host::NAME))
            {
                return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
            }
            let mut props = vk::ExternalBufferProperties::default();
            i.get_physical_device_external_buffer_properties(
                pd,
                &vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(STORAGE)
                    .handle_type(HOST),
                &mut props,
            );
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            i.get_physical_device_properties2(
                pd,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut host),
            );
            let align = host.min_imported_host_pointer_alignment;
            if !props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
                || align == 0
                || !(words.as_ptr() as u64).is_multiple_of(align)
                || !(kernel.lengths[0] as u64).is_multiple_of(align)
            {
                return Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
            }
            info = info.enabled_extension_names(&host_ext);
        }
        #[cfg(feature = "hyperdrive")]
        if matches!(shared, Some(External::PackedFitq { request_coop: true }))
            && i.get_physical_device_properties(pd).vendor_id != 0x5143
        {
            if let Some(device) = fitq2::cooperative_device(&context, pd, info) {
                return Self::from_device(context, device, pd, family, shared, kernel, true);
            }
        }
        let device = i.create_device(pd, &info, None)?;
        Self::from_device(
            context,
            device,
            pd,
            family,
            shared,
            kernel,
            #[cfg(feature = "hyperdrive")]
            false,
        )
    }

    unsafe fn from_device(
        context: Context,
        device: Device,
        pd: vk::PhysicalDevice,
        family: u32,
        shared: Option<External>,
        kernel: Kernel,
        #[cfg(feature = "hyperdrive")] coop_fitq: bool,
    ) -> Result<Self, vk::Result> {
        Self::on_device(
            std::sync::Arc::new(LogicalDevice {
                queue_lock: std::sync::Mutex::new(()),
                #[cfg(feature = "hyperdrive")]
                coop_fitq,
                // Only the legacy scalar tuning and qualification are M2-specific.
                #[cfg(feature = "hyperdrive")]
                m2_fitq: matches!(shared, Some(External::PackedFitq { .. })) && {
                    let props = context.instance.get_physical_device_properties(pd);
                    (props.vendor_id, props.device_id) == (0x10005, 0x8112)
                },
                context,
                device,
                pd,
                family,
            }),
            shared,
            kernel,
            None,
            0,
        )
    }
    unsafe fn on_device(
        owner: std::sync::Arc<LogicalDevice>,
        shared: Option<External>,
        kernel: Kernel,
        input: Option<vk::Buffer>,
        panel_start: u32,
    ) -> Result<Self, vk::Result> {
        let device = owner.device.clone();
        let queue = device.get_device_queue(owner.family, 0);
        let mut s = Self {
            failed: false,
            owner,
            variants: vec![],
            set: Default::default(),
            panel_start,
            device,
            queue,
            buffers: Default::default(),
            shared,
            sets: Default::default(),
            bindings: Default::default(),
            layout: Default::default(),
            pipeline: Default::default(),
            pool: Default::default(),
            cmd: Default::default(),
            #[cfg(all(test, feature = "image"))]
            stamps: Default::default(),
            done: Default::default(),
        };
        s.prepare(s.owner.pd, s.owner.family, kernel, input)?;
        Ok(s)
    }

    unsafe fn prepare(
        &mut self,
        pd: vk::PhysicalDevice,
        family: u32,
        kernel: Kernel,
        input: Option<vk::Buffer>,
    ) -> Result<(), vk::Result> {
        let d = &self.device;
        let i = &self.owner.context.instance;
        let types = i.get_physical_device_memory_properties(pd);
        let lengths = kernel.lengths;
        let dma = self.shared.as_ref().and_then(External::dma_fd);
        let fitq = self.shared.is_some() && dma.is_none();
        #[cfg(feature = "hyperdrive")]
        let host_ptr = match &self.shared {
            Some(External::Fitq(Some(words))) => Some(words.as_ptr().cast_mut().cast()),
            _ => None,
        };
        #[cfg(not(feature = "hyperdrive"))]
        let host_ptr: Option<*mut std::ffi::c_void> = None;
        let mut desc = [vk::DescriptorBufferInfo::default(); 3];
        for (n, b) in self.buffers.iter_mut().enumerate() {
            b.len = lengths[n];
            let size = b.len as u64;
            if let (1, Some(handle)) = (n, input) {
                // Binding only. The first panel owns this coherent allocation.
                desc[n] = vk::DescriptorBufferInfo::default()
                    .buffer(handle)
                    .range(size);
                continue;
            }
            let external = dma.filter(|_| n == 0);
            let host = host_ptr.filter(|_| n == 0);
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(if host.is_some() { HOST } else { DMA });
            let usage = if n == 0 && kernel.groups.is_none() {
                STORAGE | vk::BufferUsageFlags::INDIRECT_BUFFER
            } else {
                STORAGE
            };
            let mut ci = vk::BufferCreateInfo::default().size(size).usage(usage);
            if external.is_some() || host.is_some() {
                ci = ci.push_next(&mut ext);
            }
            b.handle = d.create_buffer(&ci, None)?;
            let req = d.get_buffer_memory_requirements(b.handle);
            let mut bits = req.memory_type_bits;
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(b.handle);
            let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(DMA);
            let mut duplicate = None;
            let mut flags =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            if kernel.ffn {
                flags |= vk::MemoryPropertyFlags::DEVICE_LOCAL;
            }
            if fitq && n == 0 {
                flags |= vk::MemoryPropertyFlags::HOST_CACHED;
            }
            #[cfg(feature = "hyperdrive")]
            let mut host_import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(HOST);
            #[cfg(feature = "hyperdrive")]
            if let Some(ptr) = host {
                if req.size != size {
                    return Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
                }
                let loader = ext::external_memory_host::Device::new(i, d);
                let mut props = vk::MemoryHostPointerPropertiesEXT::default();
                (loader.fp().get_memory_host_pointer_properties_ext)(
                    d.handle(),
                    HOST,
                    ptr,
                    &mut props,
                )
                .result()?;
                bits &= props.memory_type_bits;
                host_import.p_host_pointer = ptr;
                ai = ai.push_next(&mut host_import);
            }
            if let Some(memory) = external {
                if req.size != size {
                    return Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
                }
                let fd = memory
                    .try_clone_to_owned()
                    .map_err(|_| vk::Result::ERROR_TOO_MANY_OBJECTS)?;
                let mut properties = vk::MemoryFdPropertiesKHR::default();
                khr::external_memory_fd::Device::new(i, d).get_memory_fd_properties(
                    DMA,
                    fd.as_raw_fd(),
                    &mut properties,
                )?;
                bits &= properties.memory_type_bits;
                flags = vk::MemoryPropertyFlags::empty();
                import.fd = fd.as_raw_fd();
                duplicate = Some(fd);
                ai = ai.push_next(&mut import);
            }
            if host.is_some() || external.is_some() {
                ai = ai.push_next(&mut dedicated);
            }
            let ty = (0..types.memory_type_count)
                .filter(|&t| {
                    bits & (1 << t) != 0
                        && types.memory_types[t as usize]
                            .property_flags
                            .contains(flags)
                })
                // Turnip exposes uncached coherent memory first. The mixed
                // reduction reads every output word on the CPU. Prefer cached
                // coherent readback while keeping upload and import order.
                .min_by_key(|&t| {
                    kernel.cache_readback
                        && n == 2
                        && !types.memory_types[t as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_CACHED)
                })
                .ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
            b.memory = d.allocate_memory(&ai.memory_type_index(ty), None)?;
            if let Some(fd) = duplicate {
                // Vulkan consumed the duplicate only on successful allocation.
                let _ = fd.into_raw_fd();
            } else if host.is_none() {
                let p = d.map_memory(b.memory, 0, size, vk::MemoryMapFlags::empty())?;
                b.mapped = Some(
                    std::ptr::NonNull::new(p.cast()).ok_or(vk::Result::ERROR_MEMORY_MAP_FAILED)?,
                );
            }
            d.bind_buffer_memory(b.handle, b.memory, 0)?;
            desc[n] = vk::DescriptorBufferInfo::default()
                .buffer(b.handle)
                .range(size);
        }
        let bindings = [0, 1, 2].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        self.bindings = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?;
        let layouts = [self.bindings];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(4)];
        self.layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(if fitq { &push } else { &[] }),
            None,
        )?;
        let size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3);
        self.sets = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&[size]),
            None,
        )?;
        let sets = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.sets)
                .set_layouts(&layouts),
        )?;
        let writes = [0, 1, 2].map(|n| {
            vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .dst_binding(n as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&desc[n]))
        });
        d.update_descriptor_sets(&writes, &[]);
        self.pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )?;
        self.done = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        self.set = sets[0];
        self.record(kernel)
    }
    unsafe fn record(&mut self, kernel: Kernel) -> Result<(), vk::Result> {
        let pipeline =
            self.create_pipeline(kernel.code, vk::PipelineShaderStageCreateFlags::empty())?;
        self.record_pipeline(kernel, pipeline)
    }
    // Creating an optional pipeline must leave all scalar commands intact on failure.
    unsafe fn create_pipeline(
        &self,
        code: &[u8],
        flags: vk::PipelineShaderStageCreateFlags,
    ) -> Result<vk::Pipeline, vk::Result> {
        let d = &self.device;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(code))
            .map_err(|_| vk::Result::ERROR_INVALID_SHADER_NV)?;
        let shader =
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .flags(flags)
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipeline = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)],
            None,
        );
        d.destroy_shader_module(shader, None);
        Ok(pipeline.map_err(|(_, err)| err)?[0])
    }
    unsafe fn record_pipeline(
        &mut self,
        kernel: Kernel,
        pipeline: vk::Pipeline,
    ) -> Result<(), vk::Result> {
        let d = &self.device;
        let family = self.owner.family;
        let dma = self.shared.as_ref().and_then(External::dma_fd);
        let lengths = kernel.lengths;
        let sets = [self.set];
        if self.pipeline != vk::Pipeline::null() {
            self.variants.push((self.pipeline, self.cmd));
        }
        self.pipeline = pipeline;
        self.cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .command_buffer_count(1),
        )?[0];
        d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())?;
        let weight = vk::BufferMemoryBarrier::default()
            .buffer(self.buffers[0].handle)
            .size(lengths[0] as u64);
        if dma.is_some() {
            d.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                COMPUTE,
                Default::default(),
                &[],
                &[weight
                    .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                    .dst_queue_family_index(family)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
            );
        }
        let bind = vk::PipelineBindPoint::COMPUTE;
        d.cmd_bind_pipeline(self.cmd, bind, self.pipeline);
        d.cmd_bind_descriptor_sets(self.cmd, bind, self.layout, 0, &sets, &[]);
        if self.shared.is_some() && dma.is_none() {
            d.cmd_push_constants(
                self.cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &self.panel_start.to_ne_bytes(),
            );
        }
        if let Some([x, y]) = kernel.groups {
            #[cfg(all(test, feature = "image"))]
            if image::probe_kernel(kernel.code)
                && self
                    .owner
                    .context
                    .instance
                    .get_physical_device_queue_family_properties(self.owner.pd)
                    [family as usize]
                    .timestamp_valid_bits
                    > 0
            {
                self.stamps = d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )?;
                d.cmd_reset_query_pool(self.cmd, self.stamps, 0, 2);
                d.cmd_write_timestamp(
                    self.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.stamps,
                    0,
                );
            }
            d.cmd_dispatch(self.cmd, x, y, 1);
            #[cfg(all(test, feature = "image"))]
            if self.stamps != vk::QueryPool::null() {
                d.cmd_write_timestamp(
                    self.cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.stamps,
                    1,
                );
            }
        } else {
            d.cmd_dispatch_indirect(self.cmd, self.buffers[0].handle, 0);
            if kernel.ffn {
                d.cmd_pipeline_barrier(
                    self.cmd,
                    COMPUTE,
                    COMPUTE,
                    Default::default(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    &[],
                    &[],
                );
                d.cmd_dispatch_indirect(self.cmd, self.buffers[0].handle, 12);
            }
        }
        if dma.is_some() {
            d.cmd_pipeline_barrier(
                self.cmd,
                COMPUTE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                Default::default(),
                &[],
                &[weight
                    .src_queue_family_index(family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                    .src_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
            );
        }
        let dst = (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
        // Klein retains activations in binding 2 across ordered submissions.
        #[cfg(feature = "image")]
        let retained = kernel.code == image::VAE_ATTN;
        #[cfg(all(feature = "image", target_os = "linux", target_arch = "aarch64"))]
        let retained = retained || kernel.code == te::CODE;
        #[cfg(feature = "image")]
        let dst = if retained {
            (
                dst.0 | COMPUTE,
                dst.1 | vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            )
        } else {
            dst
        };
        d.cmd_pipeline_barrier(
            self.cmd,
            COMPUTE,
            dst.0,
            Default::default(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(dst.1)],
            &[],
            &[],
        );
        d.end_command_buffer(self.cmd)
    }

    // Only private kernel wrappers call this, with the validated binding size.
    fn write(&mut self, n: usize, bytes: &[u8]) {
        let b = &mut self.buffers[n];
        assert!(bytes.len() <= b.len);
        // SAFETY: exclusive coherent mapping, no pending dispatch.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.mapped.unwrap().as_ptr(), bytes.len())
        };
    }
    fn dispatch(&mut self) -> R<()> {
        self.submit()?;
        self.wait()
    }
    fn submit(&mut self) -> R<()> {
        self.submit_cmd(self.cmd)
    }
    fn submit_cmd(&mut self, cmd: vk::CommandBuffer) -> R<()> {
        // SAFETY: single owner, prerecording fixes all bindings. Poison on
        // failure so a failed fence wait can never lead to host reuse.
        self.failed = true;
        unsafe {
            let d = &self.device;
            let cmds = [cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let _lock = self
                .owner
                .queue_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            d.reset_fences(&[self.done])
                .and_then(|_| d.queue_submit(self.queue, &submits, self.done))
                .map_err(|e| format!("mixed submit: {e:?}"))
        }
    }
    fn wait(&mut self) -> R<()> {
        // SAFETY: same exclusive queue and submitted fence.
        unsafe {
            self.device
                .wait_for_fences(&[self.done], true, u64::MAX)
                .map_err(|e| format!("mixed dispatch: {e:?}"))?;
            self.failed = false;
            Ok(())
        }
    }
}
#[cfg(feature = "hyperdrive")]
#[path = "mixed.rs"]
mod mixed;
#[cfg(feature = "hyperdrive")]
pub use mixed::*;

/// Bracket host writes to a FastRPC allocation.
#[cfg(not(target_os = "linux"))]
pub fn sync(_: std::os::fd::BorrowedFd<'_>, _: u64) -> R<()> {
    Err("DMA_BUF_IOCTL_SYNC requires Linux".into())
}

/// Bracket host writes to a FastRPC allocation.
#[cfg(target_os = "linux")]
pub fn sync(fd: std::os::fd::BorrowedFd<'_>, flags: u64) -> R<()> {
    loop {
        // SAFETY: DMA_BUF_IOCTL_SYNC takes one u64. The allocation owns
        // this fd through both calls. Reject non-DMA-BUF exporters.
        if unsafe { libc::ioctl(fd.as_raw_fd(), libc::_IOW::<u64>(b'b' as u32, 0), &flags) } == 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(format!("DMA_BUF_IOCTL_SYNC: {e}"));
        }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn packed_dot_selection() {
        for bits in 0..8 {
            assert_eq!(
                super::mixed_only(bits & 4 != 0, bits & 2 != 0, bits & 1 != 0),
                bits == 6
            );
        }
    }
}
