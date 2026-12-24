//! Zero-dependency Vulkan 1.2 compute offload for dense Qwen4-35B-A3B prefill on Adreno X1-45
//! (and any other Vulkan 1.2+ compute GPU with `shaderFloat16` + `storageBuffer16BitAccess`).
//!
//! Dynamically loads `libvulkan.so.1` via `dlopen` (zero build-time Vulkan SDK dependency) and
//! uses unified zero-copy coherent cached memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT |
//! HOST_CACHED`) to run concurrently with Oryon CPU i8mm kernels and/or Hexagon v73 HMX.

#[cfg(target_os = "linux")]
mod imp {
    include!("vk_gemm_w8_spv.inc");

    use std::cell::UnsafeCell;
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::Arc;

    use gguf::{GgmlType, TensorInfo};
    use kernels_sys::QType;

    pub const DEFAULT_MIN_TOKENS: usize = 64;
    const MAX_ACT_ROWS: usize = 512;
    const MAX_ACT_K: usize = 8192;
    const MAX_OUT_O: usize = 12288;

    type VkFlags = u32;
    type VkBool32 = u32;
    type VkDeviceSize = u64;
    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;
    type VkDevice = *mut c_void;
    type VkQueue = *mut c_void;
    type VkCommandPool = u64;
    type VkCommandBuffer = *mut c_void;
    type VkDeviceMemory = u64;
    type VkBuffer = u64;
    type VkShaderModule = u64;
    type VkDescriptorSetLayout = u64;
    type VkPipelineLayout = u64;
    type VkPipeline = u64;
    type VkDescriptorPool = u64;
    type VkDescriptorSet = u64;
    type VkFence = u64;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_app_name: *const c_char,
        app_ver: u32,
        p_eng_name: *const c_char,
        eng_ver: u32,
        api_ver: u32,
    }
    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_app_info: *const VkApplicationInfo,
        layer_cnt: u32,
        pp_layers: *const *const c_char,
        ext_cnt: u32,
        pp_exts: *const *const c_char,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkQueueFamilyProperties {
        queue_flags: VkFlags,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_img_gran: [u32; 3],
    }
    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }
    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        layer_cnt: u32,
        pp_layers: *const *const c_char,
        ext_cnt: u32,
        pp_exts: *const *const c_char,
        p_enabled_features: *const c_void,
    }
    #[repr(C)]
    struct VkPhysicalDeviceFloat16Int8Features {
        s_type: u32,
        p_next: *const c_void,
        shader_float16: VkBool32,
        shader_int8: VkBool32,
    }
    #[repr(C)]
    struct VkPhysicalDevice16BitStorageFeatures {
        s_type: u32,
        p_next: *const c_void,
        storage_buffer_16bit: VkBool32,
        uniform_and_storage_16bit: VkBool32,
        storage_push_constant_16: VkBool32,
        storage_input_output_16: VkBool32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryType {
        property_flags: VkFlags,
        heap_index: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryHeap {
        size: VkDeviceSize,
        flags: VkFlags,
    }
    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }
    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        size: VkDeviceSize,
        usage: VkFlags,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct VkMemoryRequirements {
        size: VkDeviceSize,
        alignment: VkDeviceSize,
        memory_type_bits: u32,
    }
    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: VkDeviceSize,
        memory_type_index: u32,
    }
    #[repr(C)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        code_size: usize,
        p_code: *const u32,
    }
    #[repr(C)]
    struct VkDescriptorSetLayoutBinding {
        binding: u32,
        descriptor_type: u32,
        descriptor_count: u32,
        stage_flags: VkFlags,
        p_immutable_samplers: *const c_void,
    }
    #[repr(C)]
    struct VkDescriptorSetLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        binding_count: u32,
        p_bindings: *const VkDescriptorSetLayoutBinding,
    }
    #[repr(C)]
    struct VkPushConstantRange {
        stage_flags: VkFlags,
        offset: u32,
        size: u32,
    }
    #[repr(C)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        set_layout_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const VkPushConstantRange,
    }
    #[repr(C)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkFlags,
        module: VkShaderModule,
        p_name: *const c_char,
        p_spec: *const c_void,
    }
    #[repr(C)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkPipelineLayout,
        base_pipeline_handle: VkPipeline,
        base_pipeline_index: i32,
    }
    #[repr(C)]
    struct VkDescriptorPoolSize {
        ty: u32,
        descriptor_count: u32,
    }
    #[repr(C)]
    struct VkDescriptorPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        max_sets: u32,
        pool_size_count: u32,
        p_pool_sizes: *const VkDescriptorPoolSize,
    }
    #[repr(C)]
    struct VkDescriptorSetAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        descriptor_pool: VkDescriptorPool,
        descriptor_set_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
    }
    #[repr(C)]
    struct VkDescriptorBufferInfo {
        buffer: VkBuffer,
        offset: VkDeviceSize,
        range: VkDeviceSize,
    }
    #[repr(C)]
    struct VkWriteDescriptorSet {
        s_type: u32,
        p_next: *const c_void,
        dst_set: VkDescriptorSet,
        dst_binding: u32,
        dst_array_element: u32,
        descriptor_count: u32,
        descriptor_type: u32,
        p_image_info: *const c_void,
        p_buffer_info: *const VkDescriptorBufferInfo,
        p_texel_buffer_view: *const c_void,
    }
    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
    }
    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkCommandPool,
        level: u32,
        command_buffer_count: u32,
    }
    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_inheritance: *const c_void,
    }
    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_sem_cnt: u32,
        p_wait_sems: *const c_void,
        p_wait_dst_stage: *const VkFlags,
        cmd_buf_cnt: u32,
        p_cmd_bufs: *const VkCommandBuffer,
        sig_sem_cnt: u32,
        p_sig_sems: *const c_void,
    }
    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
    }

    #[allow(non_snake_case)]
    struct VkFns {
        lib: *mut c_void,
        vkCreateInstance: unsafe extern "C" fn(
            *const VkInstanceCreateInfo,
            *const c_void,
            *mut VkInstance,
        ) -> i32,
        vkDestroyInstance: unsafe extern "C" fn(VkInstance, *const c_void),
        vkEnumeratePhysicalDevices:
            unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> i32,
        vkGetPhysicalDeviceQueueFamilyProperties:
            unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
        vkGetPhysicalDeviceMemoryProperties:
            unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
        vkCreateDevice: unsafe extern "C" fn(
            VkPhysicalDevice,
            *const VkDeviceCreateInfo,
            *const c_void,
            *mut VkDevice,
        ) -> i32,
        vkDestroyDevice: unsafe extern "C" fn(VkDevice, *const c_void),
        vkGetDeviceQueue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
        vkCreateBuffer: unsafe extern "C" fn(
            VkDevice,
            *const VkBufferCreateInfo,
            *const c_void,
            *mut VkBuffer,
        ) -> i32,
        vkDestroyBuffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
        vkGetBufferMemoryRequirements:
            unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
        vkAllocateMemory: unsafe extern "C" fn(
            VkDevice,
            *const VkMemoryAllocateInfo,
            *const c_void,
            *mut VkDeviceMemory,
        ) -> i32,
        vkFreeMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
        vkBindBufferMemory:
            unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> i32,
        vkMapMemory: unsafe extern "C" fn(
            VkDevice,
            VkDeviceMemory,
            VkDeviceSize,
            VkDeviceSize,
            VkFlags,
            *mut *mut c_void,
        ) -> i32,
        vkCreateShaderModule: unsafe extern "C" fn(
            VkDevice,
            *const VkShaderModuleCreateInfo,
            *const c_void,
            *mut VkShaderModule,
        ) -> i32,
        vkDestroyShaderModule: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
        vkCreateDescriptorSetLayout: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorSetLayoutCreateInfo,
            *const c_void,
            *mut VkDescriptorSetLayout,
        ) -> i32,
        vkDestroyDescriptorSetLayout:
            unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
        vkCreatePipelineLayout: unsafe extern "C" fn(
            VkDevice,
            *const VkPipelineLayoutCreateInfo,
            *const c_void,
            *mut VkPipelineLayout,
        ) -> i32,
        vkDestroyPipelineLayout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
        vkCreateComputePipelines: unsafe extern "C" fn(
            VkDevice,
            u64,
            u32,
            *const VkComputePipelineCreateInfo,
            *const c_void,
            *mut VkPipeline,
        ) -> i32,
        vkDestroyPipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
        vkCreateDescriptorPool: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorPoolCreateInfo,
            *const c_void,
            *mut VkDescriptorPool,
        ) -> i32,
        vkDestroyDescriptorPool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
        vkAllocateDescriptorSets: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorSetAllocateInfo,
            *mut VkDescriptorSet,
        ) -> i32,
        vkUpdateDescriptorSets:
            unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
        vkCreateCommandPool: unsafe extern "C" fn(
            VkDevice,
            *const VkCommandPoolCreateInfo,
            *const c_void,
            *mut VkCommandPool,
        ) -> i32,
        vkDestroyCommandPool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
        vkAllocateCommandBuffers: unsafe extern "C" fn(
            VkDevice,
            *const VkCommandBufferAllocateInfo,
            *mut VkCommandBuffer,
        ) -> i32,
        vkBeginCommandBuffer:
            unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> i32,
        vkEndCommandBuffer: unsafe extern "C" fn(VkCommandBuffer) -> i32,
        vkCmdBindPipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
        vkCmdBindDescriptorSets: unsafe extern "C" fn(
            VkCommandBuffer,
            u32,
            VkPipelineLayout,
            u32,
            u32,
            *const VkDescriptorSet,
            u32,
            *const u32,
        ),
        vkCmdPushConstants: unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineLayout,
            VkFlags,
            u32,
            u32,
            *const c_void,
        ),
        vkCmdDispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
        vkQueueSubmit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> i32,
        vkCreateFence: unsafe extern "C" fn(
            VkDevice,
            *const VkFenceCreateInfo,
            *const c_void,
            *mut VkFence,
        ) -> i32,
        vkDestroyFence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
        vkWaitForFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> i32,
        vkResetFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> i32,
    }

    impl VkFns {
        #[expect(clippy::missing_transmute_annotations)]
        unsafe fn load() -> Result<Self, String> {
            let soname = CString::new("libvulkan.so.1").unwrap();
            let lib = libc::dlopen(soname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                return Err("qwen4-gpu: libvulkan.so.1 not available".into());
            }
            macro_rules! sym {
                ($name:ident) => {{
                    let cs = CString::new(stringify!($name)).unwrap();
                    let p = libc::dlsym(lib, cs.as_ptr());
                    if p.is_null() {
                        libc::dlclose(lib);
                        return Err(format!(
                            "qwen4-gpu: missing Vulkan symbol {}",
                            stringify!($name)
                        ));
                    }
                    std::mem::transmute(p)
                }};
            }
            Ok(Self {
                lib,
                vkCreateInstance: sym!(vkCreateInstance),
                vkDestroyInstance: sym!(vkDestroyInstance),
                vkEnumeratePhysicalDevices: sym!(vkEnumeratePhysicalDevices),
                vkGetPhysicalDeviceQueueFamilyProperties: sym!(
                    vkGetPhysicalDeviceQueueFamilyProperties
                ),
                vkGetPhysicalDeviceMemoryProperties: sym!(vkGetPhysicalDeviceMemoryProperties),
                vkCreateDevice: sym!(vkCreateDevice),
                vkDestroyDevice: sym!(vkDestroyDevice),
                vkGetDeviceQueue: sym!(vkGetDeviceQueue),
                vkCreateBuffer: sym!(vkCreateBuffer),
                vkDestroyBuffer: sym!(vkDestroyBuffer),
                vkGetBufferMemoryRequirements: sym!(vkGetBufferMemoryRequirements),
                vkAllocateMemory: sym!(vkAllocateMemory),
                vkFreeMemory: sym!(vkFreeMemory),
                vkBindBufferMemory: sym!(vkBindBufferMemory),
                vkMapMemory: sym!(vkMapMemory),
                vkCreateShaderModule: sym!(vkCreateShaderModule),
                vkDestroyShaderModule: sym!(vkDestroyShaderModule),
                vkCreateDescriptorSetLayout: sym!(vkCreateDescriptorSetLayout),
                vkDestroyDescriptorSetLayout: sym!(vkDestroyDescriptorSetLayout),
                vkCreatePipelineLayout: sym!(vkCreatePipelineLayout),
                vkDestroyPipelineLayout: sym!(vkDestroyPipelineLayout),
                vkCreateComputePipelines: sym!(vkCreateComputePipelines),
                vkDestroyPipeline: sym!(vkDestroyPipeline),
                vkCreateDescriptorPool: sym!(vkCreateDescriptorPool),
                vkDestroyDescriptorPool: sym!(vkDestroyDescriptorPool),
                vkAllocateDescriptorSets: sym!(vkAllocateDescriptorSets),
                vkUpdateDescriptorSets: sym!(vkUpdateDescriptorSets),
                vkCreateCommandPool: sym!(vkCreateCommandPool),
                vkDestroyCommandPool: sym!(vkDestroyCommandPool),
                vkAllocateCommandBuffers: sym!(vkAllocateCommandBuffers),
                vkBeginCommandBuffer: sym!(vkBeginCommandBuffer),
                vkEndCommandBuffer: sym!(vkEndCommandBuffer),
                vkCmdBindPipeline: sym!(vkCmdBindPipeline),
                vkCmdBindDescriptorSets: sym!(vkCmdBindDescriptorSets),
                vkCmdPushConstants: sym!(vkCmdPushConstants),
                vkCmdDispatch: sym!(vkCmdDispatch),
                vkQueueSubmit: sym!(vkQueueSubmit),
                vkCreateFence: sym!(vkCreateFence),
                vkDestroyFence: sym!(vkDestroyFence),
                vkWaitForFences: sym!(vkWaitForFences),
                vkResetFences: sym!(vkResetFences),
            })
        }
    }

    struct VkBuf {
        buf: VkBuffer,
        mem: VkDeviceMemory,
        ptr: *mut c_void,
        size: VkDeviceSize,
    }

    impl VkBuf {
        unsafe fn new(
            f: &VkFns,
            dev: VkDevice,
            mem_idx: u32,
            size: VkDeviceSize,
        ) -> Result<Self, String> {
            let bci = VkBufferCreateInfo {
                s_type: 12,
                p_next: null(),
                flags: 0,
                size,
                usage: 0x80, // VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            let mut buf: VkBuffer = 0;
            if (f.vkCreateBuffer)(dev, &bci, null(), &mut buf) != 0 {
                return Err("qwen4-gpu: vkCreateBuffer failed".into());
            }
            let mut mr = VkMemoryRequirements::default();
            (f.vkGetBufferMemoryRequirements)(dev, buf, &mut mr);
            let mai = VkMemoryAllocateInfo {
                s_type: 5,
                p_next: null(),
                allocation_size: mr.size,
                memory_type_index: mem_idx,
            };
            let mut mem: VkDeviceMemory = 0;
            if (f.vkAllocateMemory)(dev, &mai, null(), &mut mem) != 0 {
                (f.vkDestroyBuffer)(dev, buf, null());
                return Err(format!(
                    "qwen4-gpu: vkAllocateMemory ({} MiB) failed",
                    mr.size >> 20
                ));
            }
            if (f.vkBindBufferMemory)(dev, buf, mem, 0) != 0 {
                (f.vkFreeMemory)(dev, mem, null());
                (f.vkDestroyBuffer)(dev, buf, null());
                return Err("qwen4-gpu: vkBindBufferMemory failed".into());
            }
            let mut ptr: *mut c_void = null_mut();
            if (f.vkMapMemory)(dev, mem, 0, size, 0, &mut ptr) != 0 || ptr.is_null() {
                (f.vkFreeMemory)(dev, mem, null());
                (f.vkDestroyBuffer)(dev, buf, null());
                return Err("qwen4-gpu: vkMapMemory failed".into());
            }
            Ok(Self {
                buf,
                mem,
                ptr,
                size,
            })
        }

        unsafe fn destroy(&self, f: &VkFns, dev: VkDevice) {
            (f.vkFreeMemory)(dev, self.mem, null());
            (f.vkDestroyBuffer)(dev, self.buf, null());
        }
    }

    #[inline]
    fn f32_to_f16(v: f32) -> u16 {
        // IEEE-754 round-to-nearest-even FP32 -> FP16.
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let frac = bits & 0x007f_ffff;
        if exp > 15 {
            return if exp == 128 && frac != 0 {
                sign | 0x7e00
            } else {
                sign | 0x7c00
            };
        }
        if exp < -14 {
            if exp < -24 {
                return sign;
            }
            let shift = (-14 - exp) as u32;
            let mant = (frac | 0x0080_0000) >> (shift + 13);
            return sign | (mant as u16);
        }
        let h_exp = ((exp + 15) as u16) << 10;
        let round = (frac >> 13) + ((frac >> 12) & 1);
        sign | (h_exp + round as u16)
    }

    #[derive(Clone, Copy)]
    struct VkLinear {
        k: usize,
        o: usize,
        /// Byte offset inside `buf_b` (int8 K-major weights; STORAGE_BUFFER_DYNAMIC).
        b_off_bytes: u32,
        /// Byte offset inside `buf_bs` (f16 per-32-K-block scales; STORAGE_BUFFER_DYNAMIC).
        bs_off_bytes: u32,
    }

    #[derive(Default)]
    #[repr(align(128))]
    struct CacheLine<T>(T);

    #[derive(Default)]
    struct SpinBarrier {
        count: CacheLine<AtomicU32>,
        gen: CacheLine<AtomicU32>,
        waiters: CacheLine<AtomicU32>,
    }

    impl SpinBarrier {
        #[inline]
        fn wait(&self, nth: usize) {
            if nth <= 1 {
                return;
            }
            let g = self.gen.0.load(Ordering::Acquire);
            if self.count.0.fetch_add(1, Ordering::AcqRel) as usize + 1 == nth {
                self.count.0.store(0, Ordering::Relaxed);
                self.gen.0.store(g.wrapping_add(1), Ordering::SeqCst);
                #[cfg(target_os = "linux")]
                if self.waiters.0.load(Ordering::SeqCst) > 0 {
                    unsafe {
                        libc::syscall(
                            libc::SYS_futex,
                            &self.gen.0 as *const AtomicU32,
                            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
                            i32::MAX,
                            std::ptr::null::<libc::timespec>(),
                            std::ptr::null::<u32>(),
                            0i32,
                        );
                    }
                }
            } else {
                let mut spins = 0u32;
                while self.gen.0.load(Ordering::Acquire) == g {
                    if spins < 256 {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        #[cfg(target_os = "linux")]
                        {
                            self.waiters.0.fetch_add(1, Ordering::SeqCst);
                            if self.gen.0.load(Ordering::SeqCst) == g {
                                unsafe {
                                    libc::syscall(
                                        libc::SYS_futex,
                                        &self.gen.0 as *const AtomicU32,
                                        libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                                        g,
                                        std::ptr::null::<libc::timespec>(),
                                        std::ptr::null::<u32>(),
                                        0i32,
                                    );
                                }
                            }
                            self.waiters.0.fetch_sub(1, Ordering::Relaxed);
                        }
                        #[cfg(not(target_os = "linux"))]
                        {
                            if spins < 2048 {
                                spins += 1;
                                std::thread::yield_now();
                            } else {
                                std::thread::sleep(std::time::Duration::from_micros(20));
                            }
                        }
                    }
                }
            }
        }
    }

    #[derive(Default)]
    struct MtState {
        ok: bool,
        lin: Option<VkLinear>,
        in_flight: bool,
        pending: Option<(usize, std::thread::JoinHandle<Result<(), String>>)>,
    }

    /// Eligible large dense Qwen4-35B trunk projections for Vulkan FP16 compute offload.
    pub fn is_candidate_tensor(t: &TensorInfo) -> bool {
        if t.shape.len() != 2 || !t.name.starts_with("blk.") {
            return false;
        }
        if t.name.contains("_exps.") || t.name.contains("_inject.") || t.name.starts_with("blk.40.")
        {
            return false;
        }
        if !matches!(
            t.ty,
            GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K
        ) {
            return false;
        }
        let k = t.shape[0] as usize;
        let o = t.shape[1] as usize;
        k <= MAX_ACT_K
            && o <= MAX_OUT_O
            && k >= 2048
            && o >= 2048
            && k.is_multiple_of(32)
            && o.is_multiple_of(32)
            && k * o >= 2048 * 4096
    }

    // Views of host-coherent memory owned by Qwen4VkPrefill. Only the
    // submission thread starts an upload. Drop joins it before unmapping.
    struct Upload {
        file: std::fs::File,
        offset: u64,
        tensor: TensorInfo,
        b: usize,
        scales: usize,
    }
    impl Upload {
        fn stage(&self, raw: &mut Vec<u8>) -> Result<(), String> {
            use std::os::unix::fs::FileExt;
            use std::os::unix::io::AsRawFd;
            let t = &self.tensor;
            let n_threads = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(4);
            let (b_base_addr, bs_base_addr) = (self.b, self.scales);
            let ty = match t.ty {
                GgmlType::Q8_0 => QType::Q8_0,
                GgmlType::Q4_K => QType::Q4K,
                GgmlType::Q5_K => QType::Q5K,
                GgmlType::Q6_K => QType::Q6K,
                _ => return Err("unsupported GPU projection".into()),
            };
            let k = t.shape[0] as usize;
            let o = t.shape[1] as usize;
            let nb = k / 32;
            let nbytes = ty.row_bytes(k) * o;
            if !k.is_multiple_of(ty.qk()) || Some(nbytes as u64) != t.checked_bytes() {
                return Err("invalid GPU weight extent".into());
            }
            if raw.len() < nbytes {
                raw.resize(nbytes, 0);
            }
            let f = &self.file;
            let file_off = self.offset;
            if file_off
                .checked_add(nbytes as u64)
                .is_none_or(|end| end > i64::MAX as u64)
            {
                return Err("invalid file range".into());
            }
            f.read_exact_at(&mut raw[..nbytes], file_off)
                .map_err(|e| format!("qwen4-gpu: read {}: {e}", t.name))?;
            unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    file_off as i64,
                    nbytes as i64,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
            let rb = nbytes / o;
            let raw_slice = &raw[..nbytes];
            // Cache-blocked parallel transpose [O, K] -> K-major [K, O] int8 + [K/32, O] f16 scales.
            // Q8_0 tensors copy their exact int8 codes & f16 scales directly (zero dequant/requant!).
            std::thread::scope(|s| {
                for tid in 0..n_threads {
                    s.spawn(move || {
                        let r_start = (o * tid / n_threads) & !63usize;
                        let r_end = if tid + 1 == n_threads {
                            o
                        } else {
                            (o * (tid + 1) / n_threads) & !63usize
                        };
                        let dst_b = b_base_addr as *mut i8;
                        let dst_bs = bs_base_addr as *mut u16;
                        let mut tile_q = vec![0i8; 64 * k];
                        let mut tile_s = vec![0u16; 64 * nb];
                        let mut row_f32 = if ty == QType::Q8_0 {
                            Vec::new()
                        } else {
                            vec![0.0f32; k]
                        };
                        let mut r0 = r_start;
                        while r0 < r_end {
                            let nr = (r_end - r0).min(64);
                            for dr in 0..nr {
                                let r = r0 + dr;
                                let row_raw = &raw_slice[r * rb..(r + 1) * rb];
                                let dq = &mut tile_q[dr * k..(dr + 1) * k];
                                let ds = &mut tile_s[dr * nb..(dr + 1) * nb];
                                if ty == QType::Q8_0 {
                                    for blk in 0..nb {
                                        let bo = blk * 34;
                                        ds[blk] =
                                            u16::from_le_bytes([row_raw[bo], row_raw[bo + 1]]);
                                        for j in 0..32 {
                                            dq[blk * 32 + j] = row_raw[bo + 2 + j] as i8;
                                        }
                                    }
                                } else {
                                    kernels_sys::dequantize_row(ty, row_raw, &mut row_f32);
                                    for blk in 0..nb {
                                        let sl = &row_f32[blk * 32..(blk + 1) * 32];
                                        let mut amax = 0.0f32;
                                        for &v in sl {
                                            let av = v.abs();
                                            if av > amax {
                                                amax = av;
                                            }
                                        }
                                        let d = amax / 127.0;
                                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                                        ds[blk] = f32_to_f16(d);
                                        for j in 0..32 {
                                            dq[blk * 32 + j] =
                                                (sl[j] * inv).round().clamp(-127.0, 127.0) as i8;
                                        }
                                    }
                                }
                            }
                            // SAFETY: each worker owns disjoint output columns.
                            // open charged k*o bytes and (k/32)*o scales in
                            // this slot. No shader or other producer can use
                            // this bank until the upload has joined.
                            for kk in 0..k {
                                for dr in 0..nr {
                                    unsafe {
                                        *dst_b.add(kk * o + r0 + dr) = tile_q[dr * k + kk];
                                    }
                                }
                            }
                            for blk in 0..nb {
                                for dr in 0..nr {
                                    unsafe {
                                        *dst_bs.add(blk * o + r0 + dr) = tile_s[dr * nb + blk];
                                    }
                                }
                            }
                            r0 += nr;
                        }
                    });
                }
            });

            Ok(())
        }
    }

    pub struct Qwen4VkPrefill {
        f: VkFns,
        inst: VkInstance,
        dev: VkDevice,
        queue: VkQueue,
        buf_a: VkBuf,
        buf_b: VkBuf,
        buf_bs: VkBuf,
        buf_as: VkBuf,
        buf_c: VkBuf,
        shader: VkShaderModule,
        dsl: VkDescriptorSetLayout,
        pl: VkPipelineLayout,
        pipe: VkPipeline,
        dpool: VkDescriptorPool,
        dset: VkDescriptorSet,
        cpool: VkCommandPool,
        cb: VkCommandBuffer,
        fence: VkFence,
        linears: HashMap<String, VkLinear>,
        uploads: Vec<Arc<Upload>>,
        indices: HashMap<String, usize>,
        bar: SpinBarrier,
        mt: UnsafeCell<MtState>,
        failed: AtomicBool,
        calls: AtomicU64,
        rows: AtomicU64,
        pub min_tokens: usize,
        pub placed_bytes: usize,
    }

    // SAFETY: `mt` and Vulkan command submission are strictly synchronized across ggml worker
    // threads by `bar` (only `ith == 0` mutates `mt` and submits/waits on `queue`).
    unsafe impl Sync for Qwen4VkPrefill {}
    unsafe impl Send for Qwen4VkPrefill {}

    impl Drop for Qwen4VkPrefill {
        fn drop(&mut self) {
            let state = self.mt.get_mut();
            if let Some((_, task)) = state.pending.take() {
                let _ = task.join();
            }
            unsafe {
                if state.in_flight {
                    (self.f.vkWaitForFences)(self.dev, 1, &self.fence, 1, u64::MAX);
                }
                (self.f.vkDestroyFence)(self.dev, self.fence, null());
                (self.f.vkDestroyCommandPool)(self.dev, self.cpool, null());
                (self.f.vkDestroyDescriptorPool)(self.dev, self.dpool, null());
                (self.f.vkDestroyPipeline)(self.dev, self.pipe, null());
                (self.f.vkDestroyPipelineLayout)(self.dev, self.pl, null());
                (self.f.vkDestroyDescriptorSetLayout)(self.dev, self.dsl, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader, null());
                self.buf_c.destroy(&self.f, self.dev);
                self.buf_as.destroy(&self.f, self.dev);
                self.buf_bs.destroy(&self.f, self.dev);
                self.buf_b.destroy(&self.f, self.dev);
                self.buf_a.destroy(&self.f, self.dev);
                (self.f.vkDestroyDevice)(self.dev, null());
                (self.f.vkDestroyInstance)(self.inst, null());
                libc::dlclose(self.f.lib);
            }
        }
    }

    impl Qwen4VkPrefill {
        unsafe fn init_device(
            slab_b_bytes: VkDeviceSize,
            max_b_bytes: VkDeviceSize,
            slab_bs_bytes: VkDeviceSize,
            max_bs_bytes: VkDeviceSize,
            min_tokens: usize,
        ) -> Result<Self, String> {
            let f = VkFns::load()?;
            let app_name = CString::new("oxe-vk").unwrap();
            let app = VkApplicationInfo {
                s_type: 0,
                p_next: null(),
                p_app_name: app_name.as_ptr(),
                app_ver: 1,
                p_eng_name: app_name.as_ptr(),
                eng_ver: 1,
                api_ver: (1u32 << 22) | (2u32 << 12), // Vulkan 1.2
            };
            let ici = VkInstanceCreateInfo {
                s_type: 1,
                p_next: null(),
                flags: 0,
                p_app_info: &app,
                layer_cnt: 0,
                pp_layers: null(),
                ext_cnt: 0,
                pp_exts: null(),
            };
            let mut inst: VkInstance = null_mut();
            if (f.vkCreateInstance)(&ici, null(), &mut inst) != 0 || inst.is_null() {
                libc::dlclose(f.lib);
                return Err("qwen4-gpu: vkCreateInstance failed".into());
            }
            let mut ndev = 1u32;
            let mut pdev: VkPhysicalDevice = null_mut();
            let rc_enum = (f.vkEnumeratePhysicalDevices)(inst, &mut ndev, &mut pdev);
            if (rc_enum != 0 && rc_enum != 5) || ndev == 0 || pdev.is_null() {
                (f.vkDestroyInstance)(inst, null());
                libc::dlclose(f.lib);
                return Err("qwen4-gpu: no Vulkan physical device found".into());
            }
            let mut nqf = 8u32;
            let mut qfp = [VkQueueFamilyProperties::default(); 8];
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(pdev, &mut nqf, qfp.as_mut_ptr());
            let qfi = (0..nqf.min(8) as usize)
                .find(|&i| (qfp[i].queue_flags & 2) != 0)
                .ok_or_else(|| {
                    (f.vkDestroyInstance)(inst, null());
                    libc::dlclose(f.lib);
                    "qwen4-gpu: no compute queue family".to_string()
                })? as u32;

            let mut mp = VkPhysicalDeviceMemoryProperties {
                memory_type_count: 0,
                memory_types: [VkMemoryType::default(); 32],
                memory_heap_count: 0,
                memory_heaps: [VkMemoryHeap::default(); 16],
            };
            (f.vkGetPhysicalDeviceMemoryProperties)(pdev, &mut mp);
            let mem_idx = (0..mp.memory_type_count.min(32) as usize)
                .find(|&i| (mp.memory_types[i].property_flags & 0xf) == 0xf)
                .or_else(|| {
                    (0..mp.memory_type_count.min(32) as usize)
                        .find(|&i| (mp.memory_types[i].property_flags & 0x7) == 0x7)
                })
                .or_else(|| {
                    (0..mp.memory_type_count.min(32) as usize)
                        .find(|&i| (mp.memory_types[i].property_flags & 0x6) == 0x6)
                })
                .ok_or_else(|| {
                    (f.vkDestroyInstance)(inst, null());
                    libc::dlclose(f.lib);
                    "qwen4-gpu: no host-visible coherent memory type".to_string()
                })? as u32;

            let prio = 1.0f32;
            let dqci = VkDeviceQueueCreateInfo {
                s_type: 2,
                p_next: null(),
                flags: 0,
                queue_family_index: qfi,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let f16i8 = VkPhysicalDeviceFloat16Int8Features {
                s_type: 1000082000,
                p_next: null(),
                shader_float16: 1,
                shader_int8: 0,
            };
            let f16s = VkPhysicalDevice16BitStorageFeatures {
                s_type: 1000083000,
                p_next: (&f16i8 as *const VkPhysicalDeviceFloat16Int8Features).cast(),
                storage_buffer_16bit: 1,
                uniform_and_storage_16bit: 0,
                storage_push_constant_16: 0,
                storage_input_output_16: 0,
            };
            let dci = VkDeviceCreateInfo {
                s_type: 3,
                p_next: (&f16s as *const VkPhysicalDevice16BitStorageFeatures).cast(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &dqci,
                layer_cnt: 0,
                pp_layers: null(),
                ext_cnt: 0,
                pp_exts: null(),
                p_enabled_features: null(),
            };
            let mut dev: VkDevice = null_mut();
            if (f.vkCreateDevice)(pdev, &dci, null(), &mut dev) != 0 || dev.is_null() {
                (f.vkDestroyInstance)(inst, null());
                libc::dlclose(f.lib);
                return Err("qwen4-gpu: vkCreateDevice (FP16 compute) failed".into());
            }
            let mut queue: VkQueue = null_mut();
            (f.vkGetDeviceQueue)(dev, qfi, 0, &mut queue);

            let a_sz = (MAX_ACT_ROWS * MAX_ACT_K * 2) as VkDeviceSize;
            let as_sz = (MAX_ACT_ROWS * 4) as VkDeviceSize;
            let c_sz = (MAX_ACT_ROWS * MAX_OUT_O * 4) as VkDeviceSize;
            let range_b = max_b_bytes.max(4096);
            let range_bs = max_bs_bytes.max(4096);
            // Pad buf_b and buf_bs by their descriptor ranges so dynamicOffset + range <= size
            // while every active SSBO stays strictly <= Adreno's 128 MiB maxStorageBufferRange.
            let b_sz = slab_b_bytes.max(4096) + range_b;
            let bs_sz = slab_bs_bytes.max(4096) + range_bs;
            let buf_a = VkBuf::new(&f, dev, mem_idx, a_sz)?;
            let buf_b = VkBuf::new(&f, dev, mem_idx, b_sz)?;
            let buf_bs = VkBuf::new(&f, dev, mem_idx, bs_sz)?;
            let buf_as = VkBuf::new(&f, dev, mem_idx, as_sz)?;
            let buf_c = VkBuf::new(&f, dev, mem_idx, c_sz)?;

            let smci = VkShaderModuleCreateInfo {
                s_type: 16,
                p_next: null(),
                flags: 0,
                code_size: std::mem::size_of_val(VK_GEMM_W8_SPV),
                p_code: VK_GEMM_W8_SPV.as_ptr(),
            };
            let mut shader: VkShaderModule = 0;
            if (f.vkCreateShaderModule)(dev, &smci, null(), &mut shader) != 0 {
                return Err("qwen4-gpu: vkCreateShaderModule failed".into());
            }
            let bindings = [
                VkDescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: 7,
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    p_immutable_samplers: null(),
                },
                VkDescriptorSetLayoutBinding {
                    binding: 1,
                    descriptor_type: 9, // VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC (W8 weights)
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    p_immutable_samplers: null(),
                },
                VkDescriptorSetLayoutBinding {
                    binding: 2,
                    descriptor_type: 9, // VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC (block-32 scales)
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    p_immutable_samplers: null(),
                },
                VkDescriptorSetLayoutBinding {
                    binding: 3,
                    descriptor_type: 7,
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    p_immutable_samplers: null(),
                },
                VkDescriptorSetLayoutBinding {
                    binding: 4,
                    descriptor_type: 7,
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    p_immutable_samplers: null(),
                },
            ];
            let dslci = VkDescriptorSetLayoutCreateInfo {
                s_type: 32,
                p_next: null(),
                flags: 0,
                binding_count: 5,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl: VkDescriptorSetLayout = 0;
            if (f.vkCreateDescriptorSetLayout)(dev, &dslci, null(), &mut dsl) != 0 {
                return Err("qwen4-gpu: vkCreateDescriptorSetLayout failed".into());
            }
            let pcr = VkPushConstantRange {
                stage_flags: 0x20,
                offset: 0,
                size: 16, // 4 x u32: M, N4, K4, B_off
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: 30,
                p_next: null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut pl: VkPipelineLayout = 0;
            if (f.vkCreatePipelineLayout)(dev, &plci, null(), &mut pl) != 0 {
                return Err("qwen4-gpu: vkCreatePipelineLayout failed".into());
            }
            let entry = CString::new("main").unwrap();
            let cpci = VkComputePipelineCreateInfo {
                s_type: 29,
                p_next: null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: null(),
                    flags: 0,
                    stage: 0x20,
                    module: shader,
                    p_name: entry.as_ptr(),
                    p_spec: null(),
                },
                layout: pl,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipe: VkPipeline = 0;
            if (f.vkCreateComputePipelines)(dev, 0, 1, &cpci, null(), &mut pipe) != 0 {
                return Err("qwen4-gpu: vkCreateComputePipelines failed".into());
            }
            let dps = [
                VkDescriptorPoolSize {
                    ty: 7,
                    descriptor_count: 3,
                },
                VkDescriptorPoolSize {
                    ty: 9,
                    descriptor_count: 2,
                },
            ];
            let dpci = VkDescriptorPoolCreateInfo {
                s_type: 33,
                p_next: null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 2,
                p_pool_sizes: dps.as_ptr(),
            };
            let mut dpool: VkDescriptorPool = 0;
            if (f.vkCreateDescriptorPool)(dev, &dpci, null(), &mut dpool) != 0 {
                return Err("qwen4-gpu: vkCreateDescriptorPool failed".into());
            }
            let dsai = VkDescriptorSetAllocateInfo {
                s_type: 34,
                p_next: null(),
                descriptor_pool: dpool,
                descriptor_set_count: 1,
                p_set_layouts: &dsl,
            };
            let mut dset: VkDescriptorSet = 0;
            if (f.vkAllocateDescriptorSets)(dev, &dsai, &mut dset) != 0 {
                return Err("qwen4-gpu: vkAllocateDescriptorSets failed".into());
            }
            let bis = [
                VkDescriptorBufferInfo {
                    buffer: buf_a.buf,
                    offset: 0,
                    range: buf_a.size,
                },
                VkDescriptorBufferInfo {
                    buffer: buf_b.buf,
                    offset: 0,
                    range: range_b,
                },
                VkDescriptorBufferInfo {
                    buffer: buf_bs.buf,
                    offset: 0,
                    range: range_bs,
                },
                VkDescriptorBufferInfo {
                    buffer: buf_as.buf,
                    offset: 0,
                    range: buf_as.size,
                },
                VkDescriptorBufferInfo {
                    buffer: buf_c.buf,
                    offset: 0,
                    range: buf_c.size,
                },
            ];
            let wds = [
                VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set: dset,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 7,
                    p_image_info: null(),
                    p_buffer_info: &bis[0],
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set: dset,
                    dst_binding: 1,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 9,
                    p_image_info: null(),
                    p_buffer_info: &bis[1],
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set: dset,
                    dst_binding: 2,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 9,
                    p_image_info: null(),
                    p_buffer_info: &bis[2],
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set: dset,
                    dst_binding: 3,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 7,
                    p_image_info: null(),
                    p_buffer_info: &bis[3],
                    p_texel_buffer_view: null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set: dset,
                    dst_binding: 4,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 7,
                    p_image_info: null(),
                    p_buffer_info: &bis[4],
                    p_texel_buffer_view: null(),
                },
            ];
            (f.vkUpdateDescriptorSets)(dev, 5, wds.as_ptr(), 0, null());

            let cpci2 = VkCommandPoolCreateInfo {
                s_type: 39,
                p_next: null(),
                flags: 2, // RESET_COMMAND_BUFFER_BIT
                queue_family_index: qfi,
            };
            let mut cpool: VkCommandPool = 0;
            if (f.vkCreateCommandPool)(dev, &cpci2, null(), &mut cpool) != 0 {
                return Err("qwen4-gpu: vkCreateCommandPool failed".into());
            }
            let cbai = VkCommandBufferAllocateInfo {
                s_type: 40,
                p_next: null(),
                command_pool: cpool,
                level: 0,
                command_buffer_count: 1,
            };
            let mut cb: VkCommandBuffer = null_mut();
            if (f.vkAllocateCommandBuffers)(dev, &cbai, &mut cb) != 0 {
                return Err("qwen4-gpu: vkAllocateCommandBuffers failed".into());
            }
            let fci = VkFenceCreateInfo {
                s_type: 8,
                p_next: null(),
                flags: 0,
            };
            let mut fence: VkFence = 0;
            if (f.vkCreateFence)(dev, &fci, null(), &mut fence) != 0 {
                return Err("qwen4-gpu: vkCreateFence failed".into());
            }

            Ok(Self {
                f,
                inst,
                dev,
                queue,
                buf_a,
                buf_b,
                buf_bs,
                buf_as,
                buf_c,
                shader,
                dsl,
                pl,
                pipe,
                dpool,
                dset,
                cpool,
                cb,
                fence,
                linears: HashMap::new(),
                uploads: Vec::new(),
                indices: HashMap::new(),
                bar: SpinBarrier::default(),
                mt: UnsafeCell::new(MtState::default()),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                min_tokens,
                placed_bytes: 0,
            })
        }

        /// Open Vulkan compute backend and upload K-major W8 block-32 dense trunk weights within `budget_bytes`.
        /// When `tri_mode` is true (Hexagon HMX active), skips tensors already intercepted by fused/async NPU
        /// ops (`attn_qkv`, `attn_gate`, `attn_q`) and selects the 40 `ssm_out` + `attn_output` linears that
        /// execute 3-way simultaneous HMX + CPU + GPU (`npu_mm_op`), fitting all 40 layers in ~340 MiB W8.
        pub fn open(
            weights: &gguf::qwen4::Weights,
            budget_bytes: usize,
            min_tokens: usize,
            tri_mode: bool,
        ) -> Result<Box<Self>, String> {
            let mut candidates: Vec<(usize, &TensorInfo)> = weights
                .tensors
                .iter()
                .filter(|(_, t)| {
                    if !is_candidate_tensor(t) {
                        return false;
                    }
                    if tri_mode {
                        t.name.ends_with(".ssm_out.weight")
                            || t.name.ends_with(".attn_output.weight")
                    } else {
                        (t.shape[0] as usize) * (t.shape[1] as usize) >= 2048 * 8192
                    }
                })
                .map(|(s, t)| (*s, t))
                .collect();
            // Prioritize the largest trunk linears first (`attn_qkv`, `attn_q`, `ssm_out`, `attn_output`).
            candidates.sort_by(|(_, a), (_, b)| {
                let fa = a.shape[0] * a.shape[1];
                let fb = b.shape[0] * b.shape[1];
                fb.cmp(&fa).then_with(|| a.name.cmp(&b.name))
            });
            if candidates.is_empty() {
                return Err("qwen4-gpu: no eligible dense tensors found".into());
            }

            // Compute exact W8 block-32 slab sizes (`1.0625 B/weight`, 1.9x smaller than FP16).
            let mut selected = Vec::new();
            let mut total_b = 0usize;
            let mut total_bs = 0usize;
            let mut max_b = 0usize;
            let mut max_bs = 0usize;
            let count = candidates.len();
            for &(shard, t) in &candidates {
                let k = t.shape[0] as usize;
                let o = t.shape[1] as usize;
                let b_bytes = (k * o).next_multiple_of(256);
                let bs_bytes = ((k / 32) * o * 2).next_multiple_of(256);
                max_b = max_b.max(b_bytes);
                max_bs = max_bs.max(bs_bytes);
                if total_b + b_bytes + total_bs + bs_bytes <= budget_bytes.min(u32::MAX as usize) {
                    selected.push((shard, t, total_b, total_bs));
                    total_b += b_bytes;
                    total_bs += bs_bytes;
                }
            }
            let streamed = selected.len() < count && 2 * (max_b + max_bs) <= budget_bytes;
            if streamed {
                // Predict the following block in graph order. A different
                // callback order forces a synchronous refill after the join.
                candidates.sort_by_key(|(_, t)| {
                    let layer = t
                        .name
                        .split('.')
                        .nth(1)
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(usize::MAX);
                    (
                        layer,
                        t.name.ends_with("_out.weight") || t.name.ends_with("_output.weight"),
                    )
                });
                selected = candidates
                    .into_iter()
                    .enumerate()
                    .map(|(i, (shard, t))| (shard, t, i % 2 * max_b, i % 2 * max_bs))
                    .collect();
                total_b = 2 * max_b;
                total_bs = 2 * max_bs;
            }
            if selected.is_empty() {
                return Err("qwen4-gpu: budget too small for any dense tensor".into());
            }

            let mut eng = Box::new(unsafe {
                Self::init_device(
                    (if streamed { max_b } else { total_b }) as VkDeviceSize,
                    max_b as VkDeviceSize,
                    (if streamed { max_bs } else { total_bs }) as VkDeviceSize,
                    max_bs as VkDeviceSize,
                    min_tokens,
                )?
            });
            let b_base_addr = eng.buf_b.ptr as usize;
            let bs_base_addr = eng.buf_bs.ptr as usize;

            let mut raw = Vec::<u8>::new();

            for (shard, t, b_off, bs_off) in selected {
                let k = t.shape[0] as usize;
                let o = t.shape[1] as usize;
                let src = &weights.files[shard];
                let upload = Upload {
                    file: src.file().try_clone().map_err(|e| e.to_string())?,
                    offset: src
                        .header
                        .data_offset
                        .checked_add(t.offset)
                        .ok_or("weight offset overflow")?,
                    tensor: t.clone(),
                    b: b_base_addr + b_off,
                    scales: bs_base_addr + bs_off,
                };
                if streamed {
                    eng.indices.insert(t.name.clone(), eng.uploads.len());
                    eng.uploads.push(Arc::new(upload));
                } else {
                    upload.stage(&mut raw)?;
                }
                eng.linears.insert(
                    t.name.clone(),
                    VkLinear {
                        k,
                        o,
                        b_off_bytes: b_off as u32,
                        bs_off_bytes: bs_off as u32,
                    },
                );
            }
            eng.placed_bytes = total_b + total_bs;
            Ok(eng)
        }

        pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
            self.linears.keys().map(String::as_str)
        }

        pub fn num_linears(&self) -> usize {
            self.linears.len()
        }

        pub fn calls(&self) -> u64 {
            self.calls.load(Ordering::Relaxed)
        }

        pub fn rows(&self) -> u64 {
            self.rows.load(Ordering::Relaxed)
        }

        pub fn callback() -> crate::graph::NpuMmFn {
            vk_mm_cb
        }

        /// Pack `x[r0..r1, 0..k]` into normalized FP16 `buf_a` + `buf_as` in parallel.
        unsafe fn pack_rows(&self, k: usize, t: usize, x: *const f32, ith: usize, nth: usize) {
            let r0 = t * ith / nth;
            let r1 = t * (ith + 1) / nth;
            let a_dst = self.buf_a.ptr as *mut u16;
            let as_dst = self.buf_as.ptr as *mut f32;
            for r in r0..r1 {
                let src = std::slice::from_raw_parts(x.add(r * k), k);
                let mut amax = 0.0f32;
                for &v in src {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let sc = if amax > 0.0 { amax } else { 1.0 };
                let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
                *as_dst.add(r) = sc;
                let dst_row = std::slice::from_raw_parts_mut(a_dst.add(r * k), k);
                for (d, &v) in dst_row.iter_mut().zip(src.iter()) {
                    *d = f32_to_f16(v * inv);
                }
            }
        }

        unsafe fn submit_linear(&self, lin: VkLinear, t: usize) -> Result<(), String> {
            let pc: [u32; 4] = [t as u32, (lin.o / 4) as u32, (lin.k / 4) as u32, 0u32];
            let dyn_offs: [u32; 2] = [lin.b_off_bytes, lin.bs_off_bytes];
            let cbbi = VkCommandBufferBeginInfo {
                s_type: 42,
                p_next: null(),
                flags: 1, // ONE_TIME_SUBMIT
                p_inheritance: null(),
            };
            if (self.f.vkResetFences)(self.dev, 1, &self.fence) != 0 {
                return Err("qwen4-gpu: vkResetFences failed".into());
            }
            if (self.f.vkBeginCommandBuffer)(self.cb, &cbbi) != 0 {
                return Err("qwen4-gpu: vkBeginCommandBuffer failed".into());
            }
            (self.f.vkCmdBindPipeline)(self.cb, 1, self.pipe);
            (self.f.vkCmdBindDescriptorSets)(
                self.cb,
                1,
                self.pl,
                0,
                1,
                &self.dset,
                2,
                dyn_offs.as_ptr(),
            );
            (self.f.vkCmdPushConstants)(self.cb, self.pl, 0x20, 0, 16, pc.as_ptr().cast());
            (self.f.vkCmdDispatch)(
                self.cb,
                (lin.o as u32).div_ceil(128),
                (t as u32).div_ceil(64),
                1,
            );
            if (self.f.vkEndCommandBuffer)(self.cb) != 0 {
                return Err("qwen4-gpu: vkEndCommandBuffer failed".into());
            }
            let si = VkSubmitInfo {
                s_type: 4,
                p_next: null(),
                wait_sem_cnt: 0,
                p_wait_sems: null(),
                p_wait_dst_stage: null(),
                cmd_buf_cnt: 1,
                p_cmd_bufs: &self.cb,
                sig_sem_cnt: 0,
                p_sig_sems: null(),
            };
            if (self.f.vkQueueSubmit)(self.queue, 1, &si, self.fence) != 0 {
                return Err("qwen4-gpu: vkQueueSubmit failed".into());
            }
            Ok(())
        }

        #[expect(clippy::too_many_arguments)]
        fn launch_mt(
            &self,
            name: &str,
            k: usize,
            o: usize,
            t: usize,
            x: *const f32,
            ith: usize,
            nth: usize,
        ) -> Result<(), String> {
            if ith == 0 {
                let st = unsafe { &mut *self.mt.get() };
                if st.in_flight
                    || self.failed.load(Ordering::Acquire)
                    || t > MAX_ACT_ROWS
                    || k > MAX_ACT_K
                    || o > MAX_OUT_O
                {
                    st.ok = false;
                    st.lin = None;
                } else if let Some(&lin) = self.linears.get(name) {
                    st.ok = lin.k == k && lin.o == o;
                    if st.ok {
                        if let Some(&index) = self.indices.get(name) {
                            let hit = st.pending.take().is_some_and(|(i, task)| {
                                matches!(task.join(), Ok(Ok(()))) && i == index
                            });
                            // Previous wait_mt retired the old reader. Never
                            // consume a partial or mispredicted weight slab.
                            if !hit {
                                st.ok = self.uploads[index].stage(&mut Vec::new()).is_ok();
                            }
                        }
                    }
                    st.lin = if st.ok { Some(lin) } else { None };
                } else {
                    st.ok = false;
                    st.lin = None;
                }
            }
            self.bar.wait(nth);
            let ok = unsafe { (*self.mt.get()).ok };
            if !ok {
                self.bar.wait(nth);
                return Err(format!("qwen4-gpu: launch unavailable for {name}"));
            }
            unsafe { self.pack_rows(k, t, x, ith, nth) };
            self.bar.wait(nth);
            if ith == 0 {
                let st = unsafe { &mut *self.mt.get() };
                let lin = st.lin.unwrap();
                match unsafe { self.submit_linear(lin, t) } {
                    Ok(()) => {
                        st.in_flight = true;
                        if let Some(&i) = self.indices.get(name) {
                            if let Some(next) = self.uploads.get(i + 1) {
                                let next = Arc::clone(next);
                                st.pending = std::thread::Builder::new()
                                    .spawn(move || next.stage(&mut Vec::new()))
                                    .ok()
                                    .map(|task| (i + 1, task));
                            }
                        }
                    }
                    Err(_) => {
                        st.ok = false;
                        st.in_flight = false;
                        self.failed.store(true, Ordering::Release);
                    }
                }
            }
            self.bar.wait(nth);
            let ok2 = unsafe { (*self.mt.get()).ok };
            self.bar.wait(nth);
            if ok2 {
                Ok(())
            } else {
                Err("qwen4-gpu: submit failed".into())
            }
        }

        fn wait_mt(
            &self,
            o: usize,
            t: usize,
            y: *mut f32,
            ith: usize,
            nth: usize,
        ) -> Result<(), String> {
            if ith == 0 {
                let st = unsafe { &mut *self.mt.get() };
                if !st.in_flight {
                    st.ok = false;
                } else {
                    let rc =
                        unsafe { (self.f.vkWaitForFences)(self.dev, 1, &self.fence, 1, u64::MAX) };
                    st.in_flight = false;
                    if rc != 0 {
                        st.ok = false;
                        self.failed.store(true, Ordering::Release);
                    } else {
                        st.ok = true;
                        self.calls.fetch_add(1, Ordering::Relaxed);
                        self.rows.fetch_add(t as u64, Ordering::Relaxed);
                    }
                }
            }
            self.bar.wait(nth);
            let ok = unsafe { (*self.mt.get()).ok };
            if ok {
                let r0 = t * ith / nth;
                let r1 = t * (ith + 1) / nth;
                let src = self.buf_c.ptr as *const f32;
                if r0 < r1 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.add(r0 * o),
                            y.add(r0 * o),
                            (r1 - r0) * o,
                        );
                    }
                }
            }
            self.bar.wait(nth);
            if ok {
                Ok(())
            } else {
                Err("qwen4-gpu: wait failed".into())
            }
        }
    }

    unsafe extern "C" fn vk_mm_cb(
        w_name: *const c_char,
        k: i64,
        o: i64,
        t: i64,
        x: *const f32,
        y: *mut f32,
        ith: c_int,
        nth: c_int,
        ud: *mut c_void,
    ) -> c_int {
        if w_name.is_null()
            || (x.is_null() && y.is_null())
            || ud.is_null()
            || k <= 0
            || o <= 0
            || t <= 0
            || ith < 0
            || nth <= 0
            || ith >= nth
        {
            return -1;
        }
        let gpu = &*(ud as *const Qwen4VkPrefill);
        let Ok(name) = CStr::from_ptr(w_name).to_str() else {
            return -1;
        };
        let (ku, ou, tu) = (k as usize, o as usize, t as usize);
        let res = if y.is_null() {
            gpu.launch_mt(name, ku, ou, tu, x, ith as usize, nth as usize)
        } else if x.is_null() {
            gpu.wait_mt(ou, tu, y, ith as usize, nth as usize)
        } else {
            gpu.launch_mt(name, ku, ou, tu, x, ith as usize, nth as usize)
                .and_then(|()| gpu.wait_mt(ou, tu, y, ith as usize, nth as usize))
        };
        if res.is_ok() {
            0
        } else {
            -1
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn alternating_uploads_preserve_q8_and_reject_short_reads() {
            use std::io::Write;
            let mut codes = [[0i8; 64 * 32]; 2];
            let mut scales = [[0u16; 64]; 2];
            for i in 0..5 {
                let bank = i % 2;
                let mut file = tempfile::tempfile().unwrap();
                for row in 0..64 {
                    file.write_all(&(row as u16).to_le_bytes()).unwrap();
                    file.write_all(&[i as u8 + row; 32]).unwrap();
                }
                let upload = Upload {
                    file,
                    offset: 0,
                    tensor: TensorInfo {
                        name: "blk.1.attn_q.weight".into(),
                        ty: GgmlType::Q8_0,
                        shape: vec![32, 64],
                        offset: 0,
                    },
                    b: codes[bank].as_mut_ptr() as usize,
                    scales: scales[bank].as_mut_ptr() as usize,
                };
                upload.stage(&mut Vec::new()).unwrap();
                for col in codes[bank].as_chunks::<64>().0 {
                    for (j, &x) in col.iter().enumerate() {
                        assert_eq!(x, (i + j) as i8);
                        assert_eq!(scales[bank][j], j as u16);
                        if i > 0 {
                            assert_eq!(codes[1 - bank][j], (i - 1 + j) as i8);
                        }
                    }
                }
                upload.file.set_len(1).unwrap();
                assert!(upload.stage(&mut Vec::new()).is_err());
            }
        }

        #[test]
        fn vk_fp16_gemm_matches_f32_with_outliers() {
            let (m, k, o) = (96usize, 512usize, 256usize);
            let nb = k / 32;
            let lin_b_bytes = k * o;
            let lin_bs_bytes = nb * o * 2;
            let dyn_b_off = 64 * 1024usize;
            let dyn_bs_off = 16 * 1024usize;
            let Ok(mut gpu) = (unsafe {
                Qwen4VkPrefill::init_device(
                    (dyn_b_off + lin_b_bytes) as u64,
                    lin_b_bytes as u64,
                    (dyn_bs_off + lin_bs_bytes) as u64,
                    lin_bs_bytes as u64,
                    32,
                )
            }) else {
                eprintln!("skip: no Vulkan 1.2 FP16 compute device available");
                return;
            };
            let mut rng = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
            };
            let mut x = vec![0.0f32; m * k];
            for row in 0..m {
                let mult = if row == 7 { 45.0 } else { 1.0 };
                for kk in 0..k {
                    x[row * k + kk] = next() * mult;
                }
            }
            let mut w_f32 = vec![0.0f32; o * k];
            let b_ptr = unsafe { (gpu.buf_b.ptr as *mut u8).add(dyn_b_off) as *mut i8 };
            let bs_ptr = unsafe { (gpu.buf_bs.ptr as *mut u8).add(dyn_bs_off) as *mut u16 };
            for r in 0..o {
                for blk in 0..nb {
                    let mut amax = 0.0f32;
                    for j in 0..32 {
                        let v = next() * 0.05;
                        w_f32[r * k + blk * 32 + j] = v;
                        amax = amax.max(v.abs());
                    }
                    let d = amax / 127.0;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    unsafe {
                        *bs_ptr.add(blk * o + r) = f32_to_f16(d);
                    }
                    for j in 0..32 {
                        let kk = blk * 32 + j;
                        let q = (w_f32[r * k + kk] * inv).round().clamp(-127.0, 127.0) as i8;
                        unsafe {
                            *b_ptr.add(kk * o + r) = q;
                        }
                    }
                }
            }
            gpu.linears.insert(
                "test.weight".into(),
                VkLinear {
                    k,
                    o,
                    b_off_bytes: dyn_b_off as u32,
                    bs_off_bytes: dyn_bs_off as u32,
                },
            );
            let cname = CString::new("test.weight").unwrap();
            let mut y = vec![0.0f32; m * o];
            let y_addr = y.as_mut_ptr() as usize;
            let nth = 4usize;
            std::thread::scope(|s| {
                for ith in 0..nth {
                    let g = &gpu;
                    let xr = &x;
                    let cn = &cname;
                    s.spawn(move || {
                        let rc = unsafe {
                            vk_mm_cb(
                                cn.as_ptr(),
                                k as i64,
                                o as i64,
                                m as i64,
                                xr.as_ptr(),
                                null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (g as *const Qwen4VkPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0);
                    });
                }
            });
            std::thread::scope(|s| {
                for ith in 0..nth {
                    let g = &gpu;
                    let cn = &cname;
                    s.spawn(move || {
                        let rc = unsafe {
                            vk_mm_cb(
                                cn.as_ptr(),
                                k as i64,
                                o as i64,
                                m as i64,
                                null(),
                                y_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (g as *const Qwen4VkPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0);
                    });
                }
            });
            let mut rms_num = 0.0f64;
            let mut rms_den = 0.0f64;
            for r in 0..m {
                for col in 0..o {
                    let mut ref_v = 0.0f64;
                    for kk in 0..k {
                        ref_v += (x[r * k + kk] as f64) * (w_f32[col * k + kk] as f64);
                    }
                    let err = (y[r * o + col] as f64) - ref_v;
                    rms_num += err * err;
                    rms_den += ref_v * ref_v;
                }
            }
            let rel_rms = (rms_num / rms_den).sqrt();
            eprintln!("vk_fp16_gemm_matches_f32_with_outliers: rel_rms={rel_rms:.4e}");
            assert!(rel_rms < 6e-3, "rel_rms too high: {rel_rms}");
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    pub const DEFAULT_MIN_TOKENS: usize = 64;
    pub struct Qwen4VkPrefill {
        pub min_tokens: usize,
        pub placed_bytes: usize,
    }
    impl Qwen4VkPrefill {
        pub fn open(
            _weights: &gguf::qwen4::Weights,
            _budget_bytes: usize,
            _min_tokens: usize,
            _tri_mode: bool,
        ) -> Result<Box<Self>, String> {
            Err("qwen4-gpu: Vulkan compute offload requires Linux".into())
        }
        pub fn tensor_names(&self) -> std::iter::Empty<&str> {
            std::iter::empty()
        }
        pub fn num_linears(&self) -> usize {
            0
        }
        pub fn callback() -> crate::graph::NpuMmFn {
            unreachable!()
        }
    }
}

pub use imp::{Qwen4VkPrefill, DEFAULT_MIN_TOKENS};
