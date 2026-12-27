//! FITQ 2.0 input-major U32 streams on Vulkan (feature `hyperdrive`).
//! Copied Fq3, Fq3p5, Fq4 and Fq6 panels support subgroup cooperative
//! matrices with scalar fallback. Adreno retains its packed dot kernels.
//! Each plan owns its coherent weight panels and serializes submissions.
//! Use [`Plan::load`] for direct file reads, [`Plan::upload`] for an explicit
//! copy, or [`Plan::import`] to transfer a compatible host allocation. There
//! is no CPU path or automatic retry with different memory semantics.
//!
//! `Mode::Raw` is for verification: allow `4*M*(K/128)*N` bytes each for
//! mapped and caller output, in addition to the compressed stream. In
//! `Mode::Scaled` each lane reduces blocks in order and stores one FP32 value
//! per (row, column). Neither mode materializes a decoded weight tensor.
use super::{External, Kernel, Queue, R};
use ash::vk;

fn matrix_shape(s: &vk::CooperativeMatrixPropertiesKHR<'_>) -> bool {
    use vk::ComponentTypeKHR as T;
    (s.m_size, s.n_size, s.k_size) == (8, 8, 8)
        && s.scope == vk::ScopeKHR::SUBGROUP
        && s.saturating_accumulation == 0
        && (s.a_type, s.b_type, s.c_type, s.result_type)
            == (T::FLOAT16, T::FLOAT16, T::FLOAT32, T::FLOAT32)
}

// SAFETY: pd belongs to the live Vulkan 1.3 context. The base device
// request retains its integer-dot feature and queue through both attempts.
pub(super) unsafe fn cooperative_device(
    ctx: &super::Context,
    pd: vk::PhysicalDevice,
    info: vk::DeviceCreateInfo<'_>,
) -> Option<ash::Device> {
    use ash::khr::cooperative_matrix as cm;
    let i = &ctx.instance;
    if !i
        .enumerate_device_extension_properties(pd)
        .ok()?
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(cm::NAME))
    {
        return None;
    }
    let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut stages)
        .push_next(&mut sub);
    i.get_physical_device_properties2(pd, &mut props);
    let limits = props.properties.limits;
    let compute = vk::ShaderStageFlags::COMPUTE;
    if !stages.cooperative_matrix_supported_stages.contains(compute)
        || !sub.supported_stages.contains(compute)
        || !sub
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC)
        || sub.subgroup_size == 0
        || !128u32.is_multiple_of(sub.subgroup_size)
        || limits.max_compute_shared_memory_size < 8192
        || limits.max_compute_work_group_invocations < 128
        || limits.max_compute_work_group_size[0] < 128
    {
        return None;
    }
    let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut half = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut memory = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let mut full = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    i.get_physical_device_features2(
        pd,
        &mut vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut matrix)
            .push_next(&mut half)
            .push_next(&mut memory)
            .push_next(&mut full),
    );
    if matrix.cooperative_matrix == 0
        || half.shader_float16 == 0
        || memory.vulkan_memory_model == 0
        || full.compute_full_subgroups == 0
        || !cm::Instance::new(&ctx._entry, i)
            .get_physical_device_cooperative_matrix_properties(pd)
            .ok()?
            .iter()
            .any(matrix_shape)
    {
        return None;
    }
    // Rebuild the chain to enable only the features consumed by the shader.
    let mut matrix =
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let mut half = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
    let mut memory =
        vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
    let mut full =
        vk::PhysicalDeviceSubgroupSizeControlFeatures::default().compute_full_subgroups(true);
    let names = [cm::NAME.as_ptr()];
    let info = info
        .enabled_extension_names(&names)
        .push_next(&mut matrix)
        .push_next(&mut half)
        .push_next(&mut memory)
        .push_next(&mut full);
    i.create_device(pd, &info, None).ok()
}

#[derive(Clone, Copy, Debug)]
pub enum CodeId {
    Fq2,
    Fq2p5,
    Fq3,
    Fq3p5,
    Fq4,
    Fq6,
    T1p5,
}
impl CodeId {
    pub fn tile_words(self) -> usize {
        match self {
            Self::T1p5 => 12,
            Self::Fq2 => 16,
            Self::Fq2p5 => 20,
            Self::Fq3 => 24,
            Self::Fq3p5 => 28,
            Self::Fq4 => 32,
            Self::Fq6 => 48,
        }
    }
    fn shader(self, m: usize, m2: bool) -> &'static [u8] {
        macro_rules! scalar {
            ($id:literal) => {
                if m == 4 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_m2.spv"))
                } else {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_m2_eight.spv"))
                }
            };
        }
        macro_rules! shader {
            ($id:literal) => {
                shader!($id, $id)
            };
            ($id:literal, $gemv:literal) => {
                if m == 1 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $gemv, "_gemv.spv"))
                } else if m == 6 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_six.spv"))
                } else if m == 12 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_twelve.spv"))
                } else if m == 16 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_sixteen.spv"))
                } else if m == 9 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_nine.spv"))
                } else if m >= 8 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_eight.spv"))
                } else {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, ".spv"))
                }
            };
        }
        match self {
            Self::T1p5 => shader!("t1p5"),
            Self::Fq2 => shader!("fq2"),
            Self::Fq2p5 => shader!("fq2p5"),
            Self::Fq3 if m2 && matches!(m, 4 | 8) => scalar!("fq3"),
            Self::Fq3 => shader!("fq3"),
            Self::Fq3p5 if m2 => shader!("fq3p5_m2", "fq3p5"),
            Self::Fq3p5 => shader!("fq3p5"),
            Self::Fq4 if m2 && matches!(m, 4 | 8) => scalar!("fq4"),
            Self::Fq4 => shader!("fq4"),
            Self::Fq6 if m2 && matches!(m, 4 | 8) => scalar!("fq6"),
            Self::Fq6 => shader!("fq6"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub code: CodeId,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}
impl Shape {
    fn measured(self) -> bool {
        matches!(
            (self.k, self.n),
            (2048, 512) | (512, 2048) | (2048, 2048) | (2048, 16384)
        )
    }
    // The ABBA sweep favors scalar GEMV and scalar M=4 at N=16384.
    // Admission uses active rows, never the padded dispatch bucket.
    fn cooperative_rows(self, rows: usize) -> bool {
        self.measured() && rows <= self.m && (rows == 8 || (rows == 4 && self.n <= 2048))
    }

    fn cooperative_shader(self, mode: Mode, cols: usize) -> Option<&'static [u8]> {
        if mode != Mode::Scaled
            || !cols.is_multiple_of(64)
            || !(self.cooperative_rows(4) || self.cooperative_rows(8))
        {
            return None;
        }
        let code: &[u8] = match self.code {
            CodeId::Fq3 => include_bytes!(concat!(env!("OUT_DIR"), "/fq3_coop.spv")),
            CodeId::Fq3p5 => include_bytes!(concat!(env!("OUT_DIR"), "/fq3p5_coop.spv")),
            CodeId::Fq4 => include_bytes!(concat!(env!("OUT_DIR"), "/fq4_coop.spv")),
            CodeId::Fq6 => include_bytes!(concat!(env!("OUT_DIR"), "/fq6_coop.spv")),
            _ => return None,
        };
        (!code.is_empty()).then_some(code)
    }

    // Only the full scaled FQ6 head pays for the extra pipelines. The same
    // table indexes both full-logit and inverse/greedy command buffers.
    fn full_head(self, mode: Mode) -> bool {
        matches!(self.code, CodeId::Fq6)
            && mode == Mode::Scaled
            && self.k == 2048
            && self.n == 248320
    }

    fn buckets(self, mode: Mode) -> &'static [usize] {
        if self.full_head(mode) {
            &[1, 4, 6, 8, 9, 12, 13, 14, 15, 16, 32, 64]
        } else {
            &[1, 4, 6, 8, 9, 12, 16, 32, 64]
        }
    }

    fn bucket(self, rows: usize, mode: Mode) -> (usize, usize) {
        self.buckets(mode)
            .iter()
            .copied()
            .enumerate()
            .find(|&(_, b)| b >= rows)
            .unwrap()
    }

    fn shader(self, rows: usize, mode: Mode, m2: bool) -> &'static [u8] {
        if self.full_head(mode) {
            match rows {
                13 => return include_bytes!(concat!(env!("OUT_DIR"), "/fq6_head13.spv")),
                14 => return include_bytes!(concat!(env!("OUT_DIR"), "/fq6_head14.spv")),
                15 => return include_bytes!(concat!(env!("OUT_DIR"), "/fq6_head15.spv")),
                16 => return include_bytes!(concat!(env!("OUT_DIR"), "/fq6_head16.spv")),
                _ => {}
            }
        }
        self.code.shader(rows, m2)
    }

    pub fn stream_words(self) -> R<usize> {
        let max_k = if matches!(self.code, CodeId::Fq3p5) {
            16384
        } else {
            2048
        };
        // Bound logical weight and output extents even
        // for wider FFNs. Check dimensions before forming products.
        if !(1..=64).contains(&self.m)
            || !(128..=max_k).contains(&self.k)
            || !self.k.is_multiple_of(128)
            || !(16..=248320).contains(&self.n)
            || !self.n.is_multiple_of(16)
            || self
                .k
                .checked_mul(self.n)
                .is_none_or(|size| size > 512 * 1024 * 1024)
        {
            return Err(
                "FITQ requires M=1..64, K=128..2048 (Fq3p5 up to 16384) by 128, N=16..248320 by 16, at most 536870912 weights"
                    .into(),
            );
        }
        Ok((self.k / 16) * (self.n / 16) * self.code.tile_words())
    }
}

pub struct Input<'a> {
    /// Row-major [M,K].
    pub a_i8: &'a [i8],
    /// Per [M,K/128] block, checked against a_i8.
    pub sum_a: &'a [i32],
    /// Per-block activation scales [M,K/128].
    pub alpha_b: &'a [f32],
    /// Weight scales [N].
    pub s_row: &'a [f32],
    pub unit: f32,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Raw,
    Scaled,
}
pub enum Output<'a> {
    /// Centre-corrected integers (x256 for T1p5, x2 otherwise) [M,K/128,N].
    Raw(&'a mut [i32]),
    /// FP32 [M,N].
    Scaled(&'a mut [f32]),
}
struct Panel {
    queue: Queue,
    cooperative: Option<usize>,
    greedy: Vec<vk::CommandBuffer>,
    cols: usize,
}
impl Panel {
    fn record_greedy(&mut self, shape: Shape) -> Result<(), vk::Result> {
        let q = &mut self.queue;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let bind = vk::PipelineBindPoint::COMPUTE;
        // SAFETY: record moves the last projection into variants and keeps
        // the inverse pipeline alive on the same queue. All command buffers
        // belong to its pool. Both passes share descriptors and panel offset.
        unsafe {
            q.record(Kernel {
                lengths: std::array::from_fn(|i| q.buffers[i].len),
                code: include_bytes!(concat!(env!("OUT_DIR"), "/fitq2_inv_argmax.spv")),
                groups: Some([1, 1]),
                cache_readback: true,
                ffn: false,
            })?;
            let d = &q.device;
            for active in 1..=shape.m {
                let (index, batch) = shape.bucket(active, Mode::Scaled);
                let cooperative = self.cooperative.filter(|_| shape.cooperative_rows(active));
                let pipeline = q.variants[cooperative.unwrap_or(index)].0;
                let cmd = d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(q.pool)
                        .command_buffer_count(1),
                )?[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_bind_descriptor_sets(cmd, bind, q.layout, 0, &[q.set], &[]);
                d.cmd_push_constants(
                    cmd,
                    q.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &q.panel_start.to_ne_bytes(),
                );
                d.cmd_bind_pipeline(cmd, bind, pipeline);
                let (cols, groups) = if cooperative.is_some() {
                    (64, 1)
                } else {
                    (
                        128,
                        batch.div_ceil(projection_rows(batch, shape, q.owner.m2_fitq)),
                    )
                };
                d.cmd_dispatch(cmd, (self.cols / cols) as u32, groups as u32, 1);
                let barrier = |stage, access| {
                    d.cmd_pipeline_barrier(
                        cmd,
                        compute,
                        stage,
                        Default::default(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(access)],
                        &[],
                        &[],
                    );
                };
                barrier(compute, vk::AccessFlags::SHADER_READ);
                d.cmd_bind_pipeline(cmd, bind, q.pipeline);
                d.cmd_dispatch(cmd, self.cols.div_ceil(256) as u32, active as u32, 1);
                // One workgroup per row reduces block winners and the
                // preceding panel's pair. Shape limits reserve bit 31.
                barrier(
                    compute,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                d.cmd_push_constants(
                    cmd,
                    q.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &(q.panel_start | (1 << 31)).to_ne_bytes(),
                );
                d.cmd_dispatch(cmd, 1, active as u32, 1);
                barrier(vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
                d.end_command_buffer(cmd)?;
                self.greedy.push(cmd);
            }
        }
        Ok(())
    }
}
pub struct Plan {
    qualification: bool,
    scales: Vec<u32>,
    commands: Vec<ash::vk::CommandBuffer>,
    shape: Shape,
    mode: Mode,
    panels: Vec<Panel>,
    width: usize,
}

/// Reuse a scale upload without comparing N words on each submission.
/// The immutable borrow prevents edits or allocator reuse until this
/// handle is dropped. Other slices still go through the usual bit check.
pub struct ResidentPlan<'a> {
    plan: &'a mut Plan,
    scales: &'a [f32],
    uploaded: bool,
}

impl ResidentPlan<'_> {
    pub fn submit_async(
        &mut self,
        rows: usize,
        x: &Input<'_>,
        prechecked: bool,
    ) -> R<PendingBatch<'_>> {
        let same = std::ptr::eq(self.scales, x.s_row);
        let reuse = self.uploaded && same;
        self.uploaded = false;
        let pending = self.plan.submit(rows, x, prechecked, reuse, false)?;
        self.uploaded = same;
        Ok(pending)
    }
}

/// An exclusive plan bound to an immutable scale snapshot for its lifetime.
/// Like ResidentPlan, the first submission goes through normal validation.
pub struct OwnedResidentPlan {
    plan: Plan,
    scales: Box<[f32]>,
    uploaded: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub enum PackedOutput {
    Full,
    Greedy,
    /// Only the lower half of the vocabulary. Caller must merge the CPU suffix.
    GreedyHalf,
    /// Stop at an explicitly configured vocabulary panel boundary.
    GreedyPrefix(usize),
    /// One full-vocabulary proposal with the top-two score margin.
    GreedyMargin,
}
impl From<bool> for PackedOutput {
    fn from(greedy: bool) -> Self {
        if greedy {
            Self::Greedy
        } else {
            Self::Full
        }
    }
}
impl OwnedResidentPlan {
    #[cfg(all(test, feature = "jit", target_arch = "aarch64", target_os = "linux"))]
    pub(crate) fn stack_projection(
        previous: Option<&Self>,
        shape: Shape,
        words: &[u32],
        scales: &[f32],
    ) -> R<Self> {
        if !matches!(shape.code, CodeId::Fq3p5) || shape.stream_words()? != words.len() {
            return Err("invalid Fq3p5 stack projection".into());
        }
        let plan = Plan::load_sibling(
            shape,
            Mode::Scaled,
            shape.n,
            previous.map(|p| &p.plan),
            |start, dst| {
                dst.copy_from_slice(&words[start..start + dst.len()]);
                Ok(())
            },
        )?;
        Self::new(plan.for_qualification(), scales)
    }
    pub fn new(plan: Plan, scales: &[f32]) -> R<Self> {
        if scales.len() != plan.shape.n {
            return Err("FITQ row scale count".into());
        }
        Ok(Self {
            plan,
            scales: scales.into(),
            uploaded: false,
        })
    }

    /// Install the output rotation once and record a second pass per bucket.
    pub fn with_inverse(mut self, signs: &[u8]) -> R<Self> {
        let p = &mut self.plan;
        let sg = p.subgroup_properties();
        if !matches!(sg.subgroup_size, 32 | 64 | 128)
            || !sg.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            || !sg
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::SHUFFLE)
        {
            return Err("FITQ inverse requires 32/64/128-wide compute shuffle".into());
        }
        if p.mode != Mode::Scaled
            || !p.shape.n.is_multiple_of(128)
            || signs.len() != p.shape.n / 8
            || !p.panels[0].greedy.is_empty()
            || p.panels[0].queue.failed
        {
            return Err("invalid FITQ inverse".into());
        }
        let input = &p.panels[0].queue.buffers[1];
        // SAFETY: the last N/32 words are reserved beyond the padded activations.
        // The plan is idle and owns the coherent mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(
                signs.as_ptr(),
                input
                    .mapped
                    .unwrap()
                    .as_ptr()
                    .cast::<u8>()
                    .add(input.len - signs.len()),
                signs.len(),
            );
        }
        for panel in &mut p.panels {
            panel
                .record_greedy(p.shape)
                .map_err(|e| format!("FITQ inverse: {e:?}"))?;
        }
        Ok(self)
    }
    /// Submit block-major FWHT-128 A8 rows from Activation128::prepare_rows.
    /// Transpose into coherent row-major records without a staging allocation.
    pub fn submit_activations(
        &mut self,
        rows: usize,
        unit: f32,
        act: &[fitq::activation::Activation128],
    ) -> R<PendingBatch<'_>> {
        let blocks = self.plan.shape.k / 128;
        if rows.checked_mul(blocks) != Some(act.len()) {
            return Err("invalid FITQ activation count".into());
        }
        self.submit_packed(rows, unit, PackedOutput::Full, |dst| {
            for (i, d) in dst.iter_mut().enumerate() {
                let b = &act[(i % blocks) * rows + i / blocks];
                if !b.scale.is_finite()
                    || b.scale <= 0.
                    || b.sum != b.q.iter().map(|&x| i32::from(x)).sum::<i32>()
                {
                    return Err("invalid FITQ activation".into());
                }
                d[0] = b.sum as u32;
                d[1] = b.scale.to_bits();
                for (word, q) in d[2..].iter_mut().zip(b.q.as_chunks::<4>().0) {
                    *word = u32::from_le_bytes(q.map(|v| v as u8));
                }
            }
            Ok(())
        })
    }

    /// Fill the coherent input in place, in row-major order, one record per
    /// 128 inputs. Each record contains sum, FP32 scale bits and 32 LE words.
    /// The producer is responsible for the sum and finite scale, as for
    /// prechecked submissions. Padding and the resident scales remain private.
    pub fn submit_packed(
        &mut self,
        rows: usize,
        unit: f32,
        output: impl Into<PackedOutput>,
        mut fill: impl FnMut(&mut [[u32; 34]]) -> R<()>,
    ) -> R<PendingBatch<'_>> {
        let output = output.into();
        if output != PackedOutput::Full && self.plan.panels[0].greedy.is_empty() {
            return Err("missing FITQ inverse".into());
        }
        let reuse = std::mem::take(&mut self.uploaded);
        let pending = self
            .plan
            .dispatch(rows, &self.scales, unit, reuse, output, &mut fill)?;
        self.uploaded = true;
        Ok(pending)
    }
    pub fn submit_greedy(
        &mut self,
        rows: usize,
        a_i8: &[i8],
        sum_a: &[i32],
        alpha_b: &[f32],
        unit: f32,
        prechecked: bool,
    ) -> R<PendingBatch<'_>> {
        if self.plan.panels[0].greedy.is_empty() {
            return Err("missing FITQ inverse".into());
        }
        let x = Input {
            a_i8,
            sum_a,
            alpha_b,
            unit,
            s_row: &self.scales,
        };
        let reuse = std::mem::take(&mut self.uploaded);
        let pending = self.plan.submit(rows, &x, prechecked, reuse, true)?;
        self.uploaded = true;
        Ok(pending)
    }
    pub fn submit_async(
        &mut self,
        rows: usize,
        a_i8: &[i8],
        sum_a: &[i32],
        alpha_b: &[f32],
        unit: f32,
        prechecked: bool,
    ) -> R<PendingBatch<'_>> {
        let input = Input {
            a_i8,
            sum_a,
            alpha_b,
            s_row: &self.scales,
            unit,
        };
        let reuse = std::mem::take(&mut self.uploaded);
        let pending = self.plan.submit(rows, &input, prechecked, reuse, false)?;
        self.uploaded = true;
        Ok(pending)
    }
}

impl Plan {
    /// Whether a full projection with this exact row count uses matrix instructions.
    pub fn uses_cooperative(&self, rows: usize) -> bool {
        self.shape.cooperative_rows(rows) && self.panels.iter().all(|p| p.cooperative.is_some())
    }
    /// Native compute subgroup width of the device owning this plan.
    pub fn subgroup_size(&self) -> u32 {
        self.subgroup_properties().subgroup_size
    }
    fn subgroup_properties(&self) -> vk::PhysicalDeviceSubgroupProperties<'static> {
        let owner = &self.panels[0].queue.owner;
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        // SAFETY: the queue retains its Vulkan 1.3 instance and physical device.
        unsafe {
            owner.context.instance.get_physical_device_properties2(
                owner.pd,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup),
            );
        }
        subgroup
    }
    /// Explicit one-time upload from [K/16,N/16,W].
    pub fn upload(shape: Shape, mode: Mode, streams: &[u32]) -> R<Self> {
        if shape.stream_words()? != streams.len() {
            return Err("FITQ stream length".into());
        }
        Self::load(shape, mode, |start, dst| {
            dst.copy_from_slice(&streams[start..start + dst.len()]);
            Ok(())
        })
    }
    /// Zero staging: read each span directly into HOST_CACHED coherent memory.
    /// `start` is a word offset in the original input-major stream. Splitting N
    /// keeps even the full head within Turnip's 128 MiB per-descriptor limit.
    pub fn load(shape: Shape, mode: Mode, read: impl FnMut(usize, &mut [u32]) -> R<()>) -> R<Self> {
        Self::load_partitioned(shape, mode, false, read)
    }
    /// Optionally align a panel boundary to the midpoint for CPU coexecution.
    pub fn load_partitioned(
        shape: Shape,
        mode: Mode,
        split: bool,
        read: impl FnMut(usize, &mut [u32]) -> R<()>,
    ) -> R<Self> {
        if split && !shape.n.is_multiple_of(256) {
            return Err("invalid FITQ split".into());
        }
        Self::load_prefix(shape, mode, if split { shape.n / 2 } else { shape.n }, read)
    }
    /// Place a panel boundary at the end of the GPU vocabulary prefix.
    pub fn load_prefix(
        shape: Shape,
        mode: Mode,
        prefix: usize,
        read: impl FnMut(usize, &mut [u32]) -> R<()>,
    ) -> R<Self> {
        Self::load_sibling(shape, mode, prefix, None, read)
    }

    fn load_sibling(
        shape: Shape,
        mode: Mode,
        prefix: usize,
        sibling: Option<&Self>,
        mut read: impl FnMut(usize, &mut [u32]) -> R<()>,
    ) -> R<Self> {
        let mut plan = Self::allocate(shape, mode, None, prefix, sibling)?;
        let stride = shape.n / 16 * shape.code.tile_words();
        let mut offset = 0;
        for panel in &mut plan.panels {
            let b = &panel.queue.buffers[0];
            let ptr = b.mapped.unwrap().as_ptr().cast::<u32>();
            // SAFETY: new private coherent Vulkan mapping, aligned for words,
            // initialized before lending any mutable reference to the loader.
            let words = unsafe {
                ptr.write_bytes(0, b.len / 4);
                std::slice::from_raw_parts_mut(ptr, b.len / 4)
            };
            let width = panel.cols / 16 * shape.code.tile_words();
            for (j, dst) in words.chunks_exact_mut(width).enumerate() {
                read(j * stride + offset, dst)?;
            }
            offset += width;
        }
        Ok(plan)
    }
    /// Transfer exclusive ownership of an aligned single-panel allocation.
    /// Requires VK_EXT_external_memory_host; never retries with an upload.
    pub fn import(shape: Shape, mode: Mode, streams: Box<[u32]>) -> R<Self> {
        if shape.stream_words()? != streams.len() {
            return Err("FITQ stream length".into());
        }
        Self::allocate(shape, mode, Some(streams), shape.n, None)
    }
    fn allocate(
        shape: Shape,
        mode: Mode,
        mut host: Option<Box<[u32]>>,
        prefix: usize,
        sibling: Option<&Self>,
    ) -> R<Self> {
        shape.stream_words()?;
        let Shape { code, m, k, n } = shape;
        let blocks = k / 128;
        let stripes = if mode == Mode::Raw { blocks } else { 1 };
        let per_tile = (k / 16 * code.tile_words()).max(16 * m * stripes);
        let max_cols = (128 * 1024 * 1024 / 4 / per_tile) * 16;
        if host.is_some() && n > max_cols {
            return Err("FITQ host import exceeds single descriptor limit".into());
        }
        let mut panels: Vec<Panel> = Vec::new();
        let max_cols = if n.is_multiple_of(128) && mode == Mode::Scaled {
            max_cols / 128 * 128
        } else {
            max_cols
        };
        if prefix != n
            && (prefix < n.div_ceil(2)
                || prefix > n
                || !prefix.is_multiple_of(128)
                || !n.is_multiple_of(128)
                || mode != Mode::Scaled)
        {
            return Err("invalid FITQ split".into());
        }
        let width = prefix.min(max_cols);
        let (_, capacity) = shape.bucket(m, mode);
        let input_words = 6 + n + capacity * blocks * 34 + 128 + n / 32;
        for start in (0..prefix)
            .step_by(max_cols)
            .chain((prefix..n).step_by(max_cols))
        {
            let end = if start < prefix { prefix } else { n };
            let cols = (end - start).min(max_cols);
            let matrix = shape.cooperative_shader(mode, cols);
            let kernel_for = |batch: usize, m2: bool| {
                let rows = projection_rows(batch, shape, m2);
                Kernel {
                    lengths: [
                        k / 16 * (cols / 16) * code.tile_words() * 4,
                        input_words * 4,
                        m * stripes * cols * 4
                            + if mode == Mode::Scaled {
                                m * cols / 16
                            } else {
                                0
                            },
                    ],
                    code: shape.shader(rows, mode, m2),
                    groups: Some([
                        cols.div_ceil(128) as u32,
                        (batch.div_ceil(rows) * stripes) as u32,
                    ]),
                    cache_readback: true,
                    ffn: false,
                }
            };
            // SAFETY: validated sizes and dispatch match fitq2.comp. Queue
            // retains any imported allocation until vkFreeMemory completes.
            let mut queue = unsafe {
                if let Some(first) = panels.first() {
                    debug_assert!(start / 16 < 65536 && cols / 16 < 32768);
                    Queue::on_device(
                        first.queue.owner.clone(),
                        Some(External::Fitq(None)),
                        kernel_for(1, false),
                        Some(first.queue.buffers[1].handle),
                        // Both fields fit in 14 bits in units of 16 columns.
                        // Panel zero uses the width in the shared header.
                        ((start / 16) | ((cols / 16) << 16)) as u32,
                    )
                } else {
                    let source = if matches!(
                        code,
                        CodeId::Fq3 | CodeId::Fq3p5 | CodeId::Fq4 | CodeId::Fq6
                    ) && host.is_none()
                    {
                        External::PackedFitq {
                            request_coop: matrix.is_some(),
                        }
                    } else {
                        External::Fitq(host.take())
                    };
                    if let Some(previous) = sibling {
                        // The serial benchmark shares the device only. Every projection
                        // owns its own input, command buffers, output and fence.
                        Queue::on_device(
                            previous.panels[0].queue.owner.clone(),
                            Some(source),
                            kernel_for(1, false),
                            None,
                            0,
                        )
                    } else {
                        Queue::init(Some(source), kernel_for(1, false))
                    }
                }
            }
            .map_err(|e| {
                format!(
                    "FITQ requires Adreno Vulkan 1.3 with accelerated packed mixed \
                    shaderIntegerDotProduct or Vulkan 1.3 with integer dot for copied \
                    Fq3/Fq3p5/Fq4/Fq6, and HOST_CACHED coherent memory \
                    (import requires VK_EXT_external_memory_host): {e:?}"
                )
            })?;
            for &batch in shape
                .buckets(mode)
                .iter()
                .skip(1)
                .take_while(|&&b| b <= capacity)
            {
                // SAFETY: stable bindings and shader guards every store by actual row count.
                unsafe { queue.record(kernel_for(batch, queue.owner.m2_fitq)) }
                    .map_err(|e| format!("FITQ pipeline: {e:?}"))?;
            }
            // Keep scalar variants intact. The extra command shares all
            // bindings and is recorded only for complete 64-column tiles.
            let mut cooperative = None;
            if let Some(shader) = matrix.filter(|_| queue.owner.coop_fitq) {
                let flags = vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
                // SAFETY: the device enabled full subgroups. Each group
                // covers a complete tile in the same validated buffers.
                unsafe {
                    if let Ok(pipeline) = queue.create_pipeline(shader, flags) {
                        let kernel = Kernel {
                            code: shader,
                            groups: Some([(cols / 64) as u32, 1]),
                            ..kernel_for(8, false)
                        };
                        queue
                            .record_pipeline(kernel, pipeline)
                            .map_err(|e| format!("FITQ command: {e:?}"))?;
                        cooperative = Some(queue.variants.len());
                    }
                }
            }
            panels.push(Panel {
                queue,
                cooperative,
                cols,
                greedy: Vec::new(),
            });
        }
        // SAFETY: only the first panel owns binding 1. Initialize its entire
        // capacity before creating typed slices for any batch size.
        let input = &panels[0].queue.buffers[1];
        unsafe { input.mapped.unwrap().as_ptr().write_bytes(0, input.len) };
        Ok(Self {
            qualification: false,
            scales: Vec::new(),
            commands: Vec::with_capacity(panels.len()),
            shape,
            mode,
            panels,
            width,
        })
    }
    pub fn run(&mut self, x: &Input<'_>, out: Output<'_>) -> R<()> {
        self.submit_async(self.shape.m, x, false)?.finish(out)
    }
    /// Explicitly exercise unqualified projection widths for parity and timing.
    /// This never changes the shader, encoding or fallback policy.
    #[must_use]
    pub fn for_qualification(mut self) -> Self {
        self.qualification = true;
        self
    }

    pub fn weight_bytes(&self) -> usize {
        self.panels.iter().map(|p| p.queue.buffers[0].len).sum()
    }
    /// Bind immutable scales for repeated calls. Upload is lazy.
    pub fn resident<'a>(&'a mut self, scales: &'a [f32]) -> ResidentPlan<'a> {
        ResidentPlan {
            plan: self,
            scales,
            uploaded: false,
        }
    }
    /// Use a plan with shape.m=64 for all dispatch sizes. Prechecked
    /// callers guarantee exact per-block sums (verified in debug builds).
    pub fn submit_async(
        &mut self,
        rows: usize,
        x: &Input<'_>,
        prechecked: bool,
    ) -> R<PendingBatch<'_>> {
        self.submit(rows, x, prechecked, false, false)
    }

    fn submit(
        &mut self,
        rows: usize,
        x: &Input<'_>,
        prechecked: bool,
        reuse: bool,
        greedy: bool,
    ) -> R<PendingBatch<'_>> {
        let Shape { m, k, n, .. } = self.shape;
        if rows == 0 || rows > m {
            return Err("FITQ row capacity".into());
        }
        let blocks = k / 128;
        let mb = rows * blocks;
        if x.a_i8.len() != rows * k
            || x.sum_a.len() != mb
            || x.alpha_b.len() != mb
            || x.s_row.len() != n
            || !x.unit.is_finite()
            || !x.alpha_b.iter().all(|v| v.is_finite())
            || self.panels.iter().any(|p| p.queue.failed)
        {
            return Err("invalid FITQ input or failed queue".into());
        }
        let sums_valid = || {
            x.a_i8
                .as_chunks::<128>()
                .0
                .iter()
                .zip(x.sum_a)
                .all(|(a, &s)| a.iter().map(|&v| i32::from(v)).sum::<i32>() == s)
        };
        if prechecked {
            debug_assert!(sums_valid())
        } else if !sums_valid() {
            return Err("FITQ activation sum mismatch".into());
        }
        self.dispatch(
            rows,
            x.s_row,
            x.unit,
            reuse,
            greedy.into(),
            &mut |records| {
                for (i, a) in x.a_i8.as_chunks::<128>().0.iter().enumerate() {
                    let d = &mut records[i];
                    d[0] = x.sum_a[i] as u32;
                    d[1] = x.alpha_b[i].to_bits();
                    // SAFETY: on little-endian targets the 32 initialized words
                    // have exactly the byte layout consumed by dotPacked4x8EXT.
                    #[cfg(target_endian = "little")]
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            a.as_ptr(),
                            d[2..34].as_mut_ptr().cast(),
                            128,
                        );
                    }
                    #[cfg(target_endian = "big")]
                    for (dst, w) in d[2..34].iter_mut().zip(a.as_chunks::<4>().0) {
                        *dst = u32::from_le_bytes(w.map(|v| v as u8))
                    }
                }
                Ok(())
            },
        )
    }

    fn dispatch(
        &mut self,
        rows: usize,
        scales: &[f32],
        unit: f32,
        reuse: bool,
        output: PackedOutput,
        fill: &mut dyn FnMut(&mut [[u32; 34]]) -> R<()>,
    ) -> R<PendingBatch<'_>> {
        let Shape { m, k, n, .. } = self.shape;
        if rows == 0
            || (output == PackedOutput::GreedyMargin && rows != 1)
            || rows > m
            || scales.len() != n
            || !unit.is_finite()
            || self.panels.iter().any(|p| p.queue.failed)
        {
            return Err("invalid FITQ input or failed queue".into());
        }
        let blocks = k / 128;
        let mb = rows * blocks;
        // Q6_K and Fq3p5 are different encodings. Reject before touching
        // mapped buffers. A caller cannot reinterpret this payload as Q6_K.
        if self.panels[0].queue.owner.m2_fitq
            && !self.qualification
            && self.mode == Mode::Scaled
            && !m2_projection_qualified(self.shape, rows)
        {
            return Err("unqualified Apple M2 Fq3p5 projection shape or width".into());
        }
        let (index, batch) = self.shape.bucket(rows, self.mode);
        let input = &self.panels[0].queue.buffers[1];
        // SAFETY: exclusive initialized coherent mapping. All prior fences completed.
        let data = unsafe {
            let p = input.mapped.unwrap().as_ptr().cast::<u32>();
            let len = 6 + n + batch * blocks * 34;
            debug_assert!(len * 4 <= input.len);

            std::slice::from_raw_parts_mut(p, len)
        };
        data[6 + n + mb * 34..].fill(0);
        data[..6].copy_from_slice(&[
            n as _,
            blocks as _,
            rows as _,
            (self.mode == Mode::Raw) as _,
            unit.to_bits(),
            // The validated panel width uses fewer than 19 bits.
            self.width as u32 | (u32::from(output == PackedOutput::GreedyMargin) << 31),
        ]);
        // Keep a CPU shadow to avoid slow reads from Vulkan memory. Compare
        // bits including signed zero, so fresh slices and in-place edits are equivalent.
        // SAFETY: f32 and u32 have identical alignment and size, and all
        // bit patterns are valid u32. The immutable borrow ends here.
        let bits = unsafe { std::slice::from_raw_parts(scales.as_ptr().cast::<u32>(), n) };
        if !reuse && self.scales != bits {
            if !scales.iter().all(|v| v.is_finite()) {
                return Err("invalid FITQ scale".into());
            }
            data[6..6 + n].copy_from_slice(bits);
            self.scales.clear();
            self.scales.extend_from_slice(bits);
        }
        fill(data[6 + n..6 + n + mb * 34].as_chunks_mut::<34>().0)?;
        // Ordered panels share activations. fitq2_inv_argmax.comp writes
        // data[dst] and data[dst+1] for the next panel or host readback.
        let greedy = output != PackedOutput::Full;
        let panels = if matches!(
            output,
            PackedOutput::GreedyHalf | PackedOutput::GreedyPrefix(_)
        ) {
            let prefix = match output {
                PackedOutput::GreedyPrefix(v) => v,
                _ => n / 2,
            };
            let mut end = 0;
            let count = self
                .panels
                .iter()
                .position(|p| {
                    end += p.cols;
                    end == prefix
                })
                .ok_or("unaligned FITQ prefix")?;
            &self.panels[..=count]
        } else {
            &self.panels[..]
        };
        let cooperative = self.shape.cooperative_rows(rows);
        self.commands.clear();
        self.commands.extend(panels.iter().map(|p| {
            let q = &p.queue;
            if greedy {
                p.greedy[rows - 1]
            } else {
                q.variants
                    .get(p.cooperative.filter(|_| cooperative).unwrap_or(index))
                    .map_or(q.cmd, |slot| slot.1)
            }
        }));
        let q = &mut self.panels[0].queue;
        q.failed = true;
        let submits = [ash::vk::SubmitInfo::default().command_buffers(&self.commands)];
        // SAFETY: The plan owns its commands and buffers. The device lock
        // serializes submissions and idle waits across sibling plans.
        // Only a completed fence clears failed and allows input reuse.
        unsafe {
            let _lock = q.owner.queue_lock.lock().unwrap_or_else(|e| e.into_inner());
            q.device
                .reset_fences(&[q.done])
                .and_then(|_| q.device.queue_submit(q.queue, &submits, q.done))
                .map_err(|e| format!("FITQ submit: {e:?}"))?;
        }
        Ok(PendingBatch {
            plan: self,
            rows,
            submitted: true,
            output,
        })
    }
}

// The stack trial has a different workload. Only admit standalone
// widths with an isolated win. Never round an unmeasured M up to a bucket.
fn m2_projection_qualified(shape: Shape, rows: usize) -> bool {
    !matches!(shape.code, CodeId::Fq3p5) || (shape.measured() && matches!(rows, 1 | 4 | 8))
}

#[test]
fn m2_admission_uses_actual_width() {
    let shape = Shape {
        code: CodeId::Fq3p5,
        m: 16,
        k: 2048,
        n: 16384,
    };
    for m in 1..=16 {
        assert_eq!(m2_projection_qualified(shape, m), matches!(m, 1 | 4 | 8));
    }
    assert!(!m2_projection_qualified(Shape { n: 8192, ..shape }, 1));
}

fn projection_rows(batch: usize, shape: Shape, m2: bool) -> usize {
    let n = shape.n;
    // Two eight-row workgroups reduce register pressure at M=16. Four-row
    // groups repeat too much weight decoding on Apple M2.
    if m2 && (batch == 8 || (matches!(shape.code, CodeId::Fq3p5) && batch == 16)) {
        return 8;
    }
    if batch == 1 {
        1
    } else if matches!(batch, 6 | 9 | 12..=16) {
        batch
    } else if (batch >= 8 && n >= 65536) || (batch >= 16 && n >= 4096) {
        8
    } else {
        4
    }
}

pub struct PendingBatch<'a> {
    plan: &'a mut Plan,
    rows: usize,
    submitted: bool,
    output: PackedOutput,
}
impl Drop for PendingBatch<'_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
impl PendingBatch<'_> {
    fn drain(&mut self) -> R<()> {
        if std::mem::take(&mut self.submitted) {
            self.plan.panels[0].queue.wait()?;
        }
        Ok(())
    }
    /// Read one pair per row. Invalid rows remain explicit so a
    /// speculative verifier can stop before an unreachable nonfinite row.
    pub fn finish_greedy(mut self) -> R<Vec<Option<(f32, u32)>>> {
        self.drain()?;
        let n = self.plan.shape.n;
        Ok(self.greedy_pairs()?[..self.rows]
            .iter()
            .map(|&[bits, id]| {
                let value = f32::from_bits(bits);
                (value.is_finite() && (id as usize) < n).then_some((value, id))
            })
            .collect())
    }
    /// Return a single proposal and its top-one minus top-two score.
    pub fn finish_margin(mut self) -> R<(u32, f32)> {
        self.drain()?;
        if self.output != PackedOutput::GreedyMargin {
            return Err("expected FITQ margin".into());
        }
        let pairs = self.greedy_pairs()?;
        let [bits, id] = pairs[0];
        let best = f32::from_bits(bits);
        let second = f32::from_bits(pairs[1][0]);
        if !best.is_finite()
            || !second.is_finite()
            || second > best
            || id as usize >= self.plan.shape.n
        {
            return Err("invalid FITQ margin".into());
        }
        Ok((id, best - second))
    }
    fn greedy_pairs(&self) -> R<&[[u32; 2]]> {
        if self.output == PackedOutput::Full || self.submitted {
            return Err("expected completed FITQ greedy submission".into());
        }
        let input = &self.plan.panels[0].queue.buffers[1];
        let n = self.plan.shape.n;
        // SAFETY: the sole queue has completed the final reduction into
        // the 64 reserved pairs immediately before the packed output signs.
        let pairs = unsafe {
            std::slice::from_raw_parts(
                input
                    .mapped
                    .unwrap()
                    .as_ptr()
                    .cast::<u32>()
                    .add(input.len / 4 - n / 32 - 128)
                    .cast::<[u32; 2]>(),
                64,
            )
        };
        Ok(pairs)
    }
    pub fn finish(mut self, mut out: Output<'_>) -> R<()> {
        self.drain()?;
        if self.output != PackedOutput::Full {
            return Err("expected full FITQ submission".into());
        }
        let m = self.rows;
        let Shape { k, n, .. } = self.plan.shape;
        let stripes = if self.plan.mode == Mode::Raw {
            k / 128
        } else {
            1
        };
        let valid = match &out {
            Output::Raw(y) => self.plan.mode == Mode::Raw && y.len() == m * stripes * n,
            Output::Scaled(y) => self.plan.mode == Mode::Scaled && y.len() == m * n,
        };
        if !valid {
            return Err("FITQ output".into());
        }
        let mut start = 0;
        for Panel { queue, cols, .. } in &self.plan.panels {
            let cols = *cols;
            let b = &queue.buffers[2];
            // SAFETY: host barrier + completed fence, coherent aligned mapping;
            // every output word was written, and this borrow ends before reuse.
            let src = unsafe {
                std::slice::from_raw_parts(
                    b.mapped.unwrap().as_ptr().cast::<u32>(),
                    m * stripes * cols,
                )
            };
            let span = if !src.is_empty() && self.plan.panels.len() == 1 && cols == n {
                src.len()
            } else {
                cols
            };
            for (i, row) in src.chunks_exact(span).enumerate() {
                let pos = i * n + start;
                match &mut out {
                    Output::Raw(y) => read_raw(&mut y[pos..pos + span], row),
                    Output::Scaled(y) => read_scaled(&mut y[pos..pos + span], row),
                }
            }
            start += cols;
        }
        Ok(())
    }
}

// Generate concrete functions so the bit-copy contract cannot be instantiated
// for a type with invalid bit patterns.
macro_rules! readback {
    ($name:ident, $ty:ty, $convert:expr) => {
        fn $name(dst: &mut [$ty], src: &[u32]) {
            assert_eq!(dst.len(), src.len());
            #[cfg(target_endian = "little")]
            // SAFETY: both slices have the same length and 32-bit alignment.
            // Every bit pattern is valid and the exclusive borrow cannot alias src.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<$ty>(),
                    dst.as_mut_ptr(),
                    src.len(),
                );
            }
            #[cfg(target_endian = "big")]
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = ($convert)(v);
            }
        }
    };
}
readback!(read_raw, i32, |v| v as i32);
readback!(read_scaled, f32, f32::from_bits);

#[test]
#[ignore = "CPU readback timing, run in release mode"]
fn readback_latency() {
    use std::{hint::black_box, time::Instant};
    let src: Vec<u32> = (0..64 * 8192).map(|i: u32| i.wrapping_mul(7919)).collect();
    let mut dst = vec![0.; src.len()];
    for contiguous in [false, true] {
        let mut times = [std::time::Duration::ZERO; 101];
        for t in &mut times {
            let start = Instant::now();
            if contiguous {
                read_scaled(&mut dst, black_box(&src));
            } else {
                for (chunk, row) in dst
                    .as_chunks_mut::<8192>()
                    .0
                    .iter_mut()
                    .zip(black_box(&src).as_chunks::<8192>().0)
                {
                    for (d, &v) in chunk.iter_mut().zip(row) {
                        *d = f32::from_bits(v)
                    }
                }
            }
            black_box(&dst);
            *t = start.elapsed();
        }
        assert!(src.iter().zip(&dst).all(|(&a, b)| a == b.to_bits()));
        times.sort();
        eprintln!("64 x 8192 contiguous={contiguous} {:?}", times[50]);
    }
}

#[test]
fn exact_head_buckets_are_restricted_to_scaled_full_width() {
    let shape = Shape {
        code: CodeId::Fq6,
        m: 64,
        k: 2048,
        n: 248320,
    };
    for m in 1..=64 {
        let (_, batch) = shape.bucket(m, Mode::Scaled);
        let width = projection_rows(batch, shape, false);
        assert!(batch >= m && batch.is_multiple_of(width));
        if (13..=16).contains(&m) {
            assert_eq!((batch, width), (m, m));
            for other in [
                Shape { n: 2048, ..shape },
                Shape { k: 128, ..shape },
                Shape {
                    code: CodeId::Fq4,
                    ..shape
                },
            ] {
                assert_eq!(other.bucket(m, Mode::Scaled).1, 16);
            }
            assert_eq!(shape.bucket(m, Mode::Raw).1, 16);
        } else {
            assert_eq!(batch, shape.bucket(m, Mode::Raw).1);
        }
    }
}

#[test]
fn fq3p5_m2_splits_sixteen_into_two_eights() {
    for m in 1..=16 {
        let shape = Shape {
            code: CodeId::Fq3p5,
            k: 10752,
            n: 3072,
            m,
        };
        assert_eq!(shape.stream_words().unwrap(), 10752 * 3072 / 256 * 28);
        let batch = shape.bucket(m, Mode::Scaled).1;
        let rows = projection_rows(batch, shape, true);
        assert_eq!(rows, if batch == 16 { 8 } else { batch });
        assert_eq!(batch % rows, 0);
        assert!(Shape {
            n: usize::MAX,
            ..shape
        }
        .stream_words()
        .is_err());
        assert!(Shape {
            code: CodeId::Fq6,
            ..shape
        }
        .stream_words()
        .is_err());
        assert!(Shape { n: 248320, ..shape }.stream_words().is_err());
    }
}

#[cfg(test)]
#[path = "fitq2_tests.rs"]
mod tests;
